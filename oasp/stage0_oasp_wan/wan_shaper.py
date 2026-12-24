#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""wan_shaper.py — Exact TCP-Level Byte-Accurate Token-Bucket + RTT Delay Proxy.

Zero-root, physically faithful WAN emulator for reproducible low-bandwidth,
high-RTT benchmarks (e.g. `1.0 Mbps / 300 ms RTT`, `0.5 Mbps / 300 ms RTT`).

Physics model (per direction: client->upstream and upstream->client):
  1. Shared bottleneck link serializer:
     ALL concurrent TCP connections through the shaper contend for a SINGLE
     shared directional pipe of `rate_bps` bits/sec (`rate_bps / 8.0` bytes/sec),
     chunked at TCP MSS (`1460` bytes). 128 concurrent connections share the
     1 Mbps pipe (NOT 128 × 1 Mbps!), matching real WAN NIC / `tc tbf` physics.
  2. Exact propagation delay (`rtt_ms / 2` per direction):
     Every chunk serialized onto the wire at monotonic time `t_wire_done` is
     delivered to the destination socket at `t_wire_done + (rtt_ms / 2000.0)`
     in strict per-connection FIFO order (preserving TCP stream ordering).
  3. Exact socket-level wire byte telemetry:
     Records exact `bytes_c2u`, `bytes_u2c`, `chunks_c2u`, `chunks_u2c`,
     `connections_total`, `active_connections`, and exposes an optional HTTP
     stats endpoint (`GET /stats`, `POST /reset`).

Usage (CLI):
  python3 wan_shaper.py \
      --listen 127.0.0.1:19001 \
      --upstream 127.0.0.1:18000 \
      --rate-bps 1000000 \
      --rtt-ms 300 \
      --stats-port 19002
"""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import socket
import time
from dataclasses import dataclass, field
from typing import Any


DEFAULT_MSS_BYTES = 1460


def _set_nodelay(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None:
        try:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass


class SharedDirectionalPipe:
    """Shared single-direction physical link serializer (token-bucket / wire clock).

    Models the serialization clock of a physical link with capacity `rate_bps`.
    Multiple concurrent TCP connections contend for `next_free_mono`, ensuring
    aggregate throughput NEVER exceeds `rate_bps / 8.0` bytes/sec!
    """

    def __init__(self, rate_bps: float, rtt_ms: float) -> None:
        self.rate_bps = float(rate_bps)
        self.rtt_ms = float(rtt_ms)
        self.bytes_per_sec = (self.rate_bps / 8.0) if self.rate_bps > 0 else 0.0
        self.one_way_delay_s = max(0.0, self.rtt_ms / 2000.0)
        self._next_wire_free_mono: float = 0.0
        self._lock = asyncio.Lock()
        self.bytes_total: int = 0
        self.chunks_total: int = 0

    def reset_stats(self) -> None:
        self.bytes_total = 0
        self.chunks_total = 0

    async def schedule_chunk(self, num_bytes: int) -> float:
        """Reserve serialization time on the shared link and return arrival monotonic time."""
        async with self._lock:
            now = time.monotonic()
            self.bytes_total += num_bytes
            self.chunks_total += 1
            if self.bytes_per_sec <= 0.0:
                return now + self.one_way_delay_s

            wire_start = max(now, self._next_wire_free_mono)
            tx_time = num_bytes / self.bytes_per_sec
            wire_end = wire_start + tx_time
            self._next_wire_free_mono = wire_end
            return wire_end + self.one_way_delay_s


@dataclass
class WanShaperConfig:
    listen_host: str = "127.0.0.1"
    listen_port: int = 0
    upstream_host: str = "127.0.0.1"
    upstream_port: int = 18000
    rate_bps: float = 1_000_000.0  # 0 => unlimited (LAN)
    rtt_ms: float = 300.0  # 0 => zero added delay
    mss_bytes: int = DEFAULT_MSS_BYTES
    emulate_tcp_handshake: bool = False
    stats_port: int = 0


class WanShaperServer:
    """Asyncio TCP proxy enforcing byte-accurate bandwidth + propagation RTT."""

    def __init__(self, cfg: WanShaperConfig) -> None:
        self.cfg = cfg
        self.c2u_pipe = SharedDirectionalPipe(cfg.rate_bps, cfg.rtt_ms)
        self.u2c_pipe = SharedDirectionalPipe(cfg.rate_bps, cfg.rtt_ms)
        self._server: asyncio.Server | None = None
        self._stats_server: asyncio.Server | None = None
        self.bound_port: int = cfg.listen_port
        self.stats_bound_port: int = cfg.stats_port
        self.connections_total: int = 0
        self.active_connections: int = 0
        self.started_at: float = 0.0
        self._tasks: set[asyncio.Task[Any]] = set()

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.cfg.listen_host,
            port=self.cfg.listen_port,
            backlog=512,
        )
        socks = self._server.sockets or []
        if socks:
            self.bound_port = int(socks[0].getsockname()[1])
        self.started_at = time.monotonic()

        if self.cfg.stats_port > 0:
            self._stats_server = await asyncio.start_server(
                self._handle_stats_http,
                host=self.cfg.listen_host,
                port=self.cfg.stats_port,
            )
            ssocks = self._stats_server.sockets or []
            if ssocks:
                self.stats_bound_port = int(ssocks[0].getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._stats_server is not None:
            self._stats_server.close()
            await self._stats_server.wait_closed()
            self._stats_server = None
        for t in list(self._tasks):
            if not t.done():
                t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    def reset_stats(self) -> None:
        self.c2u_pipe.reset_stats()
        self.u2c_pipe.reset_stats()
        self.connections_total = 0

    def stats(self) -> dict[str, Any]:
        return {
            "ok": True,
            "listen": f"{self.cfg.listen_host}:{self.bound_port}",
            "upstream": f"{self.cfg.upstream_host}:{self.cfg.upstream_port}",
            "rate_bps": self.cfg.rate_bps,
            "rate_mbps": round(self.cfg.rate_bps / 1_000_000.0, 4),
            "rtt_ms": self.cfg.rtt_ms,
            "mss_bytes": self.cfg.mss_bytes,
            "bytes_c2u": self.c2u_pipe.bytes_total,
            "bytes_u2c": self.u2c_pipe.bytes_total,
            "bytes_total": self.c2u_pipe.bytes_total + self.u2c_pipe.bytes_total,
            "chunks_c2u": self.c2u_pipe.chunks_total,
            "chunks_u2c": self.u2c_pipe.chunks_total,
            "connections_total": self.connections_total,
            "active_connections": self.active_connections,
            "uptime_s": round(max(0.0, time.monotonic() - self.started_at), 3),
        }

    async def _pump_direction(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        pipe: SharedDirectionalPipe,
    ) -> None:
        """Read from `reader`, slice to MSS, serialize on `pipe`, deliver in strict FIFO order."""
        mss = max(256, int(self.cfg.mss_bytes))
        # Per-connection in-flight delivery queue preserves exact TCP ordering
        # while allowing pipelined chunks (bandwidth-delay product!) to stay in flight.
        q: asyncio.Queue[tuple[float, bytes] | None] = asyncio.Queue(maxsize=256)

        async def _deliver() -> None:
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    deliver_mono, data = item
                    wait_s = deliver_mono - time.monotonic()
                    if wait_s > 0.0:
                        await asyncio.sleep(wait_s)
                    writer.write(data)
                    await writer.drain()
            except (ConnectionResetError, BrokenPipeError, OSError, asyncio.CancelledError):
                pass
            finally:
                try:
                    if writer.can_write_eof():
                        writer.write_eof()
                except Exception:
                    pass

        deliver_task = asyncio.create_task(_deliver())
        try:
            while True:
                buf = await reader.read(mss * 8)
                if not buf:
                    break
                mv = memoryview(buf)
                offset = 0
                n = len(mv)
                while offset < n:
                    end = min(n, offset + mss)
                    chunk = bytes(mv[offset:end])
                    offset = end
                    deliver_mono = await pipe.schedule_chunk(len(chunk))
                    await q.put((deliver_mono, chunk))
        except (ConnectionResetError, BrokenPipeError, OSError, asyncio.CancelledError):
            pass
        finally:
            await q.put(None)
            await deliver_task

    async def _handle_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        _set_nodelay(client_writer)
        self.connections_total += 1
        self.active_connections += 1
        up_writer: asyncio.StreamWriter | None = None
        try:
            if self.cfg.emulate_tcp_handshake and self.cfg.rtt_ms > 0:
                await asyncio.sleep(self.cfg.rtt_ms / 1000.0)

            up_reader, up_writer = await asyncio.open_connection(
                self.cfg.upstream_host, self.cfg.upstream_port
            )
            _set_nodelay(up_writer)

            t1 = asyncio.create_task(
                self._pump_direction(client_reader, up_writer, self.c2u_pipe)
            )
            t2 = asyncio.create_task(
                self._pump_direction(up_reader, client_writer, self.u2c_pipe)
            )
            self._tasks.add(t1)
            self._tasks.add(t2)
            try:
                await asyncio.gather(t1, t2, return_exceptions=True)
            finally:
                self._tasks.discard(t1)
                self._tasks.discard(t2)
        except Exception:
            pass
        finally:
            self.active_connections -= 1
            for w in (up_writer, client_writer):
                if w is not None:
                    try:
                        w.close()
                        await w.wait_closed()
                    except Exception:
                        pass

    async def _handle_stats_http(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            parts = line.decode("latin-1", errors="replace").split()
            method = parts[0] if len(parts) >= 1 else "GET"
            path = parts[1] if len(parts) >= 2 else "/stats"
            while True:
                hdr = await asyncio.wait_for(reader.readline(), timeout=2.0)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            if method == "POST" and path.startswith("/reset"):
                self.reset_stats()
            body = json.dumps(self.stats(), indent=2).encode("utf-8")
            resp = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + body
            )
            writer.write(resp)
            await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Built-in physical calibration helper (RTT + sustained throughput receipt)
# ---------------------------------------------------------------------------


async def calibrate_wan_shaper(
    rate_bps: float,
    rtt_ms: float,
    *,
    bulk_bytes: int = 250_000,
    rtt_probes: int = 5,
) -> dict[str, Any]:
    """Run an end-to-end physical calibration against an ephemeral echo/sink server."""

    async def _echo_handler(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        _set_nodelay(writer)
        try:
            mode = await reader.readexactly(4)
            if mode == b"PING":
                while True:
                    b = await reader.read(16)
                    if not b:
                        break
                    writer.write(b)
                    await writer.drain()
            elif mode == b"SINK":
                expected = int.from_bytes(await reader.readexactly(8), "big")
                got = 0
                while got < expected:
                    chunk = await reader.read(65536)
                    if not chunk:
                        break
                    got += len(chunk)
                writer.write(got.to_bytes(8, "big"))
                await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    echo_srv = await asyncio.start_server(_echo_handler, "127.0.0.1", 0)
    echo_port = int(echo_srv.sockets[0].getsockname()[1])

    shaper = WanShaperServer(
        WanShaperConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=echo_port,
            rate_bps=rate_bps,
            rtt_ms=rtt_ms,
        )
    )
    await shaper.start()
    try:
        # 1. Measure RTT via echo probes
        r, w = await asyncio.open_connection("127.0.0.1", shaper.bound_port)
        _set_nodelay(w)
        w.write(b"PING")
        await w.drain()
        # Allow mode header to reach server cleanly
        await asyncio.sleep(max(0.05, rtt_ms / 1000.0 + 0.02))
        rtt_samples_ms: list[float] = []
        for i in range(rtt_probes):
            t0 = time.monotonic()
            w.write(f"p{i:03d}".encode("ascii"))
            await w.drain()
            resp = await r.readexactly(4)
            assert resp == f"p{i:03d}".encode("ascii")
            rtt_samples_ms.append((time.monotonic() - t0) * 1000.0)
        w.close()
        await w.wait_closed()

        # 2. Measure sustained bulk upload throughput
        shaper.reset_stats()
        r2, w2 = await asyncio.open_connection("127.0.0.1", shaper.bound_port)
        _set_nodelay(w2)
        payload = bytes((i % 251) for i in range(bulk_bytes))
        t_start = time.monotonic()
        w2.write(b"SINK" + bulk_bytes.to_bytes(8, "big"))
        w2.write(payload)
        await w2.drain()
        ack = int.from_bytes(await r2.readexactly(8), "big")
        t_end = time.monotonic()
        w2.close()
        await w2.wait_closed()
        assert ack == bulk_bytes

        # Subtract 1 full RTT (forward propagation + ack return) for pure serialization rate
        total_s = t_end - t_start
        tx_s_adj = max(1e-6, total_s - (rtt_ms / 1000.0))
        measured_Bps_raw = bulk_bytes / total_s
        measured_Bps_serial = (bulk_bytes + 12) / tx_s_adj
        target_Bps = rate_bps / 8.0 if rate_bps > 0 else 0.0
        mean_rtt_ms = sum(rtt_samples_ms) / len(rtt_samples_ms)

        return {
            "ok": True,
            "target_rate_bps": rate_bps,
            "target_Bps": target_Bps,
            "target_rtt_ms": rtt_ms,
            "bulk_bytes": bulk_bytes,
            "rtt_samples_ms": [round(x, 3) for x in rtt_samples_ms],
            "measured_rtt_mean_ms": round(mean_rtt_ms, 3),
            "rtt_error_ms": round(mean_rtt_ms - rtt_ms, 3),
            "bulk_wall_s": round(total_s, 4),
            "measured_raw_Bps": round(measured_Bps_raw, 2),
            "measured_serial_Bps": round(measured_Bps_serial, 2),
            "serial_rate_error_pct": round(
                ((measured_Bps_serial - target_Bps) / target_Bps) * 100.0, 3
            )
            if target_Bps > 0
            else 0.0,
            "shaper_wire_stats": shaper.stats(),
        }
    finally:
        await shaper.stop()
        echo_srv.close()
        await echo_srv.wait_closed()


def _parse_host_port(spec: str) -> tuple[str, int]:
    host, port_s = spec.rsplit(":", 1)
    return host, int(port_s)


async def _main_async(args: argparse.Namespace) -> int:
    if args.calibrate:
        receipt = await calibrate_wan_shaper(
            rate_bps=args.rate_bps,
            rtt_ms=args.rtt_ms,
            bulk_bytes=args.calibrate_bytes,
        )
        print(json.dumps(receipt, indent=2))
        if args.receipt_json:
            with open(args.receipt_json, "w", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2)
        return 0

    lh, lp = _parse_host_port(args.listen)
    uh, up = _parse_host_port(args.upstream)
    srv = WanShaperServer(
        WanShaperConfig(
            listen_host=lh,
            listen_port=lp,
            upstream_host=uh,
            upstream_port=up,
            rate_bps=args.rate_bps,
            rtt_ms=args.rtt_ms,
            mss_bytes=args.mss,
            emulate_tcp_handshake=args.emulate_handshake,
            stats_port=args.stats_port,
        )
    )
    await srv.start()
    print(
        json.dumps(
            {
                "event": "wan_shaper_ready",
                "listen": f"{lh}:{srv.bound_port}",
                "upstream": f"{uh}:{up}",
                "rate_bps": args.rate_bps,
                "rtt_ms": args.rtt_ms,
                "stats_port": srv.stats_bound_port,
            }
        ),
        flush=True,
    )

    stop_ev = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_ev.set)
        except NotImplementedError:
            pass
    await stop_ev.wait()
    await srv.stop()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Byte-accurate TCP WAN shaper proxy")
    ap.add_argument("--listen", default="127.0.0.1:19001", help="Listen host:port")
    ap.add_argument("--upstream", default="127.0.0.1:18000", help="Upstream host:port")
    ap.add_argument("--rate-bps", type=float, default=1_000_000.0, help="Link rate in bps (0=unlimited)")
    ap.add_argument("--rtt-ms", type=float, default=300.0, help="Round-trip propagation delay in ms")
    ap.add_argument("--mss", type=int, default=DEFAULT_MSS_BYTES, help="TCP MSS chunk size in bytes")
    ap.add_argument("--emulate-handshake", action="store_true", help="Add 1-RTT delay on TCP connect")
    ap.add_argument("--stats-port", type=int, default=0, help="Optional HTTP stats port")
    ap.add_argument("--calibrate", action="store_true", help="Run self-calibration and exit")
    ap.add_argument("--calibrate-bytes", type=int, default=250_000, help="Calibration transfer bytes")
    ap.add_argument("--receipt-json", default="", help="Write calibration JSON receipt to file")
    args = ap.parse_args()
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
