#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""run_oasp_conformance_phase1.py — Official OASP-SPEC-1.0-DRAFT Milestone 1 Conformance Suite.

Loads `spec/conformance-phase1.json` and executes ALL 10 official conformance cases
end-to-end against a live running `oasp_swarm_gateway.py` across UDS (`oasp+uds`)
AND WebSocket (`oasp+ws`, `Sec-WebSocket-Protocol: oasp.v1`), PLUS:
  - Same-host UDS `ctx.inspect` 1,000-call RTT microbenchmark (p50/p95/p99 µs
    compared directly against Engine 1's `117 µs`!)
  - Extended profile checks (`ctx.hint` + `kv/residency` push, `task.pause`/`resume`,
    `task.reprioritize`, `straggler_boost`, `wrr_floor` starvation promotion,
    `ctx.compose`, §12.1 `/v1/responses` retention matrix, and `ZSTD_createCDict`
    / `ZSTD_createDDict` mixed-frame interop).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import pathlib
import stat
import struct
import sys
import tempfile
import time
from typing import Any

STAGE0_DIR = pathlib.Path(__file__).resolve().parent
SPEC_DIR = STAGE0_DIR.parent / "spec"
CONFORMANCE_SPEC_PATH = SPEC_DIR / "conformance-phase1.json"

if str(STAGE0_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE0_DIR))

from bench_oasp_swarm_wan import BenchHttpClient  # noqa: E402
from oasp_swarm_gateway import (  # noqa: E402
    CodecEngine,
    OaspSwarmGateway,
    set_tcp_nodelay,
)
from test_stage0_offline import MockVllmServer  # noqa: E402


# ---------------------------------------------------------------------------
# Async OASP Client Helpers: UDS NDJSON & WebSocket (`Sec-WebSocket-Protocol: oasp.v1`)
# ---------------------------------------------------------------------------


class OaspUdsClient:
    """Full-duplex NDJSON client over same-host Unix Domain Socket (`oasp+uds`)."""

    def __init__(self, uds_path: str) -> None:
        self.uds_path = uds_path
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self._next_id = 1
        self._pending: dict[Any, asyncio.Future[dict[str, Any]]] = {}
        self.notifications: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._rx_task: asyncio.Task[Any] | None = None

    async def connect(self) -> None:
        self.reader, self.writer = await asyncio.open_unix_connection(
            self.uds_path, limit=16 * 1024 * 1024
        )
        self._rx_task = asyncio.create_task(self._read_loop())

    async def close(self) -> None:
        if self._rx_task is not None and not self._rx_task.done():
            self._rx_task.cancel()
            try:
                await self._rx_task
            except (asyncio.CancelledError, Exception):
                pass
        if self.writer is not None:
            self.writer.close()
            await self.writer.wait_closed()

    async def _read_loop(self) -> None:
        assert self.reader is not None
        try:
            while True:
                line = await self.reader.readline()
                if not line:
                    break
                msg = json.loads(line)
                if "id" in msg and msg["id"] in self._pending:
                    fut = self._pending.pop(msg["id"])
                    if not fut.done():
                        fut.set_result(msg)
                else:
                    await self.notifications.put(msg)
        except asyncio.CancelledError:
            pass

    async def rpc(self, method: str, params: dict[str, Any], *, req_id: Any = None, timeout: float = 10.0) -> dict[str, Any]:
        assert self.writer is not None
        rid = self._next_id if req_id is None else req_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[rid] = fut
        frame = (
            json.dumps(
                {"jsonrpc": "2.0", "id": rid, "method": method, "params": params},
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
        self.writer.write(frame)
        return await asyncio.wait_for(fut, timeout=timeout)

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        assert self.writer is not None
        frame = (
            json.dumps(
                {"jsonrpc": "2.0", "method": method, "params": params},
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
        self.writer.write(frame)
        await self.writer.drain()

    async def next_notification(self, *, method: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.01, deadline - time.monotonic())
            msg = await asyncio.wait_for(self.notifications.get(), timeout=rem)
            if method is None or msg.get("method") == method:
                return msg


class OaspWsClient:
    """Full-duplex WebSocket client (`/v1/oasp/ws`, `Sec-WebSocket-Protocol: oasp.v1`)."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        bearer_token: str | None = None,
        offer_subprotocol: bool = True,
        use_zstd: bool = False,
        codecs: CodecEngine | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.bearer_token = bearer_token
        self.offer_subprotocol = offer_subprotocol
        self.use_zstd = use_zstd
        self.codecs = codecs or CodecEngine()
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.response_headers: dict[str, str] = {}
        self._next_id = 1
        self._pending: dict[Any, asyncio.Future[dict[str, Any]]] = {}
        self.notifications: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.all_frames_order: list[dict[str, Any]] = []
        self._rx_task: asyncio.Task[Any] | None = None

    async def connect(self) -> None:
        self.reader, self.writer = await asyncio.open_connection(self.host, self.port)
        set_tcp_nodelay(self.writer)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        lines = [
            "GET /v1/oasp/ws HTTP/1.1",
            f"Host: {self.host}:{self.port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        if self.offer_subprotocol:
            lines.append("Sec-WebSocket-Protocol: oasp.v1")
        if self.use_zstd:
            lines.append("X-OASP-Codec: zstd")
        if self.bearer_token:
            lines.append(f"Authorization: Bearer {self.bearer_token}")
        self.writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
        await self.writer.drain()

        hdr_raw = b""
        while b"\r\n\r\n" not in hdr_raw:
            chunk = await self.reader.read(4096)
            if not chunk:
                raise ConnectionResetError("WS handshake closed")
            hdr_raw += chunk
        head_text = hdr_raw.split(b"\r\n\r\n", 1)[0].decode("latin-1")
        hdr_lines = head_text.split("\r\n")
        assert "101 Switching Protocols" in hdr_lines[0], f"WS upgrade failed: {hdr_lines[0]}"
        for hl in hdr_lines[1:]:
            if ":" in hl:
                k, v = hl.split(":", 1)
                self.response_headers[k.strip().lower()] = v.strip()
        self._rx_task = asyncio.create_task(self._read_loop())

    async def close(self) -> None:
        if self._rx_task is not None and not self._rx_task.done():
            self._rx_task.cancel()
            try:
                await self._rx_task
            except (asyncio.CancelledError, Exception):
                pass
        if self.writer is not None:
            self.writer.close()
            await self.writer.wait_closed()

    async def _read_loop(self) -> None:
        assert self.reader is not None
        try:
            while True:
                fr = await OaspSwarmGateway._ws_read_frame(self.reader)
                if fr is None:
                    break
                op, data = fr
                if op == 0x08:
                    break
                if op not in (0x01, 0x02):
                    continue
                dec = self.codecs.decompress(data, "zstd") if op == 0x02 else data
                msg = json.loads(dec.decode("utf-8"))
                self.all_frames_order.append(msg)
                if "id" in msg and msg["id"] in self._pending:
                    fut = self._pending.pop(msg["id"])
                    if not fut.done():
                        fut.set_result(msg)
                else:
                    await self.notifications.put(msg)
        except asyncio.CancelledError:
            pass

    def _encode_client_frame(self, payload: bytes, opcode: int) -> bytes:
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        n = len(payload)
        b0 = 0x80 | opcode
        if n < 126:
            return bytes([b0, 0x80 | n]) + mask + masked
        if n < 65536:
            return struct.pack("!BBH", b0, 0x80 | 126, n) + mask + masked
        return struct.pack("!BBQ", b0, 0x80 | 127, n) + mask + masked

    async def rpc(self, method: str, params: dict[str, Any], *, req_id: Any = None, timeout: float = 10.0) -> dict[str, Any]:
        assert self.writer is not None
        rid = self._next_id if req_id is None else req_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[rid] = fut
        raw = json.dumps(
            {"jsonrpc": "2.0", "id": rid, "method": method, "params": params},
            separators=(",", ":"),
        ).encode("utf-8")
        if self.use_zstd:
            frame = self._encode_client_frame(self.codecs.compress(raw, "zstd"), 0x02)
        else:
            frame = self._encode_client_frame(raw, 0x01)
        self.writer.write(frame)
        await self.writer.drain()
        return await asyncio.wait_for(fut, timeout=timeout)

    async def next_notification(self, *, method: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.01, deadline - time.monotonic())
            msg = await asyncio.wait_for(self.notifications.get(), timeout=rem)
            if method is None or msg.get("method") == method:
                return msg


def _get_dotted(obj: dict[str, Any], path: str) -> Any:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"missing field {path!r}")
        cur = cur[part]
    return cur


# ---------------------------------------------------------------------------
# Run ALL 10 Official Milestone 1 Conformance Cases + UDS RTT + Extra Checks
# ---------------------------------------------------------------------------


async def run_conformance_suite() -> dict[str, Any]:
    spec = json.loads(CONFORMANCE_SPEC_PATH.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in spec["cases"]}
    assert len(cases_by_id) == 10, f"expected 10 official cases, got {len(cases_by_id)}"

    tmpdir = tempfile.mkdtemp(prefix="oasp_conf_")
    uds_path = os.path.join(tmpdir, "oasp.sock")
    uds_small_replay = os.path.join(tmpdir, "oasp_small_replay.sock")

    mock = MockVllmServer(enable_native_pin=True, per_req_latency_ms=1.0)
    await mock.start()

    principals_cfg = {
        "token:low-priv": {
            "max_class": "batch",
            "max_priority": 100,
            "max_pinned_tokens": 50,
            "max_concurrent_tasks": 32,
            "ceiling_policy": "clamp",
        },
        "token:reject-priv": {
            "max_class": "batch",
            "max_priority": 100,
            "max_pinned_tokens": 50,
            "ceiling_policy": "reject",
        },
        "token:ws-observer": {
            "max_class": "interactive",
            "max_priority": 255,
        },
        "token:admin-ops": {
            "max_class": "interactive",
            "max_priority": 255,
            "is_admin": True,
        },
    }

    gw = OaspSwarmGateway(
        f"http://127.0.0.1:{mock.bound_port}",
        host="127.0.0.1",
        port=0,
        uds_path=uds_path,
        starvation_ms=10_000,
        replay_capacity_events=2048,
        principals_config=principals_cfg,
    )
    await gw.start()

    # Second lightweight gateway with small replay capacity (4) for deterministic `-32013` cursor expiry test
    gw_small = OaspSwarmGateway(
        f"http://127.0.0.1:{mock.bound_port}",
        host="127.0.0.1",
        port=0,
        uds_path=uds_small_replay,
        replay_capacity_events=4,
        starvation_ms=80,  # also used to test `wrr_floor` starvation promotion!
        max_slots=1,
    )
    await gw_small.start()

    case_results: dict[str, dict[str, Any]] = {}
    uds = OaspUdsClient(uds_path)
    ws_obs = OaspWsClient("127.0.0.1", gw.bound_port, bearer_token="ws-observer", offer_subprotocol=True)
    ws_low = OaspWsClient("127.0.0.1", gw.bound_port, bearer_token="low-priv", offer_subprotocol=True)
    ws_rej = OaspWsClient("127.0.0.1", gw.bound_port, bearer_token="reject-priv", offer_subprotocol=True)
    uds_small = OaspUdsClient(uds_small_replay)

    try:
        # Verify UDS file permissions == 0600 (NEVER 0666!)
        st_mode = stat.S_IMODE(os.stat(uds_path).st_mode)
        assert st_mode == 0o600, f"UDS socket mode must be 0600, got {oct(st_mode)}"

        await uds.connect()
        await ws_obs.connect()
        await ws_low.connect()
        await ws_rej.connect()
        await uds_small.connect()

        # Verify WS echoed `Sec-WebSocket-Protocol: oasp.v1`
        assert ws_obs.response_headers.get("sec-websocket-protocol") == "oasp.v1"

        # ------------------------------------------------------------------
        # Case 1: hello-negotiation (UDS + WS + pre-hello enforcement)
        # ------------------------------------------------------------------
        c1 = cases_by_id["hello-negotiation"]
        # Pre-hello stateful call MUST be rejected on UDS & WS!
        pre_err = await uds.rpc("ctx.inspect", {"ctx_id": "ctx_missing"})
        assert "error" in pre_err and pre_err["error"]["code"] == -32600

        hello_uds = await uds.rpc("oasp/hello", c1["request"]["params"], req_id=1)
        assert "result" in hello_uds, f"hello UDS failed: {hello_uds}"
        res1 = hello_uds["result"]
        for fld in c1["expect_fields"]:
            val = _get_dotted(res1, fld)
            assert val is not None, f"null field {fld}"
        assert res1["protocol"] == "oasp/1.0-draft"
        assert res1["principal_id"] == f"unix:uid:{os.getuid()}", f"SO_PEERCRED mismatch: {res1['principal_id']}"
        assert set(["oasp.core.v1", "oasp.sched.v1", "oasp.group.v1"]).issubset(set(res1["accepted_profiles"]))

        # Also handshake WS clients (with kv_residency_push enabled on ws_obs!)
        hello_ws = await ws_obs.rpc(
            "oasp/hello",
            {
                **c1["request"]["params"],
                "profiles": ["oasp.core.v1", "oasp.sched.v1", "oasp.group.v1", "oasp.cluster.v1", "oasp.ctx.compose.v1-exp"],
                "telemetry": {"engine_state_interval_ms": 0, "kv_residency_push": True},
            },
        )
        assert hello_ws["result"]["principal_id"] == "token:ws-observer"
        hello_low = await ws_low.rpc("oasp/hello", c1["request"]["params"])
        assert hello_low["result"]["limits"]["max_priority"] == 100
        assert hello_low["result"]["limits"]["max_class"] == "batch"
        await ws_rej.rpc("oasp/hello", c1["request"]["params"])
        await uds_small.rpc("oasp/hello", c1["request"]["params"])

        case_results["hello-negotiation"] = {
            "status": "PASS",
            "profile": c1["profile"],
            "uds_mode": oct(st_mode),
            "uds_principal": res1["principal_id"],
            "ws_subprotocol": ws_obs.response_headers.get("sec-websocket-protocol"),
            "engine_epoch_id": res1["engine_epoch_id"],
            "accepted_profiles": res1["accepted_profiles"],
        }

        # ------------------------------------------------------------------
        # Case 2: ctx-fork-idempotency
        # ------------------------------------------------------------------
        c2 = cases_by_id["ctx-fork-idempotency"]
        warm_before = mock.warm_requests_total
        r2_first = await uds.rpc("ctx.fork", c2["request"]["params"], req_id=2)
        assert "result" in r2_first and r2_first["result"]["deduplicated"] is False
        warm_after_first = mock.warm_requests_total
        assert warm_after_first == warm_before + 1

        r2_retry = await uds.rpc("ctx.fork", c2["request"]["params"], req_id=3)
        assert "result" in r2_retry
        assert r2_retry["result"]["deduplicated"] is True
        assert r2_retry["result"]["ctx_id"] == r2_first["result"]["ctx_id"]
        assert mock.warm_requests_total == warm_after_first, "idempotent retry must NOT re-warm!"

        # Cross-principal isolation of idempotency_key (§6.2.2)
        r2_other_p = await ws_obs.rpc("ctx.fork", c2["request"]["params"])
        assert r2_other_p["result"]["deduplicated"] is False
        assert r2_other_p["result"]["ctx_id"] != r2_first["result"]["ctx_id"]

        root_ctx_id = r2_first["result"]["ctx_id"]
        case_results["ctx-fork-idempotency"] = {
            "status": "PASS",
            "profile": c2["profile"],
            "ctx_id": root_ctx_id,
            "retry_deduplicated": True,
            "rewarm_calls_on_retry": 0,
        }

        # ------------------------------------------------------------------
        # Case 3: principal-isolation-and-clamping
        # ------------------------------------------------------------------
        c3 = cases_by_id["principal-isolation-and-clamping"]
        # Cross-principal ctx.inspect MUST fail with -32003
        cross_err = await ws_low.rpc("ctx.inspect", {"ctx_id": root_ctx_id})
        assert "error" in cross_err and cross_err["error"]["code"] == -32003

        # Low-privilege principal interactive task.submit clamps to max_priority=100 & max_class=batch!
        low_ctx = await ws_low.rpc(
            "ctx.fork",
            {"items": [{"role": "user", "content": "Low priv prompt " * 80}]},
        )
        low_cid = low_ctx["result"]["ctx_id"]
        clamped_sub = await ws_low.rpc(
            "task.submit",
            {
                "ctx_id": low_cid,
                "delta": [{"role": "user", "content": "hello"}],
                "schedule": {"class": "interactive", "priority": 240},
            },
        )
        assert "result" in clamped_sub
        eff_sched = clamped_sub["result"]["effective_schedule"]
        assert eff_sched["clamped"] is True
        assert eff_sched["class"] == "batch"
        assert eff_sched["priority"] == 100

        # Also verify ceiling_policy="reject" fails with -32003
        rej_sub = await ws_rej.rpc(
            "task.submit",
            {
                "delta": [{"role": "user", "content": "hello"}],
                "schedule": {"class": "interactive", "priority": 240},
            },
        )
        assert "error" in rej_sub and rej_sub["error"]["code"] == -32003

        # Also verify max_pinned_tokens quota enforcement -> -32003
        pin_quota_err = await ws_low.rpc("ctx.pin", {"ctx_id": low_cid, "ttl_ms": 60_000})
        assert "error" in pin_quota_err and pin_quota_err["error"]["code"] == -32003

        case_results["principal-isolation-and-clamping"] = {
            "status": "PASS",
            "profile": c3["profile"],
            "cross_principal_error": cross_err["error"]["code"],
            "clamped_effective_schedule": eff_sched,
            "reject_policy_error": rej_sub["error"]["code"],
            "pin_quota_error": pin_quota_err["error"]["code"],
        }

        # ------------------------------------------------------------------
        # Case 4: task-submit-idempotency-and-bounded-replay
        # ------------------------------------------------------------------
        c4 = cases_by_id["task-submit-idempotency-and-bounded-replay"]
        t4_a = await uds_small.rpc(
            "task.submit",
            {
                "idempotency_key": "k-tsk-replay-1",
                "delta": [{"role": "user", "content": "Emit multiple chunks for replay ring test"}],
                "_test_chunks": 8,
            },
        )
        assert "result" in t4_a and t4_a["result"]["deduplicated"] is False
        t4_id = t4_a["result"]["task_id"]

        t4_b = await uds_small.rpc(
            "task.submit",
            {
                "idempotency_key": "k-tsk-replay-1",
                "delta": [{"role": "user", "content": "Emit multiple chunks for replay ring test"}],
            },
        )
        assert "result" in t4_b and t4_b["result"]["deduplicated"] is True
        assert t4_b["result"]["task_id"] == t4_id

        # Wait until task completes (generates >= 10 events > replay_capacity_events=4!)
        while True:
            ev = await uds_small.next_notification(method="task/event", timeout=5.0)
            if ev["params"]["task_id"] == t4_id and ev["params"]["type"] == "task.completed":
                break

        # Now attach with expired cursor `after_seq=1` -> MUST return `-32013` with earliest_seq & latest_seq!
        exp_err = await uds_small.rpc("task.attach", {"task_id": t4_id, "after_seq": 1})
        assert "error" in exp_err and exp_err["error"]["code"] == -32013
        err_data = exp_err["error"]["data"]
        assert "earliest_seq" in err_data and "latest_seq" in err_data
        assert err_data["earliest_seq"] > 2 and err_data["latest_seq"] >= err_data["earliest_seq"]

        case_results["task-submit-idempotency-and-bounded-replay"] = {
            "status": "PASS",
            "profile": c4["profile"],
            "task_id": t4_id,
            "retry_deduplicated": True,
            "expired_cursor_code": exp_err["error"]["code"],
            "error_data": err_data,
        }

        # ------------------------------------------------------------------
        # Case 5: task-attach-atomic-handoff (Real UDS -> WS cross-transport!)
        # ------------------------------------------------------------------
        c5 = cases_by_id["task-attach-atomic-handoff"]
        # Submit streaming task over UDS, shared via ACL with `token:ws-observer`!
        t5_sub = await uds.rpc(
            "task.submit",
            {
                "ctx_id": root_ctx_id,
                "delta": [{"role": "user", "content": "Stream a long multi-chunk response across UDS to WS handoff"}],
                "acl": {"share_with": ["token:ws-observer"]},
                "_test_chunks": 10,
                "_test_chunk_delay_ms": 20,
            },
        )
        t5_id = t5_sub["result"]["task_id"]

        # Read first 3 events on UDS (seq 1, 2, 3) while task is still streaming!
        uds_seqs: list[int] = []
        while len(uds_seqs) < 3:
            ev = await uds.next_notification(method="task/event", timeout=5.0)
            if ev["params"]["task_id"] == t5_id:
                uds_seqs.append(int(ev["params"]["seq"]))
        assert uds_seqs == [1, 2, 3], f"unexpected UDS initial seqs: {uds_seqs}"

        # Now attach from WS (`after_seq=1`) mid-stream!
        ws_obs.all_frames_order.clear()
        attach_res = await ws_obs.rpc("task.attach", {"task_id": t5_id, "after_seq": 1})
        assert "result" in attach_res, f"WS task.attach failed: {attach_res}"
        att = attach_res["result"]
        assert att["replayed"] >= 2

        ws_seqs: list[int] = []
        while True:
            ev = await ws_obs.next_notification(method="task/event", timeout=5.0)
            if ev["params"]["task_id"] == t5_id:
                ws_seqs.append(int(ev["params"]["seq"]))
                if ev["params"]["type"] == "task.completed":
                    break

        # Verify strictly monotonic contiguous sequence starting at after_seq + 1 == 2 with ZERO gaps / ZERO dups!
        expected_ws_seqs = list(range(2, ws_seqs[-1] + 1))
        assert ws_seqs == expected_ws_seqs, f"handoff gap/dup! got={ws_seqs}, expected={expected_ws_seqs}"

        # Verify RPC response arrived strictly BEFORE replayed events on wire!
        resp_pos = next(
            i for i, f in enumerate(ws_obs.all_frames_order) if "result" in f and f["result"].get("task_id") == t5_id
        )
        first_ev_pos = next(
            i
            for i, f in enumerate(ws_obs.all_frames_order)
            if f.get("method") == "task/event" and f["params"].get("task_id") == t5_id
        )
        assert resp_pos < first_ev_pos, "task.attach RPC result MUST precede replayed events!"

        case_results["task-attach-atomic-handoff"] = {
            "status": "PASS",
            "profile": c5["profile"],
            "transport_handoff": "uds->ws",
            "replayed_count": att["replayed"],
            "ws_seqs_received": ws_seqs,
            "gaps": 0,
            "duplicates": 0,
        }

        # ------------------------------------------------------------------
        # Case 6: group-membership-boundary-and-seal
        # ------------------------------------------------------------------
        c6 = cases_by_id["group-membership-boundary-and-seal"]
        g6 = await uds.rpc("group.create", {"policy": "all"})
        g6_id = g6["result"]["group_id"]
        assert g6["result"]["sealed"] is False

        t6 = await uds.rpc(
            "task.submit",
            {"ctx_id": root_ctx_id, "group_id": g6_id, "delta": [{"role": "user", "content": "member 1"}]},
        )
        t6_id = t6["result"]["task_id"]
        # Wait for member 1 to complete
        while True:
            ev = await uds.next_notification(method="task/event", timeout=5.0)
            if ev["params"]["task_id"] == t6_id and ev["params"]["type"] == "task.completed":
                break

        # MUST NOT satisfy before `group.seal`!
        st6_open = await uds.rpc("group.status", {"group_id": g6_id})
        assert st6_open["result"]["state"] == "open", f"open 'all' group satisfied prematurely: {st6_open}"
        assert st6_open["result"]["sealed"] is False

        # Seal -> immediately satisfied!
        seal6 = await uds.rpc("group.seal", {"group_id": g6_id})
        assert seal6["result"]["sealed"] is True and seal6["result"]["state"] == "satisfied"

        # Late submit after seal -> MUST fail with -32014 group_closed!
        late6 = await uds.rpc(
            "task.submit",
            {"ctx_id": root_ctx_id, "group_id": g6_id, "delta": [{"role": "user", "content": "late"}]},
        )
        assert "error" in late6 and late6["error"]["code"] == -32014

        case_results["group-membership-boundary-and-seal"] = {
            "status": "PASS",
            "profile": c6["profile"],
            "pre_seal_state": st6_open["result"]["state"],
            "post_seal_state": seal6["result"]["state"],
            "late_submit_error": late6["error"]["code"],
        }

        # ------------------------------------------------------------------
        # Case 7: group-impossible-quorum
        # ------------------------------------------------------------------
        c7 = cases_by_id["group-impossible-quorum"]
        g7 = await uds.rpc(
            "group.create",
            {"policy": {"quorum": 2}, "expected_members": 2, "cancel_on_fail": True},
        )
        g7_id = g7["result"]["group_id"]

        await uds.rpc(
            "task.submit",
            {
                "ctx_id": root_ctx_id,
                "group_id": g7_id,
                "delta": [{"role": "user", "content": "failing member"}],
                "_test_delay_ms": 20,
                "_test_fail": True,
            },
        )
        await uds.rpc(
            "task.submit",
            {
                "ctx_id": root_ctx_id,
                "group_id": g7_id,
                "delta": [{"role": "user", "content": "slow sibling"}],
                "_test_delay_ms": 3000,
            },
        )

        # Wait for `group/event` type=group.failed reason=quorum_unreachable
        g7_ev = None
        while g7_ev is None:
            ev = await uds.next_notification(method="group/event", timeout=5.0)
            if ev["params"]["group_id"] == g7_id and ev["params"]["type"] == "group.failed":
                g7_ev = ev["params"]
        assert g7_ev["reason"] == "quorum_unreachable"
        st7 = await uds.rpc("group.status", {"group_id": g7_id})
        assert st7["result"]["state"] == "failed"
        assert st7["result"]["cancelled"] == 1

        case_results["group-impossible-quorum"] = {
            "status": "PASS",
            "profile": c7["profile"],
            "group_state": st7["result"]["state"],
            "event_reason": g7_ev["reason"],
            "cancelled_siblings": st7["result"]["cancelled"],
        }

        # ------------------------------------------------------------------
        # Case 8: group-race-sibling-cancel
        # ------------------------------------------------------------------
        c8 = cases_by_id["group-race-sibling-cancel"]
        g8 = await uds.rpc("group.create", {"policy": "race"})
        g8_id = g8["result"]["group_id"]

        await uds.rpc(
            "task.submit",
            {
                "ctx_id": root_ctx_id,
                "group_id": g8_id,
                "delta": [{"role": "user", "content": "fast racer"}],
                "_test_delay_ms": 10,
            },
        )
        for idx in range(2):
            await uds.rpc(
                "task.submit",
                {
                    "ctx_id": root_ctx_id,
                    "group_id": g8_id,
                    "delta": [{"role": "user", "content": f"slow racer {idx}"}],
                    "_test_delay_ms": 3000,
                },
            )

        g8_ev = None
        while g8_ev is None:
            ev = await uds.next_notification(method="group/event", timeout=5.0)
            if ev["params"]["group_id"] == g8_id and ev["params"]["type"] == "group.satisfied":
                g8_ev = ev["params"]

        st8 = await uds.rpc("group.status", {"group_id": g8_id})
        assert st8["result"]["state"] == "satisfied"
        assert len(st8["result"]["winner_task_ids"]) == 1
        assert st8["result"]["cancelled"] == 2

        # 4th late submit MUST fail with -32014
        late8 = await uds.rpc(
            "task.submit",
            {"ctx_id": root_ctx_id, "group_id": g8_id, "delta": [{"role": "user", "content": "too late"}]},
        )
        assert "error" in late8 and late8["error"]["code"] == -32014

        case_results["group-race-sibling-cancel"] = {
            "status": "PASS",
            "profile": c8["profile"],
            "group_state": st8["result"]["state"],
            "winner_task_ids": st8["result"]["winner_task_ids"],
            "cancelled_siblings": st8["result"]["cancelled"],
            "late_submit_error": late8["error"]["code"],
        }

        # ------------------------------------------------------------------
        # Case 9: deadline-fast-fail-admission
        # ------------------------------------------------------------------
        c9 = cases_by_id["deadline-fast-fail-admission"]
        t_dl0 = time.perf_counter()
        dl_err = await uds.rpc(
            "task.submit",
            {
                "ctx_id": root_ctx_id,
                "delta": [{"role": "user", "content": "Tight impossible deadline task"}],
                "schedule": {
                    "class": "agent",
                    "ttft_deadline_ms": 5,
                    "deadline_policy": "drop_if_missed",
                },
            },
        )
        dl_ms = (time.perf_counter() - t_dl0) * 1000.0
        assert "error" in dl_err and dl_err["error"]["code"] == -32020
        assert dl_err["error"]["data"]["phase"] == "admission"
        es9 = await uds.rpc("engine/state.get", {})
        assert es9["result"]["replicas"][0]["counters"]["deadlines_dropped_total"] >= 1

        case_results["deadline-fast-fail-admission"] = {
            "status": "PASS",
            "profile": c9["profile"],
            "error_code": dl_err["error"]["code"],
            "error_data": dl_err["error"]["data"],
            "reject_latency_ms": round(dl_ms, 3),
        }

        # ------------------------------------------------------------------
        # Case 10: ctx-drop-cascade
        # ------------------------------------------------------------------
        c10 = cases_by_id["ctx-drop-cascade"]
        tree_root = (
            await uds.rpc("ctx.fork", {"items": [{"role": "system", "content": "Tree root"}]})
        )["result"]["ctx_id"]
        ch_a = (
            await uds.rpc("ctx.fork", {"parent_ctx_id": tree_root, "items": [{"role": "user", "content": "child A"}]})
        )["result"]["ctx_id"]
        gc_a1 = (
            await uds.rpc("ctx.fork", {"parent_ctx_id": ch_a, "items": [{"role": "user", "content": "grandchild A1"}]})
        )["result"]["ctx_id"]
        ch_b = (
            await uds.rpc("ctx.fork", {"parent_ctx_id": tree_root, "items": [{"role": "user", "content": "child B"}]})
        )["result"]["ctx_id"]

        drop10 = await uds.rpc("ctx.drop", {"ctx_id": tree_root, "cascade": True})
        assert "result" in drop10
        d10 = drop10["result"]
        for fld in c10["expect_fields"]:
            assert fld in d10, f"missing field {fld} in ctx.drop result"
        assert d10["deleted"] is True
        assert set(d10["dropped_ids"]) == {tree_root, ch_a, gc_a1, ch_b}
        assert d10["freed_tokens_est"] > 0

        # Inspecting dropped handles MUST return -32010 ctx_not_found
        miss_r = await uds.rpc("ctx.inspect", {"ctx_id": gc_a1})
        assert "error" in miss_r and miss_r["error"]["code"] == -32010

        case_results["ctx-drop-cascade"] = {
            "status": "PASS",
            "profile": c10["profile"],
            "dropped_count": len(d10["dropped_ids"]),
            "freed_tokens_est": d10["freed_tokens_est"],
            "post_drop_error": miss_r["error"]["code"],
        }

        # ------------------------------------------------------------------
        # Microbenchmark: Same-Host UDS `ctx.inspect` p50/p95/p99 over 1,000 calls!
        # ------------------------------------------------------------------
        # Warm up 50 calls
        for _ in range(50):
            r_w = await uds.rpc("ctx.inspect", {"ctx_id": root_ctx_id})
            assert "result" in r_w

        rtts_us: list[float] = []
        for _ in range(1000):
            t0 = time.perf_counter_ns()
            r_i = await uds.rpc("ctx.inspect", {"ctx_id": root_ctx_id})
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            assert "result" in r_i
            rtts_us.append(dt_us)
        rtts_us.sort()
        uds_rtt_bench = {
            "calls": len(rtts_us),
            "min_us": round(rtts_us[0], 2),
            "p50_us": round(rtts_us[500], 2),
            "mean_us": round(sum(rtts_us) / len(rtts_us), 2),
            "p95_us": round(rtts_us[950], 2),
            "p99_us": round(rtts_us[990], 2),
            "engine1_reference_p50_us": 117.0,
            "target_us": 250.0,
        }

        # ------------------------------------------------------------------
        # Extended Normative Checks (L1/L2/Responses/Zstd-Dict)
        # ------------------------------------------------------------------
        extended_checks: dict[str, Any] = {}

        # A. `ctx.hint` (notification + RPC) + `kv/residency` push on WS!
        shared_hint_ctx = (
            await uds.rpc(
                "ctx.fork",
                {
                    "items": [{"role": "user", "content": "Shared context for kv/residency test"}],
                    "acl": {"share_with": ["token:ws-observer"]},
                },
            )
        )["result"]["ctx_id"]
        # Clear pending WS notifications
        while not ws_obs.notifications.empty():
            ws_obs.notifications.get_nowait()
        # Send `ctx.hint` as JSON-RPC notification (no id -> no response!)
        await uds.notify("ctx.hint", {"ctx_id": shared_hint_ctx, "state": "tool_wait", "eta_ms": 4000})
        kv_ev1 = await ws_obs.next_notification(method="kv/residency", timeout=3.0)
        assert kv_ev1["params"]["ctx_id"] == shared_hint_ctx
        assert kv_ev1["params"]["prev_tier"] == "l1" and kv_ev1["params"]["tier"] == "l1.5"
        h_back = await uds.rpc("ctx.hint", {"ctx_id": shared_hint_ctx, "state": "prefetch", "eta_ms": 50})
        assert h_back["result"]["tier"] == "l1"
        kv_ev2 = await ws_obs.next_notification(method="kv/residency", timeout=3.0)
        assert kv_ev2["params"]["prev_tier"] == "l1.5" and kv_ev2["params"]["tier"] == "l1"
        extended_checks["ctx_hint_and_kv_residency_push"] = "PASS"

        # B. `task.reprioritize` + `task.pause` + `task.resume` (`oasp.cluster.v1`)
        t_pr = (
            await uds.rpc(
                "task.submit",
                {
                    "ctx_id": root_ctx_id,
                    "delta": [{"role": "user", "content": "Pausable task"}],
                    "_test_delay_ms": 2000,
                },
            )
        )["result"]["task_id"]
        await asyncio.sleep(0.03)
        rep_r = await uds.rpc("task.reprioritize", {"task_id": t_pr, "class": "interactive", "priority": 230})
        assert rep_r["result"]["effective_schedule"]["priority"] == 230
        pause_r = await uds.rpc("task.pause", {"task_id": t_pr, "keep_kv": "l1.5"})
        assert pause_r["result"]["paused"] is True and pause_r["result"]["state"] == "preempted"
        resume_r = await uds.rpc("task.resume", {"task_id": t_pr})
        assert resume_r["result"]["resumed"] is True
        await uds.rpc("task.cancel", {"task_id": t_pr})
        extended_checks["task_reprioritize_pause_resume"] = "PASS"

        # C. `wrr_floor` starvation promotion on `gw_small` (`max_slots=1`, `starvation_ms=80`)
        t_hold = (
            await uds_small.rpc(
                "task.submit",
                {"delta": [{"role": "user", "content": "slot holder"}], "_test_delay_ms": 140},
            )
        )["result"]["task_id"]
        t_bg = (
            await uds_small.rpc(
                "task.submit",
                {
                    "delta": [{"role": "user", "content": "starved background"}],
                    "schedule": {"class": "background", "priority": 10},
                },
            )
        )["result"]["task_id"]
        t_hi = (
            await uds_small.rpc(
                "task.submit",
                {
                    "delta": [{"role": "user", "content": "interactive waiter"}],
                    "schedule": {"class": "interactive", "priority": 240},
                },
            )
        )["result"]["task_id"]
        # Wait for all 3 to complete
        done_small: set[str] = set()
        while len(done_small) < 3:
            ev = await uds_small.next_notification(method="task/event", timeout=5.0)
            if ev["params"]["task_id"] in (t_hold, t_bg, t_hi) and ev["params"]["type"] == "task.completed":
                done_small.add(ev["params"]["task_id"])
        es_small = (await uds_small.rpc("engine/state.get", {}))["result"]
        assert es_small["replicas"][0]["counters"]["starvation_promotions_total"] >= 1
        extended_checks["wrr_floor_starvation_promotion"] = {
            "status": "PASS",
            "starvation_promotions_total": es_small["replicas"][0]["counters"]["starvation_promotions_total"],
        }

        # D. `ctx.compose` (experimental disclosed recomputation)
        c_b1 = (await uds.rpc("ctx.fork", {"items": [{"role": "user", "content": "Block 1"}]}))["result"]["ctx_id"]
        c_b2 = (await uds.rpc("ctx.fork", {"items": [{"role": "user", "content": "Block 2"}]}))["result"]["ctx_id"]
        comp = await uds.rpc("ctx.compose", {"blocks": [c_b1, c_b2], "recompute_ratio": 0.15})
        assert comp["result"]["experimental"] is True
        assert comp["result"]["exact_full_attention_equivalent"] is False
        extended_checks["ctx_compose_experimental"] = "PASS"

        # E. §12.1 `/v1/responses` Retention Matrix (5 rows!)
        http_cli = BenchHttpClient(f"http://127.0.0.1:{gw.bound_port}")
        try:
            # Row 1: store=true, cache_retention=default -> persisted (200 on follow-up)
            st, r_keep, _ = await http_cli.post_json(
                "/v1/responses",
                {"model": "deepseek-v4.1-flash", "input": "Remember alpha", "store": True},
            )
            assert st == 200 and r_keep["oasp_ctx_id"]
            st, r_follow, _ = await http_cli.post_json(
                "/v1/responses",
                {"model": "deepseek-v4.1-flash", "previous_response_id": r_keep["id"], "input": "Follow up"},
            )
            assert st == 200

            # Row 2: store=true, cache_retention=none -> persisted, kv_tier="cold"
            st, r_nocache, _ = await http_cli.post_json(
                "/v1/responses",
                {
                    "model": "deepseek-v4.1-flash",
                    "input": "No kv write",
                    "store": True,
                    "x_ominix_cache": {"cache_retention": "none"},
                },
            )
            assert st == 200 and r_nocache["kv_tier"] == "cold" and r_nocache["oasp_ctx_id"]

            # Row 3 & 4: store=false -> NOT persisted (404 on follow-up!)
            st, r_ephem, _ = await http_cli.post_json(
                "/v1/responses",
                {"model": "deepseek-v4.1-flash", "input": "Ephemeral turn", "store": False},
            )
            assert st == 200 and r_ephem["oasp_ctx_id"] is None
            st_404, _, _ = await http_cli.post_json(
                "/v1/responses",
                {"model": "deepseek-v4.1-flash", "previous_response_id": r_ephem["id"], "input": "Should 404"},
            )
            assert st_404 == 404, f"store=false follow-up MUST return 404, got {st_404}"

            # Row 5: generate=false -> eager warm without decode
            st, r_warm, _ = await http_cli.post_json(
                "/v1/responses",
                {"model": "deepseek-v4.1-flash", "input": "Warm only", "generate": False, "store": True},
            )
            assert st == 200 and r_warm["output"] == [] and r_warm["oasp_ctx_id"]
            extended_checks["responses_section12_retention_matrix"] = "PASS (5/5 rows)"
        finally:
            await http_cli.close()

        # F. `straggler_boost` (§9.2 rule 6: >= ceil(0.75 * total) promotes remaining straggler!)
        g_sb = (
            await uds.rpc(
                "group.create",
                {"policy": "all", "expected_members": 4, "straggler_boost": True},
            )
        )["result"]["group_id"]
        for i in range(3):
            await uds.rpc(
                "task.submit",
                {
                    "ctx_id": root_ctx_id,
                    "group_id": g_sb,
                    "delta": [{"role": "user", "content": f"fast member {i}"}],
                    "schedule": {"class": "batch", "priority": 80},
                    "_test_delay_ms": 5,
                },
            )
        straggler_tid = (
            await uds.rpc(
                "task.submit",
                {
                    "ctx_id": root_ctx_id,
                    "group_id": g_sb,
                    "delta": [{"role": "user", "content": "slow straggler"}],
                    "schedule": {"class": "batch", "priority": 80},
                    "_test_delay_ms": 200,
                },
            )
        )["result"]["task_id"]
        saw_straggler_boost = False
        while True:
            ev = await uds.next_notification(method="task/event", timeout=5.0)
            p = ev["params"]
            if p["task_id"] == straggler_tid:
                if p["type"] == "task.reprioritized" and p.get("reason") == "straggler_boost":
                    assert p["effective_schedule"]["priority"] == 105
                    saw_straggler_boost = True
                if p["type"] == "task.completed":
                    break
        assert saw_straggler_boost, "straggler_boost did not fire at >= ceil(0.75 * 4) = 3!"
        extended_checks["group_straggler_boost"] = "PASS (priority 80 -> 105)"

        # G. `ZSTD_createCDict` / `ZSTD_createDDict` mixed-frame interop test
        dict_codecs = CodecEngine()
        # Use a raw content dictionary (valid with ZSTD_createCDict!)
        raw_dict = (
            b'{"jsonrpc":"2.0","method":"task.submit","params":{"ctx_id":"ctx_","delta":[{"role":"user","content":"'
            b'{"role":"assistant","content":"checksum= budget_us= owner= AUDIT_NEEDLE_"}]}'
        ) * 8
        dict_codecs.load_zstd_dict(raw_dict)
        sample = b'{"jsonrpc":"2.0","id":99,"method":"task.submit","params":{"ctx_id":"ctx_123456","delta":[{"role":"user","content":"AUDIT_NEEDLE_042 checksum=abcdef budget_us=120"}]}}'
        c_dict = dict_codecs.compress(sample, "zstd", use_dict=True)
        c_plain = dict_codecs.compress(sample, "zstd", use_dict=False)
        assert dict_codecs.decompress(c_dict, "zstd") == sample
        assert dict_codecs.decompress(c_plain, "zstd") == sample
        assert len(c_dict) < len(c_plain), f"dict compression should beat plain on small RPC: {len(c_dict)} vs {len(c_plain)}"
        extended_checks["zstd_cdict_ddict_interop"] = {
            "status": "PASS",
            "raw_bytes": len(sample),
            "plain_zstd_bytes": len(c_plain),
            "dict_zstd_bytes": len(c_dict),
            "dict_gain_pct": round((1.0 - len(c_dict) / len(c_plain)) * 100.0, 2),
        }

        # H. Canonical `-32022` context_window_exceeded check (§13.1.2)
        ovf_err = await uds.rpc(
            "task.submit",
            {
                "ctx_id": root_ctx_id,
                "delta": [{"role": "user", "content": "Overflow check"}],
                "generation": {"max_output_tokens": 2_000_000},
            },
        )
        assert "error" in ovf_err and ovf_err["error"]["code"] == -32022
        extended_checks["context_window_overflow_32022"] = "PASS"

        passed_count = sum(1 for v in case_results.values() if v["status"] == "PASS")
        return {
            "ok": passed_count == 10,
            "protocol": spec["protocol"],
            "milestone": spec["milestone"],
            "conformance_score": f"{passed_count}/10",
            "cases": case_results,
            "uds_ctx_inspect_rtt": uds_rtt_bench,
            "extended_checks": extended_checks,
        }
    finally:
        await uds.close()
        await ws_obs.close()
        await ws_low.close()
        await ws_rej.close()
        await uds_small.close()
        await gw.stop()
        await gw_small.stop()
        await mock.stop()
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Official OASP-SPEC-1.0-DRAFT Milestone 1 Conformance Runner")
    ap.add_argument(
        "--json-out",
        default=str(STAGE0_DIR / "oasp_conformance_phase1_report.json"),
    )
    args = ap.parse_args()
    report = asyncio.run(run_conformance_suite())
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
