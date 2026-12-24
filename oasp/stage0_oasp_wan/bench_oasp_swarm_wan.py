#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""bench_oasp_swarm_wan.py — Real 3-Arm Low-BW WAN + 128-Way 700K Swarm Benchmark Suite.

Features:
  1. Honest Realistic 700K-Token (~716,800 tok) Codebase Corpus Generator:
     - Draws real, diverse, high-entropy source code from system Python stdlib
       modules (sorted deterministically, zero synthetic repetition!), blended
       with deterministic procedural Rust/C++ systems modules only if needed.
     - Honest Zstd compression ratio is ~3.5x–4.8x (strictly < 10x — zero fake
       repetition cheating!).
     - Embeds `N` (default 128) unique SHA-256 derived verifiable Needle facts
       at evenly spaced depths across the full 700K corpus.
  2. Controlled 5-Mode Ablation Matrix x 3 Network Profiles:
     - Networks: `lan`, `wan_1m_300ms` (1 Mbps, 300ms RTT), `wan_05m_300ms` (0.5 Mbps, 300ms RTT)
     - Modes:
         1. `stateless_raw`   (Baseline OpenAI HTTP JSON, identity)
         2. `stateless_gzip`  (Fair ablation: OpenAI HTTP + gzip)
         3. `stateless_zstd`  (Fair ablation: OpenAI HTTP + zstd)
         4. `oasp_delta_raw`  (OASP Stateful `server_ctx_id` + `ctx.fork_batch`, identity)
         5. `oasp_delta_zstd` (Champion: OASP Stateful + `ctx.fork_batch` + Native Pin + zstd)
  3. Workloads:
     - (a) Single-Turn 700K Warm Follow-up (`TTFT`, `E2E`, `wire_bytes`, Needle check)
     - (b) 128-Way Forked Swarm @ 700K (`fanout_ttft_ms`, `effective_swarm_prefill_tok_s`,
           `raw_output_tok_s`, `effective_ctx_attended_tok_s`, `output_tok_per_min`,
           3-turn `swarm_e2e_s`, `needle_accuracy_pct`, exact speedup breakdown).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pathlib
import re
import sys
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from oasp_swarm_gateway import (  # noqa: E402
    CodecEngine,
    read_http_message,
    set_tcp_nodelay,
)
from wan_shaper import WanShaperConfig, WanShaperServer  # noqa: E402


NETWORK_PROFILES: dict[str, dict[str, float]] = {
    "lan": {"rate_bps": 0.0, "rtt_ms": 0.0},
    "wan_1m_300ms": {"rate_bps": 1_000_000.0, "rtt_ms": 300.0},
    "wan_05m_300ms": {"rate_bps": 500_000.0, "rtt_ms": 300.0},
}

ALL_MODES = (
    "stateless_raw",
    "stateless_gzip",
    "stateless_zstd",
    "oasp_delta_raw",
    "oasp_delta_zstd",
)


# ---------------------------------------------------------------------------
# Realistic 700K-Token Codebase Corpus + 128 Verifiable Needles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NeedleSpec:
    index: int
    tag: str
    subsystem: str
    checksum: str
    budget_us: int
    owner: str
    depth_frac: float

    def line(self) -> str:
        return (
            f"# [{self.tag}] subsystem={self.subsystem} "
            f"checksum={self.checksum} budget_us={self.budget_us} owner={self.owner}"
        )

    def question_turn1(self) -> str:
        return (
            f"Locate {self.tag} in the repository corpus above and reply with "
            f"its exact checksum and budget_us in the format "
            f"'checksum=<hex> budget_us=<int>'."
        )

    def question_turn_followup(self, turn_idx: int) -> str:
        return (
            f"Turn {turn_idx} verification for {self.tag}: confirm the owner and "
            f"re-state checksum=<hex> budget_us=<int>."
        )


@dataclass
class RealisticCorpus:
    text: str
    target_tokens: int
    estimated_tokens: int
    raw_utf8_bytes: int
    needles: list[NeedleSpec]
    source_files_used: int
    compression_audit: dict[str, Any]


def _procedural_fallback_module(mod_idx: int) -> str:
    """High-entropy deterministic Rust/C++ systems module fallback if stdlib < target size."""
    seed = hashlib.sha256(f"oasp-corpus-mod-{mod_idx}".encode("utf-8")).digest()
    lines = [
        f"// === file: crates/kernel_mod_{mod_idx:04d}/src/lib.rs ===",
        f"pub const MODULE_SIG_{mod_idx:04d}: u64 = 0x{seed[:8].hex()};",
    ]
    for fn_i in range(40):
        h = hashlib.sha256(f"{mod_idx}:{fn_i}:{seed.hex()}".encode("utf-8")).hexdigest()
        a, b, c = int(h[0:4], 16), int(h[4:8], 16), int(h[8:12], 16)
        lines.append(
            f"pub fn dispatch_{h[:8]}(lane: usize, acc: &mut [u32], stride: usize) -> u64 {{"
        )
        lines.append(
            f"    let mask: u64 = 0x{h[12:24]}; let mut s = (lane as u64).wrapping_mul({a | 1});"
        )
        lines.append(
            f"    for k in (0..acc.len()).step_by((stride | 1).min(17)) {{"
        )
        lines.append(
            f"        let v = (acc[k] as u64) ^ mask.rotate_left(((k + {b % 31}) & 63) as u32);"
        )
        lines.append(
            f"        acc[k] = ((v.wrapping_add({c})) & 0xffff_ffff) as u32; s ^= v;"
        )
        lines.append("    }")
        lines.append(f"    s.wrapping_xor(0x{h[24:36]})")
        lines.append("}")
    return "\n".join(lines) + "\n"


def _collect_real_stdlib_sources(target_bytes: int) -> tuple[list[str], int]:
    """Gather deterministic, diverse, real source code files from Python stdlib."""
    candidates: list[pathlib.Path] = []
    for root in (
        pathlib.Path("/usr/lib/python3.12"),
        pathlib.Path("/usr/lib/python3.14"),
        pathlib.Path("/usr/local/lib/python3.14"),
        pathlib.Path("/usr/lib/python3.11"),
        pathlib.Path("/usr/lib/python3.10"),
    ):
        if root.is_dir():
            for p in sorted(root.rglob("*.py")):
                s = str(p)
                if any(
                    skip in s
                    for skip in ("/test/", "/tests/", "__pycache__", "site-packages", "dist-packages")
                ):
                    continue
                if p.is_file():
                    candidates.append(p)
            if candidates:
                break

    # Deduplicate by filename stem & sort deterministically for cross-host stability
    seen_names: set[str] = set()
    unique_files: list[pathlib.Path] = []
    for p in candidates:
        rel = p.name
        if rel in seen_names:
            continue
        seen_names.add(rel)
        unique_files.append(p)

    # Interleave files across alphabet so entropy is uniform throughout the corpus
    ordered: list[pathlib.Path] = []
    stride = 7
    if unique_files:
        for offset in range(stride):
            ordered.extend(unique_files[offset::stride])

    chunks: list[str] = []
    total_len = 0
    files_used = 0
    for p in ordered:
        if total_len >= target_bytes:
            break
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(content) < 400:
            continue
        block = f"\n# === FILE: {p.name} ({len(content)} bytes) ===\n{content}\n"
        chunks.append(block)
        total_len += len(block)
        files_used += 1

    # Supplement with deterministic high-entropy Rust modules only if stdlib wasn't large enough
    mod_idx = 0
    while total_len < target_bytes:
        block = _procedural_fallback_module(mod_idx)
        chunks.append(block)
        total_len += len(block)
        mod_idx += 1

    return chunks, files_used


def build_realistic_repo_corpus(
    *,
    target_tokens: int = 716_800,
    num_needles: int = 128,
    chars_per_token: float = 4.0,
    codecs: CodecEngine | None = None,
) -> RealisticCorpus:
    """Build deterministic ~700K-token real codebase corpus with N evenly spaced unique Needles."""
    codec_eng = codecs or CodecEngine()
    target_bytes = int(target_tokens * chars_per_token)
    raw_chunks, files_used = _collect_real_stdlib_sources(target_bytes + 65_536)
    base_text = "".join(raw_chunks)[:target_bytes]

    # Create N deterministic unique verifiable Needle specs
    subsystems = (
        "kv_pager", "mla_indexer", "moe_router", "pcie_allreduce",
        "prefix_trie", "oasp_lease", "zstd_framer", "cuda_graph",
    )
    needles: list[NeedleSpec] = []
    for i in range(num_needles):
        h = hashlib.sha256(f"oasp-swarm-needle-v1-{i:04d}".encode("utf-8")).hexdigest()
        budget_us = 1000 + (int(h[12:16], 16) % 9000)
        depth_frac = (i + 0.5) / max(1, num_needles)
        needles.append(
            NeedleSpec(
                index=i,
                tag=f"AUDIT_NEEDLE_{i:03d}",
                subsystem=f"{subsystems[i % len(subsystems)]}_{i:03d}",
                checksum=h[:12],
                budget_us=budget_us,
                owner=f"squad_{h[16:20]}",
                depth_frac=round(depth_frac, 4),
            )
        )

    # Inject needles at evenly spaced line boundaries across the full corpus
    parts: list[str] = []
    prev_pos = 0
    total_chars = len(base_text)
    for nd in needles:
        pos = int(nd.depth_frac * total_chars)
        nl = base_text.find("\n", pos)
        if nl != -1 and nl < total_chars - 1:
            pos = nl + 1
        pos = max(prev_pos, min(total_chars, pos))
        parts.append(base_text[prev_pos:pos])
        parts.append(nd.line() + "\n")
        prev_pos = pos
    parts.append(base_text[prev_pos:])
    final_text = "".join(parts)

    raw_bytes = final_text.encode("utf-8")
    est_tokens = max(1, int(round(len(final_text) / chars_per_token)))

    # Audit honest compression ratios on the actual 700K corpus!
    audit: dict[str, Any] = {
        "raw_utf8_bytes": len(raw_bytes),
        "zstd_backend": codec_eng.zstd_backend,
    }
    gz_bytes = codec_eng.compress(raw_bytes, "gzip")
    audit["gzip_bytes"] = len(gz_bytes)
    audit["gzip_ratio"] = round(len(raw_bytes) / max(1, len(gz_bytes)), 3)

    if codec_eng.supports("zstd"):
        zst_bytes = codec_eng.compress(raw_bytes, "zstd")
        audit["zstd_bytes"] = len(zst_bytes)
        audit["zstd_ratio"] = round(len(raw_bytes) / max(1, len(zst_bytes)), 3)

    if codec_eng.supports("br"):
        br_bytes = codec_eng.compress(raw_bytes, "br")
        audit["br_bytes"] = len(br_bytes)
        audit["br_ratio"] = round(len(raw_bytes) / max(1, len(br_bytes)), 3)

    return RealisticCorpus(
        text=final_text,
        target_tokens=target_tokens,
        estimated_tokens=est_tokens,
        raw_utf8_bytes=len(raw_bytes),
        needles=needles,
        source_files_used=files_used,
        compression_audit=audit,
    )


def score_needle_response(needle: NeedleSpec, text: str) -> bool:
    """Verify exact checksum and budget_us presence in model response."""
    if not text:
        return False
    low = text.lower()
    return (needle.checksum.lower() in low) and (str(needle.budget_us) in low)


# ---------------------------------------------------------------------------
# Wire-Accurate Compressed HTTP/1.1 Keep-Alive Benchmark Client
# ---------------------------------------------------------------------------


class BenchHttpClient:
    """Keep-alive HTTP/1.1 client with multi-codec compression & exact wire byte accounting."""

    def __init__(
        self,
        base_url: str,
        *,
        codecs: CodecEngine | None = None,
        max_connections: int = 128,
        api_key: str = "",
    ) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        self.scheme = parsed.scheme or "http"
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.codecs = codecs or CodecEngine()
        self.api_key = api_key
        self._sem = asyncio.Semaphore(max(1, max_connections))
        self._idle: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []

        self.raw_tx_bytes = 0
        self.wire_tx_bytes = 0
        self.raw_rx_bytes = 0
        self.wire_rx_bytes = 0

    def reset_counters(self) -> None:
        self.raw_tx_bytes = 0
        self.wire_tx_bytes = 0
        self.raw_rx_bytes = 0
        self.wire_rx_bytes = 0

    async def close(self) -> None:
        while self._idle:
            _, w = self._idle.pop()
            try:
                w.close()
                await w.wait_closed()
            except Exception:
                pass

    async def _acquire(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        while self._idle:
            r, w = self._idle.pop()
            if not w.is_closing() and not r.at_eof():
                return r, w
            try:
                w.close()
            except Exception:
                pass
        r, w = await asyncio.open_connection(
            self.host, self.port, ssl=(self.scheme == "https")
        )
        set_tcp_nodelay(w)
        return r, w

    def _release(self, r: asyncio.StreamReader, w: asyncio.StreamWriter, reusable: bool) -> None:
        if reusable and not w.is_closing():
            self._idle.append((r, w))
        else:
            try:
                w.close()
            except Exception:
                pass

    async def post_json(
        self,
        path: str,
        payload: Any,
        *,
        encoding: str = "identity",
        timeout: float = 3600.0,
        track: bool = True,
    ) -> tuple[int, Any, dict[str, int]]:
        raw_req = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        wire_req = (
            self.codecs.compress(raw_req, encoding)
            if encoding not in ("", "identity", "none")
            else raw_req
        )
        hdrs = {
            "Host": f"{self.host}:{self.port}",
            "Content-Type": "application/json",
            "Content-Length": str(len(wire_req)),
            "Accept-Encoding": encoding if encoding not in ("", "none") else "identity",
            "Connection": "keep-alive",
        }
        if encoding not in ("", "identity", "none"):
            hdrs["Content-Encoding"] = encoding
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"

        req_head = (
            f"POST {path} HTTP/1.1\r\n"
            + "\r\n".join(f"{k}: {v}" for k, v in hdrs.items())
            + "\r\n\r\n"
        ).encode("latin-1")
        wire_full = req_head + wire_req

        async with self._sem:
            last_exc: Exception | None = None
            for attempt in range(2):
                r, w = await self._acquire()
                try:
                    w.write(wire_full)
                    await w.drain()
                    status_line, resp_hdrs, resp_body, _ = await read_http_message(
                        r, is_response=True, timeout=timeout
                    )
                    if not status_line:
                        raise ConnectionResetError("connection closed")
                    status = int(status_line.split(" ", 2)[1])
                    reusable = resp_hdrs.get("connection", "").lower() != "close"
                    self._release(r, w, reusable)

                    resp_enc = resp_hdrs.get("content-encoding", "")
                    raw_resp = (
                        self.codecs.decompress(resp_body, resp_enc)
                        if resp_enc and resp_body
                        else resp_body
                    )
                    if track:
                        self.raw_tx_bytes += len(raw_req)
                        self.wire_tx_bytes += len(wire_req)
                        self.raw_rx_bytes += len(raw_resp)
                        self.wire_rx_bytes += len(resp_body)

                    parsed = json.loads(raw_resp.decode("utf-8")) if raw_resp else {}
                    byte_info = {
                        "raw_tx_bytes": len(raw_req),
                        "wire_tx_bytes": len(wire_req),
                        "raw_rx_bytes": len(raw_resp),
                        "wire_rx_bytes": len(resp_body),
                    }
                    return status, parsed, byte_info
                except Exception as exc:
                    self._release(r, w, False)
                    last_exc = exc
                    if attempt == 0:
                        continue
            assert last_exc is not None
            raise last_exc


# ---------------------------------------------------------------------------
# Controlled Benchmark Runner (Single-Turn 700K + 128-Way 3-Turn Swarm)
# ---------------------------------------------------------------------------


def _mode_encoding(mode: str) -> str:
    if mode.endswith("_zstd"):
        return "zstd"
    if mode.endswith("_gzip"):
        return "gzip"
    if mode.endswith("_br"):
        return "br"
    return "identity"


async def run_single_mode(
    *,
    gateway_url: str,
    model: str,
    mode: str,
    network_name: str,
    corpus: RealisticCorpus,
    swarm_ways: int,
    turns: int,
    max_tokens: int,
    stateless_sample_n: int = 0,
    codecs: CodecEngine | None = None,
    api_key: str = "",
) -> dict[str, Any]:
    """Run Workload (a) Single-Turn Warm Follow-up + Workload (b) N-Way Swarm for one mode."""
    encoding = _mode_encoding(mode)
    is_oasp = mode.startswith("oasp_")
    client = BenchHttpClient(
        gateway_url,
        codecs=codecs,
        max_connections=min(128, max(8, swarm_ways)),
        api_key=api_key,
    )
    sys_msg = {
        "role": "system",
        "content": (
            "You are a precision codebase auditor. Answer each query strictly "
            "from the repository corpus provided.\n\n" + corpus.text
        ),
    }

    try:
        # --------------------------------------------------------------
        # Workload (a): Single-Turn 700K Warm Follow-up
        # --------------------------------------------------------------
        nd0 = corpus.needles[0]
        if is_oasp:
            # 1. Upload & warm root 700K context ONCE
            t_warm0 = time.monotonic()
            st, c_resp, warm_bytes = await client.post_json(
                "/v1/oasp/rpc",
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "ctx.create",
                    "params": {
                        "model": model,
                        "messages": [sys_msg],
                        "warm": True,
                        "pin_ttl_ms": 600_000,
                    },
                },
                encoding=encoding,
                track=False,
            )
            assert st == 200 and "result" in c_resp, f"ctx.create failed: {c_resp}"
            root_ctx_id = c_resp["result"]["ctx_id"]
            warm_ms = (time.monotonic() - t_warm0) * 1000.0

            # 2. Warm follow-up turn (sends ONLY tiny delta + server_ctx_id!)
            client.reset_counters()
            t0 = time.monotonic()
            st, r1, b1 = await client.post_json(
                "/v1/oasp/rpc",
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "task.submit",
                    "params": {
                        "ctx_id": root_ctx_id,
                        "delta": [{"role": "user", "content": nd0.question_turn1()}],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "append_to_ctx": False,
                    },
                },
                encoding=encoding,
            )
            e2e_s1 = (time.monotonic() - t0) * 1000.0
            assert st == 200 and "result" in r1, f"task.submit failed: {r1}"
            s1_text = r1["result"].get("content", "")
            s1_usage = r1["result"].get("usage") or {}
        else:
            # Stateless: warm 1-token prefix first, then follow-up MUST re-upload full 700K!
            t_warm0 = time.monotonic()
            st, _, warm_bytes = await client.post_json(
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [sys_msg, {"role": "user", "content": "Acknowledge corpus loaded."}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                },
                encoding=encoding,
                track=False,
            )
            assert st == 200
            warm_ms = (time.monotonic() - t_warm0) * 1000.0

            client.reset_counters()
            t0 = time.monotonic()
            st, r1, b1 = await client.post_json(
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [sys_msg, {"role": "user", "content": nd0.question_turn1()}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                },
                encoding=encoding,
            )
            e2e_s1 = (time.monotonic() - t0) * 1000.0
            assert st == 200, f"stateless single failed: {r1}"
            s1_text = str(((r1.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            s1_usage = r1.get("usage") or {}
            root_ctx_id = None

        single_turn_metrics = {
            "warm_setup_ms": round(warm_ms, 2),
            "warm_wire_tx_bytes": warm_bytes["wire_tx_bytes"],
            "followup_e2e_ms": round(e2e_s1, 2),
            "followup_ttft_est_ms": round(e2e_s1, 2),
            "wire_tx_bytes": b1["wire_tx_bytes"],
            "wire_rx_bytes": b1["wire_rx_bytes"],
            "raw_tx_bytes": b1["raw_tx_bytes"],
            "raw_rx_bytes": b1["raw_rx_bytes"],
            "prompt_tokens": int(s1_usage.get("prompt_tokens") or corpus.estimated_tokens),
            "completion_tokens": int(s1_usage.get("completion_tokens") or 0),
            "needle_correct": score_needle_response(nd0, s1_text),
        }

        # --------------------------------------------------------------
        # Workload (b): N-Way Forked Swarm @ 700K (Multi-Turn)
        # --------------------------------------------------------------
        client.reset_counters()
        active_needles = corpus.needles[:swarm_ways]
        actual_ways = swarm_ways
        measurement_scope = f"full_{swarm_ways}"
        if (not is_oasp) and stateless_sample_n > 0 and stateless_sample_n < swarm_ways:
            actual_ways = stateless_sample_n
            measurement_scope = f"sampled_{actual_ways}_of_{swarm_ways}"

        t_swarm0 = time.monotonic()
        total_prompt_tokens = 0
        total_cached_tokens = 0
        total_comp_tokens = 0
        turn1_prompt_tokens = 0
        needle_hits = 0
        fanout_ttft_ms = 0.0

        if is_oasp:
            assert root_ctx_id is not None
            # Turn 1: Single-RTT `ctx.fork_batch` fans out ALL 128 children at once!
            t_t1 = time.monotonic()
            children_spec = [
                {
                    "label": f"worker_{i:03d}",
                    "delta": [{"role": "user", "content": active_needles[i].question_turn1()}],
                }
                for i in range(swarm_ways)
            ]
            st, fb_resp, _ = await client.post_json(
                "/v1/oasp/rpc",
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "ctx.fork_batch",
                    "params": {
                        "parent_ctx_id": root_ctx_id,
                        "children": children_spec,
                        "execute": True,
                        "group_policy": "all",
                        "model": model,
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "concurrency": swarm_ways,
                    },
                },
                encoding=encoding,
            )
            t1_ms = (time.monotonic() - t_t1) * 1000.0
            assert st == 200 and "result" in fb_resp, f"ctx.fork_batch failed: {fb_resp}"
            fb_res = fb_resp["result"]
            fanout_ttft_ms = t1_ms
            agg = fb_res.get("aggregate_usage") or {}
            turn1_prompt_tokens = int(agg.get("prompt_tokens") or (swarm_ways * corpus.estimated_tokens))
            total_prompt_tokens += turn1_prompt_tokens
            total_cached_tokens += int(agg.get("cached_tokens") or 0)
            total_comp_tokens += int(agg.get("completion_tokens") or 0)

            child_ids: list[str] = []
            for item in fb_res.get("children", []):
                idx = int(item["index"])
                child_ids.append(str(item["ctx_id"]))
                if score_needle_response(active_needles[idx], str(item.get("content", ""))):
                    needle_hits += 1

            # Turns 2..T: Single-RTT `task.submit_batch` across all 128 child ctx_ids!
            for turn_idx in range(2, turns + 1):
                tasks_spec = [
                    {
                        "ctx_id": child_ids[i],
                        "delta": [
                            {"role": "user", "content": active_needles[i].question_turn_followup(turn_idx)}
                        ],
                    }
                    for i in range(swarm_ways)
                ]
                st, sb_resp, _ = await client.post_json(
                    "/v1/oasp/rpc",
                    {
                        "jsonrpc": "2.0",
                        "id": 10 + turn_idx,
                        "method": "task.submit_batch",
                        "params": {
                            "tasks": tasks_spec,
                            "max_tokens": max_tokens,
                            "temperature": 0.0,
                            "concurrency": swarm_ways,
                        },
                    },
                    encoding=encoding,
                )
                assert st == 200 and "result" in sb_resp, f"task.submit_batch failed: {sb_resp}"
                agg_t = sb_resp["result"].get("aggregate_usage") or {}
                total_prompt_tokens += int(agg_t.get("prompt_tokens") or (swarm_ways * corpus.estimated_tokens))
                total_cached_tokens += int(agg_t.get("cached_tokens") or 0)
                total_comp_tokens += int(agg_t.get("completion_tokens") or 0)

            # Clean drop of root + 128 children + native unpin!
            await client.post_json(
                "/v1/oasp/rpc",
                {
                    "jsonrpc": "2.0",
                    "id": 999,
                    "method": "ctx.drop",
                    "params": {"ctx_id": root_ctx_id, "cascade": True},
                },
                encoding=encoding,
                track=False,
            )
            scale_factor = 1.0
        else:
            # Stateless OpenAI HTTP: EVERY worker on EVERY turn MUST re-upload full 700K!
            histories: list[list[dict[str, Any]]] = [[sys_msg] for _ in range(actual_ways)]
            for turn_idx in range(1, turns + 1):
                t_turn0 = time.monotonic()

                async def _stateless_worker(i: int) -> tuple[int, str, dict[str, Any]]:
                    q = (
                        active_needles[i].question_turn1()
                        if turn_idx == 1
                        else active_needles[i].question_turn_followup(turn_idx)
                    )
                    msgs = [*histories[i], {"role": "user", "content": q}]
                    st_w, resp_w, _ = await client.post_json(
                        "/v1/chat/completions",
                        {
                            "model": model,
                            "messages": msgs,
                            "max_tokens": max_tokens,
                            "temperature": 0.0,
                        },
                        encoding=encoding,
                    )
                    assert st_w == 200, f"stateless worker {i} failed: {resp_w}"
                    txt = str(((resp_w.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                    histories[i] = [*msgs, {"role": "assistant", "content": txt}]
                    return i, txt, resp_w.get("usage") or {}

                res_list = await asyncio.gather(*[_stateless_worker(i) for i in range(actual_ways)])
                turn_ms = (time.monotonic() - t_turn0) * 1000.0
                if turn_idx == 1:
                    fanout_ttft_ms = turn_ms
                for i, txt, usage in res_list:
                    pt = int(usage.get("prompt_tokens") or corpus.estimated_tokens)
                    ct = int(usage.get("completion_tokens") or 0)
                    cd = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                    total_prompt_tokens += pt
                    total_cached_tokens += cd
                    total_comp_tokens += ct
                    if turn_idx == 1:
                        turn1_prompt_tokens += pt
                        if score_needle_response(active_needles[i], txt):
                            needle_hits += 1

            scale_factor = float(swarm_ways) / float(actual_ways)

        measured_e2e_s = max(1e-6, time.monotonic() - t_swarm0)
        # Scale only when caller explicitly requested `--stateless-sample-n`!
        eff_fanout_ttft_ms = fanout_ttft_ms * scale_factor
        eff_e2e_s = measured_e2e_s * scale_factor
        eff_turn1_prompt = int(round(turn1_prompt_tokens * scale_factor))
        eff_total_prompt = int(round(total_prompt_tokens * scale_factor))
        eff_total_comp = int(round(total_comp_tokens * scale_factor))
        eff_wire_tx = int(round(client.wire_tx_bytes * scale_factor))
        eff_wire_rx = int(round(client.wire_rx_bytes * scale_factor))
        eff_raw_tx = int(round(client.raw_tx_bytes * scale_factor))
        eff_raw_rx = int(round(client.raw_rx_bytes * scale_factor))

        eff_swarm_prefill_tok_s = eff_turn1_prompt / max(1e-6, eff_fanout_ttft_ms / 1000.0)
        raw_output_tok_s = eff_total_comp / eff_e2e_s
        eff_ctx_attended_tok_s = eff_total_prompt / eff_e2e_s
        output_tok_per_min = raw_output_tok_s * 60.0
        needle_acc_pct = round((needle_hits / max(1, actual_ways)) * 100.0, 2)

        return {
            "mode": mode,
            "network": network_name,
            "encoding": encoding,
            "swarm_ways": swarm_ways,
            "turns": turns,
            "measurement_scope": measurement_scope,
            "measured_ways": actual_ways,
            "single_turn_700k": single_turn_metrics,
            "swarm": {
                "fanout_ttft_ms": round(eff_fanout_ttft_ms, 2),
                "measured_wall_e2e_s": round(measured_e2e_s, 4),
                "swarm_e2e_s": round(eff_e2e_s, 4),
                "effective_swarm_prefill_tok_s": round(eff_swarm_prefill_tok_s, 1),
                "raw_output_tok_s": round(raw_output_tok_s, 2),
                "output_tok_per_min": round(output_tok_per_min, 1),
                "effective_ctx_attended_tok_s": round(eff_ctx_attended_tok_s, 1),
                "turn1_logical_prompt_tokens": eff_turn1_prompt,
                "total_logical_prompt_tokens": eff_total_prompt,
                "total_cached_tokens": int(round(total_cached_tokens * scale_factor)),
                "total_completion_tokens": eff_total_comp,
                "wire_tx_bytes": eff_wire_tx,
                "wire_rx_bytes": eff_wire_rx,
                "raw_tx_bytes": eff_raw_tx,
                "raw_rx_bytes": eff_raw_rx,
                "wire_total_bytes": eff_wire_tx + eff_wire_rx,
                "needle_hits": needle_hits,
                "needle_tested": actual_ways,
                "needle_accuracy_pct": needle_acc_pct,
            },
        }
    finally:
        await client.close()


def compute_ablation_breakdown(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact per-network ablation speedups & wire reduction ratios."""
    by_net: dict[str, dict[str, dict[str, Any]]] = {}
    for r in results:
        by_net.setdefault(r["network"], {})[r["mode"]] = r

    summary: dict[str, Any] = {}
    for net, modes_map in by_net.items():
        base = modes_map.get("stateless_raw")
        net_out: dict[str, Any] = {}
        for mode, rec in modes_map.items():
            entry: dict[str, Any] = {
                "single_followup_ms": rec["single_turn_700k"]["followup_e2e_ms"],
                "single_wire_tx_bytes": rec["single_turn_700k"]["wire_tx_bytes"],
                "swarm_fanout_ttft_ms": rec["swarm"]["fanout_ttft_ms"],
                "swarm_e2e_s": rec["swarm"]["swarm_e2e_s"],
                "swarm_wire_tx_bytes": rec["swarm"]["wire_tx_bytes"],
                "effective_swarm_prefill_tok_s": rec["swarm"]["effective_swarm_prefill_tok_s"],
                "needle_accuracy_pct": rec["swarm"]["needle_accuracy_pct"],
            }
            if base is not None:
                entry["single_speedup_vs_raw"] = round(
                    base["single_turn_700k"]["followup_e2e_ms"]
                    / max(1e-6, rec["single_turn_700k"]["followup_e2e_ms"]),
                    2,
                )
                entry["swarm_e2e_speedup_vs_raw"] = round(
                    base["swarm"]["swarm_e2e_s"] / max(1e-6, rec["swarm"]["swarm_e2e_s"]),
                    2,
                )
                entry["swarm_wire_reduction_vs_raw"] = round(
                    base["swarm"]["wire_tx_bytes"] / max(1, rec["swarm"]["wire_tx_bytes"]),
                    2,
                )
            net_out[mode] = entry
        summary[net] = net_out
    return summary


async def run_benchmark_matrix(args: argparse.Namespace) -> dict[str, Any]:
    codecs = CodecEngine()
    corpus = build_realistic_repo_corpus(
        target_tokens=args.target_tokens,
        num_needles=max(args.swarm_ways, 128),
        codecs=codecs,
    )
    print(
        f"[corpus] target={args.target_tokens} est_tok={corpus.estimated_tokens} "
        f"raw_bytes={corpus.raw_utf8_bytes:,} files={corpus.source_files_used} "
        f"audit={corpus.compression_audit}",
        flush=True,
    )

    gw_parsed = urllib.parse.urlparse(args.gateway_url)
    gw_host = gw_parsed.hostname or "127.0.0.1"
    gw_port = gw_parsed.port or 18080

    networks = [n.strip() for n in args.networks.split(",") if n.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results: list[dict[str, Any]] = []

    for net in networks:
        if net not in NETWORK_PROFILES:
            raise ValueError(f"Unknown network profile: {net}")
        prof = NETWORK_PROFILES[net]
        shaper: WanShaperServer | None = None
        target_url = args.gateway_url

        if args.use_wan_shaper and (prof["rate_bps"] > 0 or prof["rtt_ms"] > 0):
            shaper = WanShaperServer(
                WanShaperConfig(
                    listen_host="127.0.0.1",
                    listen_port=0,
                    upstream_host=gw_host,
                    upstream_port=gw_port,
                    rate_bps=prof["rate_bps"],
                    rtt_ms=prof["rtt_ms"],
                )
            )
            await shaper.start()
            target_url = f"http://127.0.0.1:{shaper.bound_port}"

        try:
            for mode in modes:
                print(f"[run] net={net} mode={mode} ways={args.swarm_ways} turns={args.turns}...", flush=True)
                res = await run_single_mode(
                    gateway_url=target_url,
                    model=args.model,
                    mode=mode,
                    network_name=net,
                    corpus=corpus,
                    swarm_ways=args.swarm_ways,
                    turns=args.turns,
                    max_tokens=args.max_tokens,
                    stateless_sample_n=args.stateless_sample_n,
                    codecs=codecs,
                    api_key=args.api_key,
                )
                if shaper is not None:
                    res["shaper_stats"] = shaper.stats()
                    shaper.reset_stats()
                results.append(res)
                print(
                    f"  -> single={res['single_turn_700k']['followup_e2e_ms']:.1f}ms "
                    f"swarm_e2e={res['swarm']['swarm_e2e_s']:.3f}s "
                    f"prefill={res['swarm']['effective_swarm_prefill_tok_s']:,.0f} tok/s "
                    f"wire_tx={res['swarm']['wire_tx_bytes']:,}B "
                    f"needle={res['swarm']['needle_accuracy_pct']:.1f}%",
                    flush=True,
                )
        finally:
            if shaper is not None:
                await shaper.stop()

    report = {
        "benchmark": "oasp_swarm_wan_v1",
        "model": args.model,
        "gateway_url": args.gateway_url,
        "corpus": {
            "target_tokens": corpus.target_tokens,
            "estimated_tokens": corpus.estimated_tokens,
            "raw_utf8_bytes": corpus.raw_utf8_bytes,
            "num_needles": len(corpus.needles),
            "source_files_used": corpus.source_files_used,
            "compression_audit": corpus.compression_audit,
        },
        "results": results,
        "ablation_summary": compute_ablation_breakdown(results),
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[report] wrote {args.json_out}", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="3-Arm Low-BW WAN + 128-Way 700K Swarm Benchmark")
    ap.add_argument("--gateway-url", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--networks", default="lan,wan_1m_300ms,wan_05m_300ms")
    ap.add_argument("--modes", default=",".join(ALL_MODES))
    ap.add_argument("--target-tokens", type=int, default=716_800)
    ap.add_argument("--swarm-ways", type=int, default=128)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument(
        "--use-wan-shaper",
        action="store_true",
        help="Use built-in TCP wan_shaper.py proxy (disable when using external tc netem)",
    )
    ap.add_argument(
        "--stateless-sample-n",
        type=int,
        default=0,
        help="Optional sample size K<swarm_ways for slow WAN stateless baselines (0=full)",
    )
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    report = asyncio.run(run_benchmark_matrix(args))
    print(json.dumps(report["ablation_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
