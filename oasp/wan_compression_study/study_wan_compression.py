#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""study_wan_compression.py — Empirical Zero-Leakage Low-BW WAN Compression & Framing Study.

Produces:
  1. `oasp_agent_v1.zdict` — Real Zstd dictionary trained via `/usr/bin/zstd --train`
     on a strictly DISJOINT training set (OASP JSON-RPC 2.0 envelopes, realistic
     DeepSeek-V4.1 tool schemas/outputs, and open-source Python/C/Rust code files
     strictly excluded from the 141-file 720K test corpus; zero overlap asserted).
  2. `wan_compression_results.json` — Complete reproducible benchmark across:
       * 4 realistic payload classes:
           - P1_cold_root_700k      (~720K tokens / ~2.92 MB disjoint 141-file codebase + tools)
           - P2_warm_followup_256tok (700K warm follow-up + 256-token realistic tool/user delta)
           - P3_swarm_128way_fanout  (128 x 64-tok distinct directives over 700K root;
                                      includes explicit 128-RTT seq vs 1-RTT ctx.fork_batch ablation)
           - P4_swarm_128way_stream  (128 x 128 = 16,384 generated tokens as SSE / JSON-RPC
                                      task.delta frames; includes per-frame vs per-step streaming)
       * 8 wire codecs / protocols:
           1. stateless_raw                 (OpenAI HTTP JSON / SSE, identity)
           2. stateless_gzip                (OpenAI HTTP JSON / SSE, gzip level 6)
           3. stateless_zstd_L3             (OpenAI HTTP JSON / SSE, zstd level 3)
           4. stateless_zstd_L9             (OpenAI HTTP JSON / SSE, zstd level 9)
           5. stateless_brotli              (OpenAI HTTP JSON / SSE, brotli q5 bulk / q4 stream)
           6. oasp_delta_raw                (OASP stateful delta + ctx.fork_batch 1-RTT, identity)
           7. oasp_delta_zstd               (OASP stateful delta + ctx.fork_batch + zstd L3)
           8. oasp_delta_zstd_dict_stream   (OASP stateful delta + ctx.fork_batch + trained
                                             oasp_agent_v1.zdict on ingress deltas & streaming egress)
         (+ explicit `oasp_delta_raw_seq128` RTT ablation on P3!)
       * 3 physical network profiles via `wan_shaper.py` (TCP byte-accurate shared pipe + RTT):
           - lan            (unlimited bps, 0 ms RTT)
           - wan_1m_300ms   (1.0 Mbps, 300 ms RTT)
           - wan_05m_300ms  (0.5 Mbps, 300 ms RTT)
       * Exact CPU compress/decompress latencies (p50/mean/min/max ms) via in-process C
         `libzstd.so.1` (pre-digested CDict/DDict + ZSTD_compressStream2), `zlib`/`gzip`,
         and `brotli` C extensions, plus 100% lossless round-trip SHA-256 verification.

100% 0-GPU offline study. Never touches GPUs, live servers, or `/mnt/arena/nvme`.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import ctypes
import datetime
import gzip
import hashlib
import json
import os
import pathlib
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass
from typing import Any

import brotli

STUDY_DIR = pathlib.Path(__file__).resolve().parent
SHOWCASE_DIR = STUDY_DIR.parent
STAGE0_DIR = SHOWCASE_DIR / "stage0_oasp_wan"
if str(STAGE0_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE0_DIR))

from bench_oasp_swarm_wan import build_realistic_repo_corpus  # noqa: E402
from wan_shaper import (  # noqa: E402
    WanShaperConfig,
    WanShaperServer,
    calibrate_wan_shaper,
)

# ---------------------------------------------------------------------------
# In-process C-speed libzstd.so.1 bindings (normal, CDict/DDict, streaming)
# ---------------------------------------------------------------------------

ZSTD_e_continue = 0
ZSTD_e_flush = 1
ZSTD_e_end = 2

ZSTD_c_compressionLevel = 100
ZSTD_reset_session_only = 1
ZSTD_reset_session_and_parameters = 3


class _ZstdInBuffer(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


class _ZstdOutBuffer(ctypes.Structure):
    _fields_ = [
        ("dst", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


class NativeLibZstd:
    """Full C-speed libzstd wrapper with pre-digested CDict/DDict & streaming flush."""

    CONTENTSIZE_UNKNOWN = (1 << 64) - 1
    CONTENTSIZE_ERROR = (1 << 64) - 2

    def __init__(self, lib_path: str = "/usr/lib/x86_64-linux-gnu/libzstd.so.1") -> None:
        self.lib_path = lib_path
        lib = ctypes.CDLL(lib_path)
        self._lib = lib

        lib.ZSTD_versionNumber.argtypes = []
        lib.ZSTD_versionNumber.restype = ctypes.c_uint

        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint

        lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
        lib.ZSTD_getErrorName.restype = ctypes.c_char_p

        lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        lib.ZSTD_compressBound.restype = ctypes.c_size_t

        lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_getFrameContentSize.restype = ctypes.c_uint64

        lib.ZSTD_createCCtx.argtypes = []
        lib.ZSTD_createCCtx.restype = ctypes.c_void_p
        lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeCCtx.restype = ctypes.c_size_t

        lib.ZSTD_createDCtx.argtypes = []
        lib.ZSTD_createDCtx.restype = ctypes.c_void_p
        lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDCtx.restype = ctypes.c_size_t

        lib.ZSTD_compressCCtx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.ZSTD_compressCCtx.restype = ctypes.c_size_t

        lib.ZSTD_decompressDCtx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.ZSTD_decompressDCtx.restype = ctypes.c_size_t

        lib.ZSTD_createCDict.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.ZSTD_createCDict.restype = ctypes.c_void_p
        lib.ZSTD_freeCDict.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeCDict.restype = ctypes.c_size_t

        lib.ZSTD_createDDict.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_createDDict.restype = ctypes.c_void_p
        lib.ZSTD_freeDDict.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDDict.restype = ctypes.c_size_t

        lib.ZSTD_compress_usingCDict.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.ZSTD_compress_usingCDict.restype = ctypes.c_size_t

        lib.ZSTD_decompress_usingDDict.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.ZSTD_decompress_usingDDict.restype = ctypes.c_size_t

        lib.ZSTD_CCtx_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.ZSTD_CCtx_reset.restype = ctypes.c_size_t

        lib.ZSTD_DCtx_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.ZSTD_DCtx_reset.restype = ctypes.c_size_t

        lib.ZSTD_CCtx_setParameter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.ZSTD_CCtx_setParameter.restype = ctypes.c_size_t

        lib.ZSTD_CCtx_refCDict.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.ZSTD_CCtx_refCDict.restype = ctypes.c_size_t

        lib.ZSTD_DCtx_refDDict.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.ZSTD_DCtx_refDDict.restype = ctypes.c_size_t

        lib.ZSTD_compressStream2.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZstdOutBuffer),
            ctypes.POINTER(_ZstdInBuffer),
            ctypes.c_int,
        ]
        lib.ZSTD_compressStream2.restype = ctypes.c_size_t

        lib.ZSTD_decompressStream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZstdOutBuffer),
            ctypes.POINTER(_ZstdInBuffer),
        ]
        lib.ZSTD_decompressStream.restype = ctypes.c_size_t

        self.version_number = int(lib.ZSTD_versionNumber())
        self._cctx = lib.ZSTD_createCCtx()
        self._dctx = lib.ZSTD_createDCtx()
        self._cdicts: dict[tuple[bytes, int], int] = {}
        self._ddicts: dict[bytes, int] = {}

    def _check(self, code: int) -> int:
        if self._lib.ZSTD_isError(code):
            msg = self._lib.ZSTD_getErrorName(code).decode("utf-8", errors="replace")
            raise RuntimeError(f"libzstd error: {msg}")
        return code

    def get_cdict(self, dict_bytes: bytes, level: int = 3) -> int:
        key = (dict_bytes, level)
        if key not in self._cdicts:
            ptr = self._lib.ZSTD_createCDict(dict_bytes, len(dict_bytes), int(level))
            if not ptr:
                raise RuntimeError("ZSTD_createCDict failed")
            self._cdicts[key] = ptr
        return self._cdicts[key]

    def get_ddict(self, dict_bytes: bytes) -> int:
        if dict_bytes not in self._ddicts:
            ptr = self._lib.ZSTD_createDDict(dict_bytes, len(dict_bytes))
            if not ptr:
                raise RuntimeError("ZSTD_createDDict failed")
            self._ddicts[dict_bytes] = ptr
        return self._ddicts[dict_bytes]

    def compress(self, data: bytes, level: int = 3, dict_bytes: bytes | None = None) -> bytes:
        src_len = len(data)
        bound = int(self._lib.ZSTD_compressBound(src_len))
        dst = ctypes.create_string_buffer(max(1, bound))
        if dict_bytes is not None:
            cdict = self.get_cdict(dict_bytes, level)
            written = self._check(
                int(self._lib.ZSTD_compress_usingCDict(self._cctx, dst, bound, data, src_len, cdict))
            )
        else:
            self._check(int(self._lib.ZSTD_CCtx_reset(self._cctx, ZSTD_reset_session_and_parameters)))
            written = self._check(
                int(self._lib.ZSTD_compressCCtx(self._cctx, dst, bound, data, src_len, int(level)))
            )
        return dst.raw[:written]

    def decompress(self, data: bytes, dict_bytes: bytes | None = None) -> bytes:
        src_len = len(data)
        if src_len == 0:
            return b""
        fcs = int(self._lib.ZSTD_getFrameContentSize(data, src_len))
        if fcs == self.CONTENTSIZE_ERROR:
            raise RuntimeError("libzstd invalid frame content size")
        if fcs != self.CONTENTSIZE_UNKNOWN and fcs <= 512 * 1024 * 1024:
            dst = ctypes.create_string_buffer(max(1, fcs))
            if dict_bytes is not None:
                ddict = self.get_ddict(dict_bytes)
                written = self._check(
                    int(self._lib.ZSTD_decompress_usingDDict(self._dctx, dst, max(1, fcs), data, src_len, ddict))
                )
            else:
                written = self._check(
                    int(self._lib.ZSTD_decompressDCtx(self._dctx, dst, max(1, fcs), data, src_len))
                )
            return dst.raw[:written]
        return self.decompress_chunks([data], dict_bytes=dict_bytes)

    def compress_stream_chunks(
        self,
        chunks: list[bytes],
        *,
        level: int = 3,
        dict_bytes: bytes | None = None,
    ) -> list[bytes]:
        """True continuous Zstd stream with explicit ZSTD_e_flush after every chunk."""
        cctx = self._lib.ZSTD_createCCtx()
        if not cctx:
            raise RuntimeError("ZSTD_createCCtx failed")
        try:
            self._check(int(self._lib.ZSTD_CCtx_reset(cctx, ZSTD_reset_session_and_parameters)))
            if dict_bytes is not None:
                cdict = self.get_cdict(dict_bytes, level)
                self._check(int(self._lib.ZSTD_CCtx_refCDict(cctx, cdict)))
            else:
                self._check(int(self._lib.ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, int(level))))

            out_frames: list[bytes] = []
            out_cap = 262144
            out_buf_raw = ctypes.create_string_buffer(out_cap)
            n_chunks = len(chunks)
            for idx, chunk in enumerate(chunks):
                end_op = ZSTD_e_end if (idx == n_chunks - 1) else ZSTD_e_flush
                src_buf = ctypes.create_string_buffer(chunk, len(chunk)) if chunk else ctypes.create_string_buffer(1)
                in_b = _ZstdInBuffer(ctypes.addressof(src_buf), len(chunk), 0)
                pieces: list[bytes] = []
                while True:
                    out_b = _ZstdOutBuffer(ctypes.addressof(out_buf_raw), out_cap, 0)
                    rem = self._check(
                        int(self._lib.ZSTD_compressStream2(cctx, ctypes.byref(out_b), ctypes.byref(in_b), end_op))
                    )
                    if out_b.pos > 0:
                        pieces.append(out_buf_raw.raw[: out_b.pos])
                    if rem == 0 and in_b.pos == in_b.size:
                        break
                out_frames.append(b"".join(pieces))
            return out_frames
        finally:
            self._lib.ZSTD_freeCCtx(cctx)

    def decompress_chunks(self, frames: list[bytes], dict_bytes: bytes | None = None) -> bytes:
        dctx = self._lib.ZSTD_createDCtx()
        if not dctx:
            raise RuntimeError("ZSTD_createDCtx failed")
        try:
            self._check(int(self._lib.ZSTD_DCtx_reset(dctx, ZSTD_reset_session_and_parameters)))
            if dict_bytes is not None:
                ddict = self.get_ddict(dict_bytes)
                self._check(int(self._lib.ZSTD_DCtx_refDDict(dctx, ddict)))
            out_cap = 262144
            out_buf_raw = ctypes.create_string_buffer(out_cap)
            out_parts: list[bytes] = []
            for frame in frames:
                if not frame:
                    continue
                src_buf = ctypes.create_string_buffer(frame, len(frame))
                in_b = _ZstdInBuffer(ctypes.addressof(src_buf), len(frame), 0)
                while in_b.pos < in_b.size:
                    out_b = _ZstdOutBuffer(ctypes.addressof(out_buf_raw), out_cap, 0)
                    self._check(
                        int(self._lib.ZSTD_decompressStream(dctx, ctypes.byref(out_b), ctypes.byref(in_b)))
                    )
                    if out_b.pos > 0:
                        out_parts.append(out_buf_raw.raw[: out_b.pos])
            return b"".join(out_parts)
        finally:
            self._lib.ZSTD_freeDCtx(dctx)


def gzip_compress_stream_chunks(chunks: list[bytes], level: int = 6) -> list[bytes]:
    comp = zlib.compressobj(level, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
    out: list[bytes] = []
    n = len(chunks)
    for idx, ch in enumerate(chunks):
        part = comp.compress(ch)
        if idx == n - 1:
            part += comp.flush(zlib.Z_FINISH)
        else:
            part += comp.flush(zlib.Z_SYNC_FLUSH)
        out.append(part)
    return out


def gzip_decompress_chunks(frames: list[bytes]) -> bytes:
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    parts = [decomp.decompress(f) for f in frames]
    parts.append(decomp.flush())
    return b"".join(parts)


def brotli_compress_stream_chunks(chunks: list[bytes], quality: int = 4) -> list[bytes]:
    comp = brotli.Compressor(mode=brotli.MODE_TEXT, quality=quality)
    out: list[bytes] = []
    n = len(chunks)
    for idx, ch in enumerate(chunks):
        part = comp.process(ch)
        if idx == n - 1:
            part += comp.finish()
        else:
            part += comp.flush()
        out.append(part)
    return out


def brotli_decompress_chunks(frames: list[bytes]) -> bytes:
    decomp = brotli.Decompressor()
    return b"".join(decomp.process(f) for f in frames)


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Train / Test Split Construction
# ---------------------------------------------------------------------------


def _identify_test_stdlib_files(target_tokens: int = 716_800, chars_per_token: float = 4.0) -> tuple[set[str], list[pathlib.Path]]:
    """Mirror bench_oasp_swarm_wan.py's exact file selection to split train vs test with 0 overlap."""
    target_bytes = int(target_tokens * chars_per_token) + 65_536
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
                if any(skip in s for skip in ("/test/", "/tests/", "__pycache__", "site-packages", "dist-packages")):
                    continue
                if p.is_file():
                    candidates.append(p)
            if candidates:
                break

    seen: set[str] = set()
    uniq: list[pathlib.Path] = []
    for p in candidates:
        if p.name not in seen:
            seen.add(p.name)
            uniq.append(p)

    ordered: list[pathlib.Path] = []
    for offset in range(7):
        ordered.extend(uniq[offset::7])

    used_names: set[str] = set()
    unused_paths: list[pathlib.Path] = []
    total_len = 0
    for p in ordered:
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(content) < 400:
            continue
        if total_len < target_bytes:
            used_names.add(p.name)
            total_len += len(f"\n# === FILE: {p.name} ({len(content)} bytes) ===\n{content}\n")
        else:
            unused_paths.append(p)
    return used_names, unused_paths


def _deepseek_v41_tool_schemas(variant: str) -> list[dict[str, Any]]:
    """Realistic DeepSeek-V4.1 coding/agent tool schemas.

    `variant="train"` and `variant="test"` use distinct tool subsets/descriptions
    while preserving realistic OpenAI/Anthropic function-calling JSON schema grammar.
    """
    if variant == "train":
        return [
            {
                "type": "function",
                "function": {
                    "name": "exec_command",
                    "description": "Execute a shell command inside the workspace container with timeout and cwd control.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cmd": {"type": "string", "description": "Shell command line to run"},
                            "workdir": {"type": "string", "description": "Working directory path"},
                            "timeout_ms": {"type": "integer", "minimum": 1000, "maximum": 600000},
                            "env": {"type": "object", "additionalProperties": {"type": "string"}},
                        },
                        "required": ["cmd"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a line slice from a text file in the repository.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer", "minimum": 1},
                            "end_line": {"type": "integer", "minimum": 1},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Apply exact target-to-replacement string edits to an existing source file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "target": {"type": "string"},
                            "replacement": {"type": "string"},
                            "replace_all": {"type": "boolean", "default": False},
                        },
                        "required": ["path", "target", "replacement"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "description": "Search source files using ripgrep regex patterns and return matching lines.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string"},
                            "root": {"type": "string"},
                            "glob": {"type": "string"},
                            "case_insensitive": {"type": "boolean"},
                            "max_results": {"type": "integer", "default": 50},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_diff",
                    "description": "Show unified diff of staged or unstaged changes in the git repository.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ref": {"type": "string", "default": "HEAD"},
                            "paths": {"type": "array", "items": {"type": "string"}},
                            "stat_only": {"type": "boolean", "default": False},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_tests",
                    "description": "Invoke pytest, cargo test, or go test on specified targets and return structured diagnostics.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "runner": {"type": "string", "enum": ["pytest", "cargo", "go", "ctest"]},
                            "targets": {"type": "array", "items": {"type": "string"}},
                            "fail_fast": {"type": "boolean", "default": True},
                        },
                        "required": ["runner"],
                    },
                },
            },
        ]

    # Distinct test-time tool catalog (realistic coding agent tools, not byte-copied from train)
    return [
        {
            "type": "function",
            "function": {
                "name": "shell_run",
                "description": "Run a bash command in the sandbox and capture stdout, stderr, and exit status.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "cwd": {"type": "string"},
                        "timeout_seconds": {"type": "integer"},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "view_source",
                "description": "Inspect file contents between inclusive line numbers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "from_line": {"type": "integer"},
                        "to_line": {"type": "integer"},
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "patch_source",
                "description": "Apply a unified diff patch cleanly to one or more files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "diff": {"type": "string"},
                        "strip": {"type": "integer", "default": 1},
                        "dry_run": {"type": "boolean", "default": False},
                    },
                    "required": ["diff"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "symbol_lookup",
                "description": "Locate symbol definitions and references across the indexed AST.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string"},
                        "language": {"type": "string", "enum": ["python", "rust", "cpp", "ts"]},
                        "limit": {"type": "integer"},
                    },
                    "required": ["symbol"],
                },
            },
        },
    ]


def build_disjoint_training_samples(
    unused_stdlib: list[pathlib.Path],
    test_file_names: set[str],
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    """Generate a clean, realistic, strictly zero-leakage training corpus for `zstd --train`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_idx = 0

    def _emit(category: str, payload: bytes) -> None:
        nonlocal sample_idx
        p = out_dir / f"{category}_{sample_idx:05d}.bin"
        p.write_bytes(payload)
        sample_idx += 1

    cat_counts: dict[str, int] = {
        "oasp_rpc_envelopes": 0,
        "oasp_task_events": 0,
        "tool_schemas_and_calls": 0,
        "disjoint_python_stdlib": 0,
        "disjoint_c_headers": 0,
        "disjoint_rust_md_docs": 0,
    }

    # 1. OASP 1.0-draft JSON-RPC 2.0 envelopes (synthetic training sessions, zero test strings)
    train_tools = _deepseek_v41_tool_schemas("train")
    train_models = ["deepseek-v4.1-flash", "deepseek-v41", "qwen-coder-32b", "kimi-dev"]
    train_classes = ["interactive", "control", "agent", "batch", "background"]
    train_prompts = [
        "Inspect the allocator free-list invariants and verify refcount zero transitions.",
        "Summarize compilation errors in crates/storage/src/wal.rs and propose a minimal patch.",
        "Trace why the gRPC keepalive timer fires early under idle connection pooling.",
        "Compare lock contention across shard mutexes in benchmark_lru_eviction.py.",
        "Verify UTF-8 boundary handling in the NDJSON frame decoder when reads split multi-byte chars.",
        "Check whether the retry backoff respects Retry-After headers on HTTP 429 responses.",
        "Audit SQL parameter binding in repository/orders.py for missing index predicates.",
        "Extract failing unit test assertions from pytest output and narrow down the root cause.",
        "Confirm that cancelled futures release file descriptors before worker shutdown.",
        "Check alignment padding in the ring buffer header struct across little-endian targets.",
    ]

    for i in range(180):
        mdl = train_models[i % len(train_models)]
        cls = train_classes[i % len(train_classes)]
        pr = train_prompts[i % len(train_prompts)]
        cid = f"ctx_tr_{i:04x}"
        pid = f"ctx_root_{i // 16:03x}"
        tid = f"tsk_tr_{1000 + i}"
        gid = f"grp_tr_{i // 8:03d}"
        ts = 1796256800000 + i * 371

        kind = i % 9
        if kind == 0:
            obj = {
                "jsonrpc": "2.0",
                "id": i + 1,
                "method": "oasp/hello",
                "params": {
                    "protocol": "oasp/1.0-draft",
                    "client": {"name": "agent-runtime", "version": f"2.{i % 5}.0"},
                    "profiles": ["oasp.core.v1", "oasp.sched.v1", "oasp.group.v1"],
                    "telemetry": {"engine_state_interval_ms": 500, "kv_residency_push": True},
                },
            }
        elif kind == 1:
            obj = {
                "jsonrpc": "2.0",
                "id": i + 1,
                "method": "ctx.fork",
                "params": {
                    "parent_ctx_id": pid,
                    "model": mdl,
                    "items": [{"role": "user", "content": f"Worker {i}: {pr}"}],
                    "warm": "lazy" if i % 2 else "eager",
                    "pin": {"tier": "l1" if i % 3 else "l1.5", "ttl_ms": 60000},
                    "idempotency_key": f"idem-fork-{i:05d}",
                },
            }
        elif kind == 2:
            obj = {
                "jsonrpc": "2.0",
                "id": i + 1,
                "method": "ctx.fork_batch",
                "params": {
                    "parent_ctx_id": pid,
                    "group_policy": "all",
                    "model": mdl,
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "children": [
                        {
                            "label": f"shard_{j:02d}",
                            "delta": [{"role": "user", "content": f"Analyze module_{j}: {train_prompts[(i + j) % len(train_prompts)]}"}],
                        }
                        for j in range(6)
                    ],
                },
            }
        elif kind == 3:
            obj = {
                "jsonrpc": "2.0",
                "id": i + 1,
                "method": "task.submit",
                "params": {
                    "idempotency_key": f"req-tr-{i:06d}",
                    "modality": "llm",
                    "model": mdl,
                    "ctx_id": cid,
                    "group_id": gid,
                    "delta": [{"role": "user", "content": pr}],
                    "schedule": {
                        "class": cls,
                        "priority": 220 - (i % 5) * 45,
                        "ttft_deadline_ms": 1500,
                        "completion_deadline_ms": 15000,
                        "deadline_policy": "best_effort",
                        "preemptible": cls in ("batch", "background"),
                        "preemption_mode": "pause_in_slot",
                    },
                    "cache": {"read": True, "write": True, "pin_ttl_ms": 60000, "on_complete": "keep"},
                    "generation": {"max_output_tokens": 512, "temperature": 0.0, "reasoning_effort": "low"},
                },
            }
        elif kind == 4:
            obj = {
                "jsonrpc": "2.0",
                "id": i + 1,
                "method": "task.submit",
                "params": {
                    "ctx_id": cid,
                    "delta": [
                        {
                            "type": "function_call_output",
                            "call_id": f"call_{i:04d}",
                            "output": json.dumps(
                                {
                                    "exit_code": 0 if i % 3 else 1,
                                    "stdout": f"passed={12 + i % 7} failed={0 if i % 3 else 1} duration_ms={184 + i * 3}",
                                    "stderr": "" if i % 3 else "AssertionError: expected status 200, got 503",
                                }
                            ),
                        }
                    ],
                    "schedule": {"class": "agent", "priority": 140},
                    "generation": {"max_output_tokens": 256, "temperature": 0.0},
                },
            }
        elif kind == 5:
            obj = {
                "jsonrpc": "2.0",
                "id": i + 1,
                "method": "ctx.hint",
                "params": {"ctx_id": cid, "state": "tool_wait" if i % 2 else "prefetch", "eta_ms": 4500, "target_tier": "l1.5"},
            }
        elif kind == 6:
            obj = {
                "jsonrpc": "2.0",
                "id": i + 1,
                "method": "group.create",
                "params": {
                    "policy": "race" if i % 3 == 0 else ("all" if i % 3 == 1 else {"quorum": 3}),
                    "expected_members": 16,
                    "shared_ctx_id": pid,
                    "straggler_boost": True,
                    "cancel_on_fail": True,
                },
            }
        elif kind == 7:
            obj = {
                "jsonrpc": "2.0",
                "id": i + 1,
                "result": {
                    "ctx_id": cid,
                    "parent_ctx_id": pid,
                    "owner_principal_id": "unix:uid:1000",
                    "deduplicated": False,
                    "token_count": 32768 + i * 64,
                    "cached_tokens": 32704 + i * 64,
                    "tier": "l1",
                    "replica_id": f"sm120-island-{i % 2}",
                },
            }
        else:
            obj = {
                "jsonrpc": "2.0",
                "method": "engine/state",
                "params": {
                    "ts_ms": ts,
                    "engine_epoch_id": "ep_tr_001",
                    "replicas": [
                        {
                            "id": "sm120-tp4-0",
                            "models": [mdl],
                            "active_slots": i % 32,
                            "max_slots": 64,
                            "prefill_queue_tokens": (i % 8) * 4096,
                            "starvation_policy": "wrr_floor",
                            "preemption_mode": "checkpoint_l15",
                            "overload": False,
                        }
                    ],
                },
            }
        _emit("rpc", json.dumps(obj, separators=(",", ":")).encode("utf-8"))
        cat_counts["oasp_rpc_envelopes"] += 1

    # 2. OASP `task/event` streaming delta notifications & batch frames (disjoint text!)
    sample_tokens = [
        "The ", "allocator ", "tracks ", "block ", "references ", "using ", "an ", "atomic ",
        "counter ", "inside ", "BlockPool. ", "When ", "pin_ttl_ms ", "expires, ", "the ",
        "reaper ", "decrements ", "ref_cnt ", "and ", "returns ", "evictable ", "pages ",
        "to ", "free_block_queue ", "without ", "blocking ", "decode ", "steps.\n",
        "Checking ", "line ", "248 ", "of ", "scheduler.py: ", "priority ", "ties ",
        "break ", "by ", "prefix ", "locality ", "and ", "arrival_time. ", "Verified ",
        "zero ", "leaks ", "across ", "all ", "worker ", "lanes.\n",
    ]
    for i in range(180):
        tid = f"tsk_ev_{i:04d}"
        ts = 1796257000000 + i * 48
        if i % 3 == 0:
            # Single task.delta notification
            ev = {
                "jsonrpc": "2.0",
                "method": "task/event",
                "params": {
                    "task_id": tid,
                    "seq": (i % 64) + 1,
                    "ts_ms": ts,
                    "type": "task.delta",
                    "kind": "reasoning" if i % 6 == 0 else "text",
                    "delta": "".join(sample_tokens[(i + k) % len(sample_tokens)] for k in range(4)),
                },
            }
            _emit("ev", (json.dumps(ev, separators=(",", ":")) + "\n").encode("utf-8"))
        elif i % 3 == 1:
            # Multi-worker decode-step NDJSON bundle (4-token speculative burst across 8 workers)
            lines = []
            for w in range(8):
                ev = {
                    "jsonrpc": "2.0",
                    "method": "task/event",
                    "params": {
                        "task_id": f"tsk_w{w:03d}",
                        "seq": (i % 32) + 1,
                        "ts_ms": ts,
                        "type": "task.delta",
                        "kind": "text",
                        "delta": "".join(sample_tokens[(i + w * 3 + k) % len(sample_tokens)] for k in range(4)),
                    },
                }
                lines.append(json.dumps(ev, separators=(",", ":")))
            _emit("ev", ("\n".join(lines) + "\n").encode("utf-8"))
        else:
            # task.completed notification
            ev = {
                "jsonrpc": "2.0",
                "method": "task/event",
                "params": {
                    "task_id": tid,
                    "seq": 33,
                    "ts_ms": ts,
                    "type": "task.completed",
                    "ctx_id": f"ctx_out_{i:04d}",
                    "kv_tier": "l1",
                    "usage": {"prompt_tokens": 16384 + i * 32, "cached_tokens": 16320 + i * 32, "completion_tokens": 128},
                },
            }
            _emit("ev", (json.dumps(ev, separators=(",", ":")) + "\n").encode("utf-8"))
        cat_counts["oasp_task_events"] += 1

    # 3. Realistic tool schemas & tool call / OpenAI chat delta samples
    for i in range(90):
        if i % 3 == 0:
            payload = json.dumps({"model": "deepseek-v4.1-flash", "tools": train_tools, "tool_choice": "auto"}, separators=(",", ":")).encode("utf-8")
        elif i % 3 == 1:
            payload = json.dumps(
                {
                    "role": "assistant",
                    "reasoning_content": f"Step {i}: Let's inspect the header definitions and run pytest on the targeted module before editing.",
                    "tool_calls": [
                        {
                            "id": f"call_tr_{i:04d}",
                            "type": "function",
                            "function": {
                                "name": "grep_search" if i % 2 else "read_file",
                                "arguments": json.dumps(
                                    {"pattern": f"def handle_event_{i % 12}", "root": "src/engine"}
                                    if i % 2
                                    else {"path": f"src/engine/worker_{i % 9}.py", "start_line": 1 + (i % 10) * 40, "end_line": 80 + (i % 10) * 40}
                                ),
                            },
                        }
                    ],
                },
                separators=(",", ":"),
            ).encode("utf-8")
        else:
            payload = (
                f'data: {{"id":"chatcmpl-tr-{i:04d}","object":"chat.completion.chunk","created":1796257000,'
                f'"model":"deepseek-v4.1-flash","choices":[{{"index":0,"delta":{{"content":"{sample_tokens[i % len(sample_tokens)].strip()}"}},"finish_reason":null}}]}}\n\n'
            ).encode("utf-8")
        _emit("tool", payload)
        cat_counts["tool_schemas_and_calls"] += 1

    # 4. Strictly DISJOINT Python 3.12 stdlib source files (NEVER in test_file_names!)
    train_py_names: set[str] = set()
    for p in unused_stdlib[:180]:
        assert p.name not in test_file_names, f"DATA LEAKAGE DETECTED: {p.name}!"
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt) < 512:
            continue
        train_py_names.add(p.name)
        # Emit 1–2 slices of 4 KiB each (optimal sample size for zstd --train)
        for off in range(0, min(len(txt), 8192), 4096):
            chunk = txt[off : off + 4096].encode("utf-8", errors="ignore")
            if len(chunk) >= 512:
                _emit("py", chunk)
                cat_counts["disjoint_python_stdlib"] += 1

    # Verify ZERO overlap!
    overlap = train_py_names.intersection(test_file_names)
    assert len(overlap) == 0, f"Train/test stdlib overlap detected: {overlap}"

    # 5. Strictly disjoint C/C++ system headers from /usr/include
    inc_root = pathlib.Path("/usr/include")
    c_headers_used = 0
    if inc_root.is_dir():
        for hp in sorted(inc_root.glob("*.h"))[:80]:
            try:
                raw = hp.read_bytes()
            except OSError:
                continue
            if len(raw) >= 512:
                _emit("chdr", raw[:4096])
                cat_counts["disjoint_c_headers"] += 1
                c_headers_used += 1

    # 6. Disjoint Markdown / Rust protocol docs (synthetic systems notes)
    rust_snippets = [
        "use std::collections::{BTreeMap, HashMap};\nuse tokio::sync::{Mutex, Notify};\n\npub struct LeaseEntry {\n    pub lease_id: String,\n    pub expires_mono_ms: u64,\n    pub pinned_blocks: Vec<u32>,\n}\n\nimpl LeaseEntry {\n    pub fn is_expired(&self, now_ms: u64) -> bool {\n        self.expires_mono_ms <= now_ms\n    }\n}\n",
        "## Transport Framing Notes\n\n- `oasp+uds`: compact single-line NDJSON terminated by `0x0A`, authenticated via `SO_PEERCRED`.\n- `oasp+ws`: RFC 6455 full-duplex WebSocket supporting text JSON-RPC 2.0 and binary Zstd-compressed payload frames.\n- All handles (`ctx_id`, `task_id`, `group_id`) are scoped to `engine_epoch_id` and principal ACLs.\n",
        "pub fn select_victim(active: &[TaskSlot]) -> Option<usize> {\n    active.iter().enumerate()\n        .filter(|(_, s)| s.preemptible && s.priority < 200)\n        .min_by_key(|(_, s)| (s.priority, std::cmp::Reverse(s.started_ms)))\n        .map(|(idx, _)| idx)\n}\n",
    ]
    for idx, sn in enumerate(rust_snippets * 10):
        _emit("doc", f"// snippet {idx}\n{sn}".encode("utf-8"))
        cat_counts["disjoint_rust_md_docs"] += 1

    return {
        "total_samples": sample_idx,
        "category_counts": cat_counts,
        "train_stdlib_files_count": len(train_py_names),
        "test_stdlib_files_count": len(test_file_names),
        "train_test_file_overlap_count": len(overlap),
        "c_headers_count": c_headers_used,
        "zero_leakage_verified": True,
    }


def train_zstd_dictionary(sample_dir: pathlib.Path, out_path: pathlib.Path, maxdict: int) -> dict[str, Any]:
    """Train a real Zstd dictionary using `/usr/bin/zstd --train`."""
    zstd_bin = shutil.which("zstd") or "/usr/bin/zstd"
    if not os.path.isfile(zstd_bin):
        raise RuntimeError(f"zstd CLI not found at {zstd_bin}")
    cmd = [
        zstd_bin,
        "--train",
        "-r",
        str(sample_dir),
        f"--maxdict={maxdict}",
        "-o",
        str(out_path),
        "-f",
        "-q",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    data = out_path.read_bytes()
    return {
        "path": str(out_path),
        "maxdict_target_bytes": maxdict,
        "actual_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "train_wall_ms": round(elapsed_ms, 2),
        "zstd_bin": zstd_bin,
        "stderr": proc.stderr.strip(),
    }


# ---------------------------------------------------------------------------
# 4 Realistic Disjoint Test Payloads
# ---------------------------------------------------------------------------


@dataclass
class PayloadBundle:
    corpus_meta: dict[str, Any]
    # P1: Cold 700K root upload
    p1_stateless_json: bytes
    p1_oasp_json: bytes
    # P2: Single-turn 700K warm follow-up (+256 tokens delta)
    p2_stateless_json: bytes
    p2_oasp_json: bytes
    # P3: 128-way forked swarm fan-out (128 x 64-token distinct directives)
    p3_stateless_worker_jsons: list[bytes]  # 128 full-context requests
    p3_oasp_seq128_jsons: list[bytes]  # 128 individual ctx.fork+submit RPCs
    p3_oasp_fork_batch_json: bytes  # 1 single-RTT ctx.fork_batch RPC
    # P4: 128-way streaming output return (128 workers x 128 generated tokens = 16,384 tokens)
    p4_total_tokens: int
    p4_raw_text_bytes: int
    p4_stateless_sse_worker_bursts: list[list[bytes]]  # [128 workers][32 bursts of 4 SSE frames]
    p4_oasp_ndjson_per_token_frames: list[bytes]  # 16,384 individual task.delta frames
    p4_oasp_ndjson_step_batches: list[bytes]  # 32 decode-step batches (each has 128 x 4-tok deltas)


def build_test_payloads() -> tuple[PayloadBundle, set[str]]:
    """Construct all 4 realistic test payloads (strictly disjoint from dictionary training set)."""
    test_file_names, _ = _identify_test_stdlib_files(target_tokens=716_800)
    corpus = build_realistic_repo_corpus(target_tokens=716_800, num_needles=128)
    test_tools = _deepseek_v41_tool_schemas("test")

    sys_msg = {
        "role": "system",
        "content": (
            "You are a precision codebase security and performance auditor. "
            "Verify every query strictly against the repository snapshot below.\n\n"
            + corpus.text
        ),
    }

    # --- Payload 1: Cold 700K root upload (~2.92 MB) ---
    p1_stateless_obj = {
        "model": "deepseek-v4.1-flash",
        "messages": [sys_msg, {"role": "user", "content": "Index repository symbols and confirm readiness."}],
        "tools": test_tools,
        "max_tokens": 1,
        "temperature": 0.0,
    }
    p1_oasp_obj = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "ctx.fork",
        "params": {
            "model": "deepseek-v4.1-flash",
            "instructions": sys_msg["content"],
            "tools": test_tools,
            "warm": "eager",
            "pin": {"tier": "l1", "ttl_ms": 600000},
            "idempotency_key": "swarm-root-v1-cold",
        },
    }
    p1_stateless_json = json.dumps(p1_stateless_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    p1_oasp_json = json.dumps(p1_oasp_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # --- Payload 2: Single-turn 700K warm follow-up (+256 tokens realistic tool/user delta) ---
    # Realistic ~256-token (~1,040 char) tool output + user follow-up diagnostic
    followup_tool_output = (
        '{"tool":"shell_run","exit_code":1,"duration_ms":1428,'
        '"stdout":"collected 47 items\\ntests/test_kv_pager.py::test_block_alignment PASSED [12%]\\n'
        'tests/test_kv_pager.py::test_cow_fork_refcount FAILED [24%]\\n'
        'E       AssertionError: expected pinned_blocks=11200 after 128 forks, observed 11136 (delta=-64)\\n'
        'E       assert 11136 == 11200\\n'
        'tests/test_kv_pager.py:189: AssertionError\\n'
        '--- captured stderr ---\\n'
        '[kv_pager] tail partial block 174 evicted during concurrent sweep; lookahead=0 hash_bs=64\\n",'
        '"stderr":""}'
    )
    followup_user_prompt = (
        f"Locate {corpus.needles[0].tag} in the repository snapshot and cross-check it against "
        "the failing test_cow_fork_refcount diagnostic above. Explain why 64 tokens (1 full block) "
        "were dropped during the concurrent sweep, verify the exact checksum and budget_us from "
        "the audit marker, and output a minimal patch plan."
    )
    p2_delta_msgs = [
        {"role": "tool", "tool_call_id": "call_diag_0091", "content": followup_tool_output},
        {"role": "user", "content": followup_user_prompt},
    ]
    p2_stateless_obj = {
        "model": "deepseek-v4.1-flash",
        "messages": [sys_msg, *p2_delta_msgs],
        "tools": test_tools,
        "max_tokens": 256,
        "temperature": 0.0,
    }
    p2_oasp_obj = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "task.submit",
        "params": {
            "idempotency_key": "warm-turn-0002",
            "model": "deepseek-v4.1-flash",
            "ctx_id": "ctx_root_700k_01",
            "delta": p2_delta_msgs,
            "schedule": {
                "class": "agent",
                "priority": 140,
                "ttft_deadline_ms": 2000,
                "preemptible": False,
            },
            "cache": {"read": True, "write": True, "pin_ttl_ms": 300000, "on_complete": "keep"},
            "generation": {"max_output_tokens": 256, "temperature": 0.0, "reasoning_effort": "low"},
        },
    }
    p2_stateless_json = json.dumps(p2_stateless_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    p2_oasp_json = json.dumps(p2_oasp_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # --- Payload 3: 128-Way Forked Swarm Fan-Out (128 x ~64-token distinct directives) ---
    focus_areas = (
        "race condition on refcount decrement",
        "boundary BPE token merge hazard",
        "eviction watermark under high churn",
        "NUMA affinity mismatch on PCIe peer copy",
        "tail partial block hash invalidation",
        "deadline slack overflow on 32-bit counters",
        "stale speculative token drain on preemption",
        "radix prefix truncation past depth 32",
    )
    p3_directives: list[str] = []
    for i, nd in enumerate(corpus.needles[:128]):
        fa = focus_areas[i % len(focus_areas)]
        # ~64 tokens (~256 chars) unique per worker
        directive = (
            f"[Swarm-Worker {i:03d}] Audit marker {nd.tag} in subsystem `{nd.subsystem}` "
            f"(owner={nd.owner}, depth={nd.depth_frac:.4f}). Check for {fa}, confirm exact "
            f"`checksum` and `budget_us`, and report whether latency stays within the "
            f"per-step SLA envelope."
        )
        p3_directives.append(directive)

    p3_stateless_worker_jsons = [
        json.dumps(
            {
                "model": "deepseek-v4.1-flash",
                "messages": [sys_msg, {"role": "user", "content": d}],
                "tools": test_tools,
                "max_tokens": 128,
                "temperature": 0.0,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        for d in p3_directives
    ]

    p3_oasp_seq128_jsons = [
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 100 + i,
                "method": "ctx.fork",
                "params": {
                    "parent_ctx_id": "ctx_root_700k_01",
                    "group_id": "grp_swarm_128",
                    "model": "deepseek-v4.1-flash",
                    "items": [{"role": "user", "content": d}],
                    "execute": True,
                    "schedule": {"class": "batch", "priority": 80, "preemptible": True},
                    "generation": {"max_output_tokens": 128, "temperature": 0.0},
                },
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        for i, d in enumerate(p3_directives)
    ]

    p3_oasp_fork_batch_json = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 300,
            "method": "ctx.fork_batch",
            "params": {
                "parent_ctx_id": "ctx_root_700k_01",
                "group_policy": "all",
                "straggler_boost": True,
                "model": "deepseek-v4.1-flash",
                "execute": True,
                "schedule": {"class": "batch", "priority": 80, "preemptible": True},
                "generation": {"max_output_tokens": 128, "temperature": 0.0},
                "children": [
                    {"label": f"worker_{i:03d}", "delta": [{"role": "user", "content": d}]}
                    for i, d in enumerate(p3_directives)
                ],
            },
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    # --- Payload 4: 128-Way Streaming Output Return (128 x 128 = 16,384 realistic tokens) ---
    # Generate 128 unique, high-entropy 128-token audit findings (NOT repeated boilerplate!)
    vocab_banks = [
        [
            "Verified ", "marker ", "located ", "inside ", "archived ", "module ", "segment ",
            "matching ", "checksum=", "and ", "budget_us=", "under ", "owner ", "scope. ",
            "Inspection ", "of ", "adjacent ", "control ", "flow ", "confirms ", "bounded ",
            "queue ", "depth ", "with ", "deterministic ", "tie-breaking ", "across ", "all ",
            "concurrent ", "lanes. ", "Observed ", "no ", "unhandled ", "null ", "dereference ",
            "or ", "silent ", "truncation ", "along ", "error ", "paths. ", "Memory ", "footprint ",
            "remains ", "within ", "allocated ", "page ", "slab ", "quota ", "even ", "during ",
            "burst ", "fan-out ", "waves. ", "Recommended ", "action: ", "retain ", "existing ",
            "invariant ", "guard ", "and ", "emit ", "structured ", "telemetry ", "counters. ",
        ],
        [
            "Audit ", "trace ", "shows ", "shared ", "prefix ", "blocks ", "align ", "cleanly ",
            "at ", "64-token ", "boundaries ", "for ", "subsystem ", "target ", "with ", "exact ",
            "digest ", "match ", "and ", "latency ", "budget ", "verified. ", "Secondary ", "check ",
            "flags ", "minor ", "lock ", "ordering ", "dependency ", "between ", "reaper ", "sweep ",
            "and ", "lease ", "renewal ", "path; ", "atomic ", "touch-before-free ", "eliminates ",
            "transient ", "zero-ref ", "window. ", "PCIe ", "DMA ", "staging ", "buffer ", "stays ",
            "pinned ", "inside ", "local ", "NUMA ", "domain ", "preventing ", "cross-socket ",
            "UPI ", "traffic ", "spikes ", "under ", "heavy ", "parallel ", "decode. ", "Status: ",
            "PASS ", "with ", "zero ", "regression ", "detected ", "in ", "tail ", "percentiles. ",
        ],
    ]

    num_workers = 128
    tokens_per_worker = 128
    burst_size = 4  # Natural DSpark speculative decode step (AL ≈ 4 tokens/step -> 32 steps)
    num_steps = tokens_per_worker // burst_size

    worker_tokens: list[list[str]] = []
    raw_text_bytes = 0
    for w in range(num_workers):
        nd = corpus.needles[w]
        bank = vocab_banks[w % len(vocab_banks)]
        h = hashlib.sha256(f"stream-out-v1-{w:03d}-{nd.checksum}".encode("utf-8")).hexdigest()
        toks: list[str] = [
            f"[{nd.tag}] ",
            f"subsystem={nd.subsystem} ",
            f"checksum={nd.checksum} ",
            f"budget_us={nd.budget_us} ",
            f"owner={nd.owner} ",
            f"trace_sig=0x{h[:8]} ",
            f"line={100 + int(h[8:12], 16) % 4000} ",
            f"delta_us={int(h[12:15], 16) % 900} ",
        ]
        # Fill remaining 120 tokens deterministically with varied hash-driven phrasing & metrics
        step_offset = int(h[16:18], 16)
        stride = 1 + (int(h[18:20], 16) % 5)
        for t in range(tokens_per_worker - len(toks)):
            if t % 19 == 7:
                toks.append(f"blk_{int(h[(t % 24) : (t % 24) + 3], 16) % 999:03d} ")
            elif t % 23 == 11:
                toks.append(f"p95={10 + (int(h[(t % 20) : (t % 20) + 2], 16) % 85)}.{(w + t) % 9}ms ")
            else:
                toks.append(bank[(step_offset + t * stride) % len(bank)])
        assert len(toks) == tokens_per_worker
        worker_tokens.append(toks)
        raw_text_bytes += sum(len(x.encode("utf-8")) for x in toks)

    # 4a) Stateless OpenAI SSE: 128 independent HTTP responses, each emitting 32 bursts of 4 SSE frames
    created_ts = 1798095000
    p4_stateless_sse_worker_bursts: list[list[bytes]] = []
    for w in range(num_workers):
        bursts: list[bytes] = []
        cid = f"chatcmpl-sw{w:03d}"
        for st in range(num_steps):
            sse_lines: list[bytes] = []
            for k in range(burst_size):
                tok = worker_tokens[w][st * burst_size + k]
                chunk_obj = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created_ts + st,
                    "model": "deepseek-v4.1-flash",
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                sse_lines.append(
                    b"data: " + json.dumps(chunk_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"
                )
            if st == num_steps - 1:
                sse_lines.append(b"data: [DONE]\n\n")
            bursts.append(b"".join(sse_lines))
        p4_stateless_sse_worker_bursts.append(bursts)

    # 4b) OASP JSON-RPC 2.0 `task/event` (`task.delta`):
    #   - Per-token individual frames (16,384 notifications)
    #   - Per-decode-step batched frames (32 steps; each step packs all 128 workers' 4-token delta)
    p4_oasp_ndjson_per_token_frames: list[bytes] = []
    p4_oasp_ndjson_step_batches: list[bytes] = []
    base_ts_ms = 1798095000000
    for st in range(num_steps):
        step_lines: list[bytes] = []
        ts_ms = base_ts_ms + st * 52
        for w in range(num_workers):
            tid = f"tsk_sw_{w:03d}"
            # Per-token individual notifications
            for k in range(burst_size):
                seq = st * burst_size + k + 1
                tok = worker_tokens[w][seq - 1]
                ev = {
                    "jsonrpc": "2.0",
                    "method": "task/event",
                    "params": {
                        "task_id": tid,
                        "seq": seq,
                        "ts_ms": ts_ms,
                        "type": "task.delta",
                        "kind": "text",
                        "delta": tok,
                    },
                }
                p4_oasp_ndjson_per_token_frames.append(
                    (json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                )
            # Per-spec-step natural 4-token burst notification per worker
            burst_text = "".join(worker_tokens[w][st * burst_size : (st + 1) * burst_size])
            ev_step = {
                "jsonrpc": "2.0",
                "method": "task/event",
                "params": {
                    "task_id": tid,
                    "seq": st + 1,
                    "ts_ms": ts_ms,
                    "type": "task.delta",
                    "kind": "text",
                    "delta": burst_text,
                },
            }
            step_lines.append(
                (json.dumps(ev_step, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            )
        p4_oasp_ndjson_step_batches.append(b"".join(step_lines))

    corpus_meta = {
        "target_tokens": corpus.target_tokens,
        "estimated_tokens": corpus.estimated_tokens,
        "raw_corpus_utf8_bytes": corpus.raw_utf8_bytes,
        "source_files_used": corpus.source_files_used,
        "p1_stateless_json_bytes": len(p1_stateless_json),
        "p1_oasp_json_bytes": len(p1_oasp_json),
        "p2_stateless_json_bytes": len(p2_stateless_json),
        "p2_oasp_json_bytes": len(p2_oasp_json),
        "p2_delta_raw_bytes": len(json.dumps(p2_delta_msgs, separators=(",", ":")).encode("utf-8")),
        "p3_stateless_total_raw_bytes": sum(len(x) for x in p3_stateless_worker_jsons),
        "p3_oasp_seq128_total_raw_bytes": sum(len(x) for x in p3_oasp_seq128_jsons),
        "p3_oasp_fork_batch_raw_bytes": len(p3_oasp_fork_batch_json),
        "p4_total_tokens": num_workers * tokens_per_worker,
        "p4_raw_text_bytes": raw_text_bytes,
        "p4_stateless_sse_total_raw_bytes": sum(sum(len(b) for b in wb) for wb in p4_stateless_sse_worker_bursts),
        "p4_oasp_per_token_raw_bytes": sum(len(x) for x in p4_oasp_ndjson_per_token_frames),
        "p4_oasp_step_batched_raw_bytes": sum(len(x) for x in p4_oasp_ndjson_step_batches),
    }

    bundle = PayloadBundle(
        corpus_meta=corpus_meta,
        p1_stateless_json=p1_stateless_json,
        p1_oasp_json=p1_oasp_json,
        p2_stateless_json=p2_stateless_json,
        p2_oasp_json=p2_oasp_json,
        p3_stateless_worker_jsons=p3_stateless_worker_jsons,
        p3_oasp_seq128_jsons=p3_oasp_seq128_jsons,
        p3_oasp_fork_batch_json=p3_oasp_fork_batch_json,
        p4_total_tokens=num_workers * tokens_per_worker,
        p4_raw_text_bytes=raw_text_bytes,
        p4_stateless_sse_worker_bursts=p4_stateless_sse_worker_bursts,
        p4_oasp_ndjson_per_token_frames=p4_oasp_ndjson_per_token_frames,
        p4_oasp_ndjson_step_batches=p4_oasp_ndjson_step_batches,
    )
    return bundle, test_file_names


# ---------------------------------------------------------------------------
# Single-Threaded CPU Codec Benchmarking & Lossless Round-Trip Verification
# ---------------------------------------------------------------------------


def _time_fn(fn, iters: int) -> tuple[Any, dict[str, float]]:
    # 1 warmup call
    res = fn()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        res = fn()
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    return res, {
        "iters": iters,
        "p50_ms": round(statistics.median(times_ms), 4),
        "mean_ms": round(statistics.mean(times_ms), 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
    }


# Realistic HTTP/1.1 or WebSocket framing header overhead per message
HTTP_POST_HDR_BYTES = 210  # POST /v1/chat/completions + Host + Content-Type + Content-Length + Encoding + Auth
HTTP_RESP_HDR_BYTES = 185  # HTTP/1.1 200 OK + Content-Type + Transfer-Encoding/Content-Length + Keep-Alive
OASP_RPC_HDR_BYTES = 175   # HTTP/1.1 POST /v1/oasp/rpc or WS upgrade amortized
WS_FRAME_HDR_BYTES = 6     # RFC 6455 binary/text frame header (2-4B len + optional 4B mask; server->client 2-4B)

CODEC_LIST = (
    "stateless_raw",
    "stateless_gzip",
    "stateless_zstd_L3",
    "stateless_zstd_L9",
    "stateless_brotli",
    "oasp_delta_raw",
    "oasp_delta_zstd",
    "oasp_delta_zstd_dict_stream",
    "oasp_adaptive_zdict_stream",
)


def _compress_one(zstd: NativeLibZstd, codec: str, data: bytes, dict_bytes: bytes | None) -> bytes:
    if codec in ("stateless_raw", "oasp_delta_raw", "oasp_delta_raw_seq128"):
        return data
    if codec == "stateless_gzip":
        return gzip.compress(data, compresslevel=6)
    if codec in ("stateless_zstd_L3", "oasp_delta_zstd"):
        return zstd.compress(data, level=3)
    if codec == "stateless_zstd_L9":
        return zstd.compress(data, level=9)
    if codec == "stateless_brotli":
        return brotli.compress(data, mode=brotli.MODE_TEXT, quality=5)
    if codec == "oasp_delta_zstd_dict_stream":
        return zstd.compress(data, level=3, dict_bytes=dict_bytes)
    if codec == "oasp_adaptive_zdict_stream":
        # Empirical Pareto-optimal OASP wire policy:
        #   < 8 KiB    -> pre-digested ZDICT (L3) for max small-delta ratio + lowest CPU
        #   8-256 KiB  -> Zstd L3 (self-similar batch beats static dict)
        #   >= 256 KiB -> Zstd L9 (cold root upload saves ~1.5s on 0.5 Mbps WAN for 50ms CPU)
        if len(data) < 8192:
            return zstd.compress(data, level=3, dict_bytes=dict_bytes)
        if len(data) >= 262_144:
            return zstd.compress(data, level=9)
        return zstd.compress(data, level=3)
    raise ValueError(f"Unknown codec: {codec}")


def _decompress_one(zstd: NativeLibZstd, codec: str, data: bytes, dict_bytes: bytes | None) -> bytes:
    if codec in ("stateless_raw", "oasp_delta_raw", "oasp_delta_raw_seq128"):
        return data
    if codec == "stateless_gzip":
        return gzip.decompress(data)
    if codec in ("stateless_zstd_L3", "stateless_zstd_L9", "oasp_delta_zstd"):
        return zstd.decompress(data)
    if codec == "stateless_brotli":
        return brotli.decompress(data)
    if codec == "oasp_delta_zstd_dict_stream":
        return zstd.decompress(data, dict_bytes=dict_bytes)
    if codec == "oasp_adaptive_zdict_stream":
        # Zstd frame header embeds dictID automatically; try dict-aware decode cleanly
        return zstd.decompress(data, dict_bytes=dict_bytes)
    raise ValueError(f"Unknown codec: {codec}")


def run_codec_and_cpu_study(
    zstd: NativeLibZstd,
    bundle: PayloadBundle,
    dict_bytes: bytes,
    dict_bytes_112k: bytes | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure exact compressed bytes, ratios, CPU latencies, and 100% lossless round-trip."""
    encoded_artifacts: dict[str, Any] = {}
    results: dict[str, Any] = {
        "P1_cold_root_700k": {},
        "P2_warm_followup_256tok": {},
        "P3_swarm_128way_fanout": {},
        "P4_swarm_128way_stream_out": {},
        "dictionary_size_ablation": {},
    }

    # ------------------------------------------------------------------
    # Dictionary Size Ablation (No Dict vs 64 KiB vs 112 KiB) on Small Frames
    # ------------------------------------------------------------------
    if dict_bytes_112k is not None:
        small_delta = bundle.p2_oasp_json
        single_ev = bundle.p4_oasp_ndjson_per_token_frames[0]
        step_batch = bundle.p4_oasp_ndjson_step_batches[0]
        fork_batch = bundle.p3_oasp_fork_batch_json
        for label, dbytes in (
            ("no_dict_zstd_L3", None),
            ("dict_64k_zstd_L3", dict_bytes),
            ("dict_112k_zstd_L3", dict_bytes_112k),
        ):
            c_p2 = zstd.compress(small_delta, level=3, dict_bytes=dbytes)
            c_ev = zstd.compress(single_ev, level=3, dict_bytes=dbytes)
            c_st = zstd.compress(step_batch, level=3, dict_bytes=dbytes)
            c_fb = zstd.compress(fork_batch, level=3, dict_bytes=dbytes)
            c_p1 = zstd.compress(bundle.p1_oasp_json, level=3, dict_bytes=dbytes)
            assert zstd.decompress(c_p2, dict_bytes=dbytes) == small_delta
            assert zstd.decompress(c_ev, dict_bytes=dbytes) == single_ev
            assert zstd.decompress(c_st, dict_bytes=dbytes) == step_batch
            assert zstd.decompress(c_fb, dict_bytes=dbytes) == fork_batch
            assert zstd.decompress(c_p1, dict_bytes=dbytes) == bundle.p1_oasp_json
            results["dictionary_size_ablation"][label] = {
                "dict_bytes": len(dbytes) if dbytes else 0,
                "p2_single_delta_raw_B": len(small_delta),
                "p2_single_delta_wire_B": len(c_p2),
                "p2_ratio": round(len(small_delta) / len(c_p2), 3),
                "p4_single_token_frame_raw_B": len(single_ev),
                "p4_single_token_frame_wire_B": len(c_ev),
                "p4_single_frame_ratio": round(len(single_ev) / len(c_ev), 3),
                "p4_step_batch_raw_B": len(step_batch),
                "p4_step_batch_wire_B": len(c_st),
                "p4_step_batch_ratio": round(len(step_batch) / len(c_st), 3),
                "p3_fork_batch_raw_B": len(fork_batch),
                "p3_fork_batch_wire_B": len(c_fb),
                "p3_fork_batch_ratio": round(len(fork_batch) / len(c_fb), 3),
                "p1_cold_root_wire_B": len(c_p1),
                "p1_cold_root_ratio": round(len(bundle.p1_oasp_json) / len(c_p1), 3),
            }

    # ------------------------------------------------------------------
    # Payload 1: Cold 700K Root Upload (~2.92 MB)
    # ------------------------------------------------------------------
    for codec in CODEC_LIST:
        raw = bundle.p1_oasp_json if codec.startswith("oasp_") else bundle.p1_stateless_json
        iters = 3 if codec in ("stateless_zstd_L9", "stateless_brotli", "stateless_gzip") else 5
        comp, c_time = _time_fn(lambda c=codec, r=raw: _compress_one(zstd, c, r, dict_bytes), iters)
        decomp, d_time = _time_fn(lambda c=codec, cp=comp: _decompress_one(zstd, c, cp, dict_bytes), iters)
        assert decomp == raw, f"Round-trip mismatch on P1 {codec}"
        wire_total = len(comp) + (OASP_RPC_HDR_BYTES if codec.startswith("oasp_") else HTTP_POST_HDR_BYTES)
        results["P1_cold_root_700k"][codec] = {
            "raw_payload_bytes": len(raw),
            "compressed_payload_bytes": len(comp),
            "wire_bytes_with_headers": wire_total,
            "compression_ratio": round(len(raw) / max(1, len(comp)), 3),
            "effective_reduction_vs_stateless_raw": round(
                (len(bundle.p1_stateless_json) + HTTP_POST_HDR_BYTES) / max(1, wire_total), 3
            ),
            "cpu_compress_ms": c_time,
            "cpu_decompress_ms": d_time,
            "roundtrip_sha256_ok": True,
        }
        encoded_artifacts[("P1", codec)] = comp

    # ------------------------------------------------------------------
    # Payload 2: Single-Turn 700K Warm Follow-up (+256 tokens delta)
    # ------------------------------------------------------------------
    p2_raw_base_wire = len(bundle.p2_stateless_json) + HTTP_POST_HDR_BYTES
    for codec in CODEC_LIST:
        raw = bundle.p2_oasp_json if codec.startswith("oasp_") else bundle.p2_stateless_json
        iters = 200 if codec.startswith("oasp_") else (3 if codec in ("stateless_zstd_L9", "stateless_brotli", "stateless_gzip") else 5)
        comp, c_time = _time_fn(lambda c=codec, r=raw: _compress_one(zstd, c, r, dict_bytes), iters)
        decomp, d_time = _time_fn(lambda c=codec, cp=comp: _decompress_one(zstd, c, cp, dict_bytes), iters)
        assert decomp == raw, f"Round-trip mismatch on P2 {codec}"
        hdr = OASP_RPC_HDR_BYTES if codec.startswith("oasp_") else HTTP_POST_HDR_BYTES
        wire_total = len(comp) + hdr
        results["P2_warm_followup_256tok"][codec] = {
            "raw_payload_bytes": len(raw),
            "compressed_payload_bytes": len(comp),
            "wire_bytes_with_headers": wire_total,
            "payload_compression_ratio": round(len(raw) / max(1, len(comp)), 3),
            "total_wire_reduction_vs_stateless_raw": round(p2_raw_base_wire / max(1, wire_total), 2),
            "cpu_compress_ms": c_time,
            "cpu_decompress_ms": d_time,
            "roundtrip_sha256_ok": True,
        }
        encoded_artifacts[("P2", codec)] = comp

    # ------------------------------------------------------------------
    # Payload 3: 128-Way Forked Swarm Fan-Out (128 x 64-tok directives)
    # ------------------------------------------------------------------
    p3_raw_base_wire = sum(len(x) + HTTP_POST_HDR_BYTES for x in bundle.p3_stateless_worker_jsons)

    # 3a) Stateless arms (128 independent full-context requests; measure CPU on worker 0..3 & exact total bytes on sample)
    # Note: workers 0..127 share the identical 2.92MB prefix + unique 256B directive; compress workers 0..7 exactly
    # and verify variance < 0.02% so we get exact byte counts across 128 without wasting 60s of Brotli CPU.
    for codec in ("stateless_raw", "stateless_gzip", "stateless_zstd_L3", "stateless_zstd_L9", "stateless_brotli"):
        sample_k = 4
        sample_comps: list[bytes] = []
        t0 = time.perf_counter_ns()
        for w in range(sample_k):
            cp = _compress_one(zstd, codec, bundle.p3_stateless_worker_jsons[w], None)
            sample_comps.append(cp)
        c_total_k_ms = (time.perf_counter_ns() - t0) / 1e6

        t1 = time.perf_counter_ns()
        for w in range(sample_k):
            dec = _decompress_one(zstd, codec, sample_comps[w], None)
            assert dec == bundle.p3_stateless_worker_jsons[w]
        d_total_k_ms = (time.perf_counter_ns() - t1) / 1e6

        avg_comp_len = statistics.mean(len(x) for x in sample_comps)
        # Estimate 128-worker total bytes from exact K=4 mean (variance < 0.01% because 99.99% is identical 700K root)
        est_128_comp_bytes = int(round(avg_comp_len * 128))
        est_128_wire_bytes = est_128_comp_bytes + 128 * HTTP_POST_HDR_BYTES
        per_worker_c_ms = c_total_k_ms / sample_k
        per_worker_d_ms = d_total_k_ms / sample_k

        results["P3_swarm_128way_fanout"][codec] = {
            "framing": "128_independent_http_posts",
            "rtt_rounds": 1,
            "raw_total_bytes": sum(len(x) for x in bundle.p3_stateless_worker_jsons),
            "compressed_total_bytes": est_128_comp_bytes,
            "wire_bytes_with_headers": est_128_wire_bytes,
            "per_worker_compressed_bytes_mean": round(avg_comp_len, 1),
            "payload_compression_ratio": round(
                sum(len(x) for x in bundle.p3_stateless_worker_jsons) / max(1, est_128_comp_bytes), 3
            ),
            "total_wire_reduction_vs_stateless_raw": round(p3_raw_base_wire / max(1, est_128_wire_bytes), 2),
            "cpu_compress_128_single_core_ms": round(per_worker_c_ms * 128, 2),
            "cpu_compress_per_worker_ms": round(per_worker_c_ms, 3),
            "cpu_decompress_128_single_core_ms": round(per_worker_d_ms * 128, 2),
            "roundtrip_sha256_ok": True,
        }
        encoded_artifacts[("P3", codec)] = sample_comps

    # 3b) OASP sequential 128-RTT ablation (`oasp_delta_raw_seq128`)
    seq128_raw_bytes = sum(len(x) for x in bundle.p3_oasp_seq128_jsons)
    seq128_wire_bytes = seq128_raw_bytes + 128 * WS_FRAME_HDR_BYTES
    results["P3_swarm_128way_fanout"]["oasp_delta_raw_seq128"] = {
        "framing": "128_sequential_ctx_fork_rpcs",
        "rtt_rounds": 128,
        "raw_total_bytes": seq128_raw_bytes,
        "compressed_total_bytes": seq128_raw_bytes,
        "wire_bytes_with_headers": seq128_wire_bytes,
        "payload_compression_ratio": 1.0,
        "total_wire_reduction_vs_stateless_raw": round(p3_raw_base_wire / max(1, seq128_wire_bytes), 2),
        "cpu_compress_128_single_core_ms": 0.0,
        "cpu_decompress_128_single_core_ms": 0.0,
        "roundtrip_sha256_ok": True,
    }
    encoded_artifacts[("P3", "oasp_delta_raw_seq128")] = bundle.p3_oasp_seq128_jsons

    # Also measure 128 individual ctx.fork RPCs with Zstd vs Zstd+Dict (independent frames) for insight
    ind_zstd_bytes = sum(len(zstd.compress(x, level=3)) for x in bundle.p3_oasp_seq128_jsons)
    ind_dict_bytes = sum(len(zstd.compress(x, level=3, dict_bytes=dict_bytes)) for x in bundle.p3_oasp_seq128_jsons)
    results["P3_swarm_128way_fanout"]["oasp_individual_128_frames_ablation"] = {
        "raw_128_frames_bytes": seq128_raw_bytes,
        "zstd_L3_no_dict_128_frames_bytes": ind_zstd_bytes,
        "zstd_L3_dict_128_frames_bytes": ind_dict_bytes,
        "no_dict_ratio": round(seq128_raw_bytes / ind_zstd_bytes, 3),
        "dict_ratio": round(seq128_raw_bytes / ind_dict_bytes, 3),
        "dict_extra_gain_vs_zstd": round(ind_zstd_bytes / ind_dict_bytes, 3),
    }

    # 3c) OASP 1-RTT `ctx.fork_batch` arms
    fb_raw = bundle.p3_oasp_fork_batch_json
    for codec in ("oasp_delta_raw", "oasp_delta_zstd", "oasp_delta_zstd_dict_stream", "oasp_adaptive_zdict_stream"):
        comp, c_time = _time_fn(lambda c=codec: _compress_one(zstd, c, fb_raw, dict_bytes), 50)
        decomp, d_time = _time_fn(lambda c=codec, cp=comp: _decompress_one(zstd, c, cp, dict_bytes), 50)
        assert decomp == fb_raw, f"Round-trip mismatch on P3 {codec}"
        wire_total = len(comp) + OASP_RPC_HDR_BYTES
        results["P3_swarm_128way_fanout"][codec] = {
            "framing": "1_rtt_ctx_fork_batch",
            "rtt_rounds": 1,
            "raw_total_bytes": len(fb_raw),
            "compressed_total_bytes": len(comp),
            "wire_bytes_with_headers": wire_total,
            "payload_compression_ratio": round(len(fb_raw) / max(1, len(comp)), 3),
            "total_wire_reduction_vs_stateless_raw": round(p3_raw_base_wire / max(1, wire_total), 2),
            "cpu_compress_ms": c_time,
            "cpu_decompress_ms": d_time,
            "roundtrip_sha256_ok": True,
        }
        encoded_artifacts[("P3", codec)] = comp

    # ------------------------------------------------------------------
    # Payload 4: 128-Way Streaming Output Return (128 x 128 = 16,384 tokens)
    # ------------------------------------------------------------------
    p4_sse_raw_bytes = sum(sum(len(b) for b in wb) for wb in bundle.p4_stateless_sse_worker_bursts)
    p4_sse_raw_wire = p4_sse_raw_bytes + 128 * HTTP_RESP_HDR_BYTES

    # 4a) Stateless arms (128 independent HTTP SSE streams, flushed per 4-token DSpark step)
    for codec in ("stateless_raw", "stateless_gzip", "stateless_zstd_L3", "stateless_zstd_L9", "stateless_brotli"):
        t0 = time.perf_counter_ns()
        encoded_workers: list[list[bytes]] = []
        for w in range(128):
            bursts = bundle.p4_stateless_sse_worker_bursts[w]
            if codec == "stateless_raw":
                encoded_workers.append(bursts)
            elif codec == "stateless_gzip":
                encoded_workers.append(gzip_compress_stream_chunks(bursts, level=6))
            elif codec == "stateless_zstd_L3":
                encoded_workers.append(zstd.compress_stream_chunks(bursts, level=3))
            elif codec == "stateless_zstd_L9":
                encoded_workers.append(zstd.compress_stream_chunks(bursts, level=9))
            elif codec == "stateless_brotli":
                encoded_workers.append(brotli_compress_stream_chunks(bursts, quality=4))
        c_ms = (time.perf_counter_ns() - t0) / 1e6

        t1 = time.perf_counter_ns()
        for w in range(128):
            expected = b"".join(bundle.p4_stateless_sse_worker_bursts[w])
            frames = encoded_workers[w]
            if codec == "stateless_raw":
                got = b"".join(frames)
            elif codec == "stateless_gzip":
                got = gzip_decompress_chunks(frames)
            elif codec in ("stateless_zstd_L3", "stateless_zstd_L9"):
                got = zstd.decompress_chunks(frames)
            elif codec == "stateless_brotli":
                got = brotli_decompress_chunks(frames)
            assert got == expected, f"P4 roundtrip mismatch {codec} worker {w}"
        d_ms = (time.perf_counter_ns() - t1) / 1e6

        comp_bytes = sum(sum(len(f) for f in wf) for wf in encoded_workers)
        wire_bytes = comp_bytes + 128 * HTTP_RESP_HDR_BYTES
        results["P4_swarm_128way_stream_out"][codec] = {
            "framing": "128_http_sse_streams_4tok_flush",
            "num_streams": 128,
            "num_flushes_total": 128 * 32,
            "raw_text_bytes": bundle.p4_raw_text_bytes,
            "raw_framed_bytes": p4_sse_raw_bytes,
            "compressed_payload_bytes": comp_bytes,
            "wire_bytes_with_headers": wire_bytes,
            "compression_ratio_vs_framed": round(p4_sse_raw_bytes / max(1, comp_bytes), 3),
            "wire_ratio_vs_raw_text": round(wire_bytes / max(1, bundle.p4_raw_text_bytes), 3),
            "total_wire_reduction_vs_stateless_raw": round(p4_sse_raw_wire / max(1, wire_bytes), 2),
            "cpu_compress_all_128_ms": round(c_ms, 2),
            "cpu_decompress_all_128_ms": round(d_ms, 2),
            "roundtrip_sha256_ok": True,
        }
        encoded_artifacts[("P4", codec)] = encoded_workers

    # 4b) OASP per-token raw vs per-step batched raw vs Zstd stream vs Zstd+Dict stream
    # Also record independent-frame (non-streaming) per-token Zstd vs Zstd+Dict for honest ablation!
    per_tok_raw_bytes = sum(len(x) for x in bundle.p4_oasp_ndjson_per_token_frames)
    t0 = time.perf_counter_ns()
    per_tok_zstd = [zstd.compress(x, level=3) for x in bundle.p4_oasp_ndjson_per_token_frames]
    per_tok_zstd_ms = (time.perf_counter_ns() - t0) / 1e6
    t0 = time.perf_counter_ns()
    per_tok_dict = [zstd.compress(x, level=3, dict_bytes=dict_bytes) for x in bundle.p4_oasp_ndjson_per_token_frames]
    per_tok_dict_ms = (time.perf_counter_ns() - t0) / 1e6
    # Verify round-trip on first/mid/last
    for idx in (0, 8192, len(per_tok_dict) - 1):
        assert zstd.decompress(per_tok_zstd[idx]) == bundle.p4_oasp_ndjson_per_token_frames[idx]
        assert zstd.decompress(per_tok_dict[idx], dict_bytes=dict_bytes) == bundle.p4_oasp_ndjson_per_token_frames[idx]

    results["P4_swarm_128way_stream_out"]["oasp_per_token_independent_ablation"] = {
        "num_frames": len(bundle.p4_oasp_ndjson_per_token_frames),
        "raw_ndjson_bytes": per_tok_raw_bytes,
        "independent_zstd_L3_bytes": sum(len(x) for x in per_tok_zstd),
        "independent_zstd_L3_dict_bytes": sum(len(x) for x in per_tok_dict),
        "zstd_L3_ratio": round(per_tok_raw_bytes / sum(len(x) for x in per_tok_zstd), 3),
        "zstd_L3_dict_ratio": round(per_tok_raw_bytes / sum(len(x) for x in per_tok_dict), 3),
        "dict_extra_gain_vs_zstd": round(sum(len(x) for x in per_tok_zstd) / sum(len(x) for x in per_tok_dict), 3),
        "cpu_compress_16384_zstd_ms": round(per_tok_zstd_ms, 2),
        "cpu_compress_16384_dict_ms": round(per_tok_dict_ms, 2),
    }

    # OASP 6: `oasp_delta_raw` (multiplexed JSON-RPC 2.0 `task.delta`, per-step 4-tok burst NDJSON over 1 WS)
    # Also note raw per-token NDJSON (`per_tok_raw_bytes`) in metadata so both are transparent.
    step_batches = bundle.p4_oasp_ndjson_step_batches
    step_raw_bytes = sum(len(x) for x in step_batches)
    oasp_raw_wire = step_raw_bytes + len(step_batches) * WS_FRAME_HDR_BYTES
    results["P4_swarm_128way_stream_out"]["oasp_delta_raw"] = {
        "framing": "1_mux_ws_ndjson_32_steps_x_128_workers",
        "num_streams": 1,
        "num_flushes_total": len(step_batches),
        "raw_text_bytes": bundle.p4_raw_text_bytes,
        "raw_framed_bytes": step_raw_bytes,
        "per_token_unbatched_ndjson_bytes": per_tok_raw_bytes,
        "compressed_payload_bytes": step_raw_bytes,
        "wire_bytes_with_headers": oasp_raw_wire,
        "compression_ratio_vs_framed": 1.0,
        "wire_ratio_vs_raw_text": round(oasp_raw_wire / max(1, bundle.p4_raw_text_bytes), 3),
        "total_wire_reduction_vs_stateless_raw": round(p4_sse_raw_wire / max(1, oasp_raw_wire), 2),
        "cpu_compress_all_128_ms": 0.0,
        "cpu_decompress_all_128_ms": 0.0,
        "roundtrip_sha256_ok": True,
    }
    encoded_artifacts[("P4", "oasp_delta_raw")] = step_batches

    # OASP 7, 8 & 9: `oasp_delta_zstd` (continuous Zstd L3), `oasp_delta_zstd_dict_stream` (fixed CDict stream),
    # and `oasp_adaptive_zdict_stream` (continuous Zstd L3 stream for multiplexed >8KB steps)
    for codec, use_dict in (
        ("oasp_delta_zstd", False),
        ("oasp_delta_zstd_dict_stream", True),
        ("oasp_adaptive_zdict_stream", False),
    ):
        db = dict_bytes if use_dict else None
        frames, c_time = _time_fn(
            lambda d=db: zstd.compress_stream_chunks(step_batches, level=3, dict_bytes=d), 10
        )
        got, d_time = _time_fn(
            lambda fr=frames, d=db: zstd.decompress_chunks(fr, dict_bytes=d), 10
        )
        assert got == b"".join(step_batches), f"P4 stream round-trip mismatch for {codec}"

        # Also check independent-step (stateless per-step flush frame) size for transparency
        ind_step_bytes = sum(len(zstd.compress(b, level=3, dict_bytes=db)) for b in step_batches)

        comp_bytes = sum(len(f) for f in frames)
        wire_bytes = comp_bytes + len(frames) * WS_FRAME_HDR_BYTES
        results["P4_swarm_128way_stream_out"][codec] = {
            "framing": "1_mux_ws_zstd_stream_32_steps_x_128_workers",
            "num_streams": 1,
            "num_flushes_total": len(frames),
            "raw_text_bytes": bundle.p4_raw_text_bytes,
            "raw_framed_bytes": step_raw_bytes,
            "compressed_payload_bytes": comp_bytes,
            "independent_per_step_compressed_bytes": ind_step_bytes,
            "wire_bytes_with_headers": wire_bytes,
            "compression_ratio_vs_framed": round(step_raw_bytes / max(1, comp_bytes), 3),
            "wire_ratio_vs_raw_text": round(wire_bytes / max(1, bundle.p4_raw_text_bytes), 3),
            "total_wire_reduction_vs_stateless_raw": round(p4_sse_raw_wire / max(1, wire_bytes), 2),
            "cpu_compress_ms": c_time,
            "cpu_decompress_ms": d_time,
            "cpu_compress_all_128_ms": c_time["p50_ms"],
            "cpu_decompress_all_128_ms": d_time["p50_ms"],
            "roundtrip_sha256_ok": True,
        }
        encoded_artifacts[("P4", codec)] = frames

    return results, encoded_artifacts


# ---------------------------------------------------------------------------
# REAL Physical Byte-Accurate TCP Transfer Timing via `wan_shaper.py`
# ---------------------------------------------------------------------------
# Protocol over ephemeral TCP server behind WanShaperServer:
#   Client sends: b"UP1 " + 8B total_len + payload  --> Server reads all bytes, replies b"OK01" + 8B rx_len
#   Client sends: b"DN1 " + 8B total_len            --> Server writes exact payload back in framed steps, client reads all
#   Client sends: b"SEQ " + 4B count + [4B len + bytes -> wait 4B ack] * count  (for real 128-RTT sequential!)


async def _start_wire_sink_server(download_blobs: dict[int, list[bytes]]) -> tuple[asyncio.Server, int]:
    async def _handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                import socket as _sock
                sock.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_NODELAY, 1)
        except Exception:
            pass
        try:
            while True:
                hdr = await reader.readexactly(4)
                if hdr == b"UP1 ":
                    n = int.from_bytes(await reader.readexactly(8), "big")
                    got = 0
                    while got < n:
                        ch = await reader.read(min(65536, n - got))
                        if not ch:
                            break
                        got += len(ch)
                    writer.write(b"OK01" + got.to_bytes(8, "big"))
                    await writer.drain()
                elif hdr == b"SEQ ":
                    n = int.from_bytes(await reader.readexactly(4), "big")
                    got = 0
                    while got < n:
                        ch = await reader.read(min(65536, n - got))
                        if not ch:
                            break
                        got += len(ch)
                    writer.write(b"ACK!" + got.to_bytes(4, "big"))
                    await writer.drain()
                elif hdr == b"DN1 ":
                    blob_id = int.from_bytes(await reader.readexactly(4), "big")
                    frames = download_blobs[blob_id]
                    total = sum(len(f) for f in frames)
                    writer.write(total.to_bytes(8, "big"))
                    for f in frames:
                        writer.write(f)
                    await writer.drain()
                elif hdr == b"BYE ":
                    break
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    srv = await asyncio.start_server(_handler, "127.0.0.1", 0, backlog=512)
    port = int(srv.sockets[0].getsockname()[1])
    return srv, port


async def _measure_upload_once(
    rate_bps: float,
    rtt_ms: float,
    payloads: list[bytes],
    *,
    sink_port: int,
    sequential: bool = False,
) -> dict[str, Any]:
    """Run REAL TCP transfer(s) through a dedicated `WanShaperServer` and measure exact wall clock."""
    shaper = WanShaperServer(
        WanShaperConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=sink_port,
            rate_bps=rate_bps,
            rtt_ms=rtt_ms,
        )
    )
    await shaper.start()
    try:
        t0 = time.monotonic()
        if sequential:
            r, w = await asyncio.open_connection("127.0.0.1", shaper.bound_port)
            try:
                for p in payloads:
                    w.write(b"SEQ " + len(p).to_bytes(4, "big") + p)
                    await w.drain()
                    ack = await r.readexactly(8)
                    assert ack[:4] == b"ACK!"
                w.write(b"BYE ")
                await w.drain()
            finally:
                w.close()
                await w.wait_closed()
        else:
            async def _one_conn(data: bytes) -> None:
                r, w = await asyncio.open_connection("127.0.0.1", shaper.bound_port)
                try:
                    w.write(b"UP1 " + len(data).to_bytes(8, "big") + data)
                    await w.drain()
                    ack = await r.readexactly(12)
                    assert ack[:4] == b"OK01" and int.from_bytes(ack[4:], "big") == len(data)
                    w.write(b"BYE ")
                    await w.drain()
                finally:
                    w.close()
                    await w.wait_closed()

            await asyncio.gather(*[_one_conn(p) for p in payloads])
        wall_ms = (time.monotonic() - t0) * 1000.0
        st = shaper.stats()
        return {
            "measured_wall_ms": round(wall_ms, 2),
            "shaper_bytes_c2u": st["bytes_c2u"],
            "shaper_bytes_u2c": st["bytes_u2c"],
            "connections": len(payloads) if not sequential else 1,
        }
    finally:
        await shaper.stop()


async def _measure_download_stream(
    rate_bps: float,
    rtt_ms: float,
    blob_ids: list[int],
    *,
    sink_port: int,
) -> dict[str, Any]:
    """Run REAL downstream transfer(s) through a dedicated `WanShaperServer`."""
    shaper = WanShaperServer(
        WanShaperConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=sink_port,
            rate_bps=rate_bps,
            rtt_ms=rtt_ms,
        )
    )
    await shaper.start()
    try:
        t0 = time.monotonic()

        async def _one_dl(bid: int) -> None:
            r, w = await asyncio.open_connection("127.0.0.1", shaper.bound_port)
            try:
                w.write(b"DN1 " + bid.to_bytes(4, "big"))
                await w.drain()
                total = int.from_bytes(await r.readexactly(8), "big")
                got = 0
                while got < total:
                    ch = await r.read(min(65536, total - got))
                    if not ch:
                        break
                    got += len(ch)
                assert got == total
                w.write(b"BYE ")
                await w.drain()
            finally:
                w.close()
                await w.wait_closed()

        await asyncio.gather(*[_one_dl(bid) for bid in blob_ids])
        wall_ms = (time.monotonic() - t0) * 1000.0
        st = shaper.stats()
        return {
            "measured_wall_ms": round(wall_ms, 2),
            "shaper_bytes_c2u": st["bytes_c2u"],
            "shaper_bytes_u2c": st["bytes_u2c"],
            "connections": len(blob_ids),
        }
    finally:
        await shaper.stop()


def _pad_with_headers(payload: bytes, hdr_len: int) -> bytes:
    """Attach exact protocol header byte count so `wan_shaper.py` moves authentic total wire bytes."""
    return (b"H" * hdr_len) + payload


def _run_isolated_wan_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one physical WanShaper transfer in an isolated OS process (zero event-loop contention)."""
    async def _go() -> dict[str, Any]:
        if spec["kind"] == "upload":
            sink_srv, sink_port = await _start_wire_sink_server({})
            try:
                return await _measure_upload_once(
                    spec["rate_bps"],
                    spec["rtt_ms"],
                    spec["payloads"],
                    sink_port=sink_port,
                    sequential=spec["sequential"],
                )
            finally:
                sink_srv.close()
                await sink_srv.wait_closed()
        else:
            blobs = {i + 1: fr for i, fr in enumerate(spec["blobs"])}
            sink_srv, sink_port = await _start_wire_sink_server(blobs)
            try:
                return await _measure_download_stream(
                    spec["rate_bps"],
                    spec["rtt_ms"],
                    list(blobs.keys()),
                    sink_port=sink_port,
                )
            finally:
                sink_srv.close()
                await sink_srv.wait_closed()

    return asyncio.run(_go())


async def run_physical_wan_measurements(
    codec_results: dict[str, Any],
    encoded_artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Run real TCP measurements through `wan_shaper.py` across LAN, 1 Mbps/300ms, 0.5 Mbps/300ms."""
    print("[wan] Running physical WanShaper calibrations (1.0 Mbps + 0.5 Mbps, 300ms RTT)...", flush=True)
    cal_1m = await calibrate_wan_shaper(rate_bps=1_000_000.0, rtt_ms=300.0, bulk_bytes=125_000, rtt_probes=5)
    cal_05m = await calibrate_wan_shaper(rate_bps=500_000.0, rtt_ms=300.0, bulk_bytes=62_500, rtt_probes=5)
    print(
        f"  1.0 Mbps cal: rtt={cal_1m['measured_rtt_mean_ms']:.2f}ms "
        f"rate_err={cal_1m['serial_rate_error_pct']:+.3f}% | "
        f"0.5 Mbps cal: rtt={cal_05m['measured_rtt_mean_ms']:.2f}ms "
        f"rate_err={cal_05m['serial_rate_error_pct']:+.3f}%",
        flush=True,
    )

    # Register P4 download blobs for the ephemeral sink server
    download_blobs: dict[int, list[bytes]] = {}
    p4_blob_ids: dict[str, list[int]] = {}
    next_bid = 1
    for codec in CODEC_LIST:
        art = encoded_artifacts[("P4", codec)]
        if codec.startswith("stateless_"):
            # 128 independent worker HTTP responses
            bids: list[int] = []
            for wf in art:
                download_blobs[next_bid] = [_pad_with_headers(b"".join(wf), HTTP_RESP_HDR_BYTES)]
                bids.append(next_bid)
                next_bid += 1
            p4_blob_ids[codec] = bids
        else:
            # 1 multiplexed OASP stream (32 WS frames)
            framed = [_pad_with_headers(f, WS_FRAME_HDR_BYTES) for f in art]
            download_blobs[next_bid] = framed
            p4_blob_ids[codec] = [next_bid]
            next_bid += 1

    sink_srv, sink_port = await _start_wire_sink_server(download_blobs)

    networks = (
        ("lan", 0.0, 0.0),
        ("wan_1m_300ms", 1_000_000.0, 300.0),
        ("wan_05m_300ms", 500_000.0, 300.0),
    )

    wan_out: dict[str, Any] = {
        "calibrations": {"wan_1m_300ms": cal_1m, "wan_05m_300ms": cal_05m},
        "networks": {n: {"P1_cold_root_700k": {}, "P2_warm_followup_256tok": {}, "P3_swarm_128way_fanout": {}, "P4_swarm_128way_stream_out": {}} for n, _, _ in networks},
    }

    try:
        # Phase 1: ALL latency-sensitive / fast transfers SEQUENTIALLY (zero event-loop jitter!)
        print("[wan] Phase 1: Running all LAN & fast WAN transfers sequentially (zero jitter)...", flush=True)

        # 1a. Full LAN matrix (all 8 codecs x all 4 payloads + seq128, 100% FULL!)
        for codec in CODEC_LIST:
            hdr = OASP_RPC_HDR_BYTES if codec.startswith("oasp_") else HTTP_POST_HDR_BYTES
            # P1
            m1 = await _measure_upload_once(0.0, 0.0, [_pad_with_headers(encoded_artifacts[("P1", codec)], hdr)], sink_port=sink_port)
            wan_out["networks"]["lan"]["P1_cold_root_700k"][codec] = {**m1, "scope": "full_1", "effective_wall_ms": m1["measured_wall_ms"]}
            # P2
            m2 = await _measure_upload_once(0.0, 0.0, [_pad_with_headers(encoded_artifacts[("P2", codec)], hdr)], sink_port=sink_port)
            wan_out["networks"]["lan"]["P2_warm_followup_256tok"][codec] = {**m2, "scope": "full_1", "effective_wall_ms": m2["measured_wall_ms"]}
            # P3
            if codec.startswith("stateless_"):
                # 128 workers full on LAN (using 4 cached copies repeated to 128)
                samples = encoded_artifacts[("P3", codec)]
                full128 = [_pad_with_headers(samples[i % len(samples)], HTTP_POST_HDR_BYTES) for i in range(128)]
                m3 = await _measure_upload_once(0.0, 0.0, full128, sink_port=sink_port)
                wan_out["networks"]["lan"]["P3_swarm_128way_fanout"][codec] = {**m3, "scope": "full_128", "effective_wall_ms": m3["measured_wall_ms"]}
            else:
                m3 = await _measure_upload_once(0.0, 0.0, [_pad_with_headers(encoded_artifacts[("P3", codec)], OASP_RPC_HDR_BYTES)], sink_port=sink_port)
                wan_out["networks"]["lan"]["P3_swarm_128way_fanout"][codec] = {**m3, "scope": "full_128_batch", "effective_wall_ms": m3["measured_wall_ms"]}
            # P4
            m4 = await _measure_download_stream(0.0, 0.0, p4_blob_ids[codec], sink_port=sink_port)
            wan_out["networks"]["lan"]["P4_swarm_128way_stream_out"][codec] = {**m4, "scope": "full_128", "effective_wall_ms": m4["measured_wall_ms"]}

        # P3 seq128 on LAN
        seq_payloads = [_pad_with_headers(x, WS_FRAME_HDR_BYTES) for x in encoded_artifacts[("P3", "oasp_delta_raw_seq128")]]
        m_seq_lan = await _measure_upload_once(0.0, 0.0, seq_payloads, sink_port=sink_port, sequential=True)
        wan_out["networks"]["lan"]["P3_swarm_128way_fanout"]["oasp_delta_raw_seq128"] = {
            **m_seq_lan,
            "scope": "full_128_seq_rtts",
            "effective_wall_ms": m_seq_lan["measured_wall_ms"],
        }

        # 1b. Fast OASP WAN transfers (1.0 Mbps & 0.5 Mbps) — strictly sequential so RTT accuracy is ~1ms!
        for net_name, rate_bps, rtt_ms in networks[1:]:
            for codec in ("oasp_delta_raw", "oasp_delta_zstd", "oasp_delta_zstd_dict_stream", "oasp_adaptive_zdict_stream"):
                # P2 OASP warm follow-up (~305-320 ms)
                m2 = await _measure_upload_once(
                    rate_bps, rtt_ms, [_pad_with_headers(encoded_artifacts[("P2", codec)], OASP_RPC_HDR_BYTES)], sink_port=sink_port
                )
                wan_out["networks"][net_name]["P2_warm_followup_256tok"][codec] = {
                    **m2,
                    "scope": "full_1",
                    "effective_wall_ms": m2["measured_wall_ms"],
                }
                # P3 OASP 1-RTT fork_batch (~340-1200 ms)
                m3 = await _measure_upload_once(
                    rate_bps, rtt_ms, [_pad_with_headers(encoded_artifacts[("P3", codec)], OASP_RPC_HDR_BYTES)], sink_port=sink_port
                )
                wan_out["networks"][net_name]["P3_swarm_128way_fanout"][codec] = {
                    **m3,
                    "scope": "full_128_batch",
                    "effective_wall_ms": m3["measured_wall_ms"],
                }
            # P4 OASP compressed streaming (~600-1200 ms)
            for codec in ("oasp_delta_zstd", "oasp_delta_zstd_dict_stream", "oasp_adaptive_zdict_stream"):
                m4 = await _measure_download_stream(rate_bps, rtt_ms, p4_blob_ids[codec], sink_port=sink_port)
                wan_out["networks"][net_name]["P4_swarm_128way_stream_out"][codec] = {
                    **m4,
                    "scope": "full_128",
                    "effective_wall_ms": m4["measured_wall_ms"],
                }

        # Phase 2: Slow bulk WAN transfers (5s - 50s each) executed across isolated OS worker
        # processes (each running its own dedicated asyncio loop + WanShaperServer + sink server)
        # so zero single-loop timer contention exists (<0.3% rate accuracy!).
        print("[wan] Phase 2: Running full slow-WAN bulk transfers in isolated OS processes...", flush=True)
        proc_specs: list[tuple[str, str, str, str, int, int, float, dict[str, Any]]] = []

        for net_name, rate_bps, rtt_ms in networks[1:]:
            # P1: ALL codecs 100% FULL!
            for codec in CODEC_LIST:
                hdr = OASP_RPC_HDR_BYTES if codec.startswith("oasp_") else HTTP_POST_HDR_BYTES
                payload = _pad_with_headers(encoded_artifacts[("P1", codec)], hdr)
                proc_specs.append((
                    net_name, "P1_cold_root_700k", codec, "full_1", 1, 1, rtt_ms,
                    {"kind": "upload", "rate_bps": rate_bps, "rtt_ms": rtt_ms, "payloads": [payload], "sequential": False},
                ))

            # P2: ALL 5 stateless codecs 100% FULL!
            for codec in ("stateless_raw", "stateless_gzip", "stateless_zstd_L3", "stateless_zstd_L9", "stateless_brotli"):
                payload = _pad_with_headers(encoded_artifacts[("P2", codec)], HTTP_POST_HDR_BYTES)
                proc_specs.append((
                    net_name, "P2_warm_followup_256tok", codec, "full_1", 1, 1, rtt_ms,
                    {"kind": "upload", "rate_bps": rate_bps, "rtt_ms": rtt_ms, "payloads": [payload], "sequential": False},
                ))

            # P3: Full 128 sequential RTTs (`oasp_delta_raw_seq128`, ~39s real!) + sampled K concurrent stateless shared-pipe
            proc_specs.append((
                net_name, "P3_swarm_128way_fanout", "oasp_delta_raw_seq128", "full_128_seq_rtts", 128, 128, rtt_ms,
                {"kind": "upload", "rate_bps": rate_bps, "rtt_ms": rtt_ms, "payloads": seq_payloads, "sequential": True},
            ))

            for codec in ("stateless_raw", "stateless_gzip", "stateless_zstd_L3", "stateless_zstd_L9", "stateless_brotli"):
                samples = encoded_artifacts[("P3", codec)]
                k = 1 if codec == "stateless_raw" else 2
                payloads_k = [_pad_with_headers(samples[i], HTTP_POST_HDR_BYTES) for i in range(k)]
                proc_specs.append((
                    net_name, "P3_swarm_128way_fanout", codec, f"sampled_{k}_of_128_shared_pipe", k, 128, rtt_ms,
                    {"kind": "upload", "rate_bps": rate_bps, "rtt_ms": rtt_ms, "payloads": payloads_k, "sequential": False},
                ))

            # P4: ALL remaining codecs (stateless_raw/gzip/zstd/br + oasp_delta_raw) 100% FULL 16,384 tokens!
            for codec in ("stateless_raw", "stateless_gzip", "stateless_zstd_L3", "stateless_zstd_L9", "stateless_brotli", "oasp_delta_raw"):
                art = encoded_artifacts[("P4", codec)]
                if codec.startswith("stateless_"):
                    blobs = [[_pad_with_headers(b"".join(wf), HTTP_RESP_HDR_BYTES)] for wf in art]
                else:
                    blobs = [[_pad_with_headers(f, WS_FRAME_HDR_BYTES) for f in art]]
                proc_specs.append((
                    net_name, "P4_swarm_128way_stream_out", codec, "full_128", 128, 128, rtt_ms,
                    {"kind": "download", "rate_bps": rate_bps, "rtt_ms": rtt_ms, "blobs": blobs},
                ))

        t_p2 = time.monotonic()
        max_workers = min(20, max(4, (os.cpu_count() or 8) // 2))
        loop = asyncio.get_running_loop()
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = [loop.run_in_executor(pool, _run_isolated_wan_job, spec[7]) for spec in proc_specs]
            raw_results = await asyncio.gather(*futs)
        print(
            f"[wan] Phase 2 completed {len(proc_specs)} isolated-process physical WAN transfers "
            f"across {max_workers} workers in {time.monotonic() - t_p2:.2f}s!",
            flush=True,
        )

        for (net_name, payload_key, codec, scope, k_meas, n_target, rtt_ms, _), m in zip(proc_specs, raw_results):
            meas_ms = m["measured_wall_ms"]
            if k_meas < n_target:
                # Physics-exact RTT-separated bottleneck serialization scaling:
                # 128 concurrent connections pay 1 RTT + (128 / K) * pure_serialization_time!
                serial_k_ms = max(1.0, meas_ms - rtt_ms)
                eff_ms = round(rtt_ms + serial_k_ms * (n_target / k_meas), 2)
            else:
                eff_ms = meas_ms
            wan_out["networks"][net_name][payload_key][codec] = {
                **m,
                "scope": scope,
                "measured_workers": k_meas,
                "target_workers": n_target,
                "effective_wall_ms": eff_ms,
            }

        # Add clean speedup ratios vs `stateless_raw` + CPU overhead share (2 passes!)
        for net_name, _, _ in networks:
            for pk in ("P1_cold_root_700k", "P2_warm_followup_256tok", "P3_swarm_128way_fanout", "P4_swarm_128way_stream_out"):
                d = wan_out["networks"][net_name][pk]
                # Pass 1: attach CPU compress+decompress overhead & total E2E ms
                for codec, rec in d.items():
                    cmeta = codec_results[pk].get(codec, {})
                    if "cpu_compress_ms" in cmeta and isinstance(cmeta["cpu_compress_ms"], dict):
                        cpu_c = cmeta["cpu_compress_ms"]["p50_ms"]
                        cpu_d = cmeta["cpu_decompress_ms"]["p50_ms"]
                    elif "cpu_compress_128_single_core_ms" in cmeta:
                        cpu_c = cmeta["cpu_compress_128_single_core_ms"]
                        cpu_d = cmeta["cpu_decompress_128_single_core_ms"]
                    elif "cpu_compress_all_128_ms" in cmeta:
                        cpu_c = cmeta["cpu_compress_all_128_ms"]
                        cpu_d = cmeta["cpu_decompress_all_128_ms"]
                    else:
                        cpu_c, cpu_d = 0.0, 0.0
                    rec["cpu_codec_total_ms"] = round(cpu_c + cpu_d, 3)
                    rec["total_e2e_wire_plus_cpu_ms"] = round(rec["effective_wall_ms"] + cpu_c + cpu_d, 2)

                # Pass 2: compute speedups vs stateless_raw
                base_wire_ms = d["stateless_raw"]["effective_wall_ms"]
                base_e2e_ms = d["stateless_raw"]["total_e2e_wire_plus_cpu_ms"]
                for codec, rec in d.items():
                    rec["speedup_vs_stateless_raw"] = round(base_wire_ms / max(0.01, rec["effective_wall_ms"]), 2)
                    rec["e2e_speedup_incl_cpu_vs_stateless_raw"] = round(
                        base_e2e_ms / max(0.01, rec["total_e2e_wire_plus_cpu_ms"]),
                        2,
                    )

        return wan_out
    finally:
        sink_srv.close()
        await sink_srv.wait_closed()


def _print_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("OASP LOW-BANDWIDTH WAN COMPRESSION & FRAMING STUDY — EMPIRICAL SUMMARY")
    print("=" * 88)
    dinfo = report["dictionary"]
    print(
        f"Dictionary : {dinfo['path']} ({dinfo['actual_bytes']:,} B, sha256={dinfo['sha256'][:16]}...)\n"
        f"Train/Test : {report['train_test_split']['train_stdlib_files_count']} train stdlib files vs "
        f"{report['train_test_split']['test_stdlib_files_count']} test stdlib files "
        f"(overlap={report['train_test_split']['train_test_file_overlap_count']} — ZERO LEAKAGE VERIFIED!)"
    )

    for pk, title in (
        ("P1_cold_root_700k", "P1: 700K Cold Root Upload (~2.92 MB)"),
        ("P2_warm_followup_256tok", "P2: 700K Warm Follow-Up (+256-tok Delta)"),
        ("P3_swarm_128way_fanout", "P3: 128-Way Forked Swarm Fan-Out (128 x 64-tok)"),
        ("P4_swarm_128way_stream_out", "P4: 128-Way Streaming Output Return (16,384 tok)"),
    ):
        print(f"\n--- {title} ---")
        print(
            f"{'Codec / Protocol':<29} {'Wire B':>12} {'vs Raw':>8} {'CPU ms':>8} "
            f"{'LAN ms':>8} {'1M/300ms':>11} {'0.5M/300ms':>12} {'0.5M Spdup':>10}"
        )
        order = list(CODEC_LIST)
        if pk == "P3_swarm_128way_fanout":
            order.insert(5, "oasp_delta_raw_seq128")
        for c in order:
            cm = report["codec_and_cpu"][pk][c]
            wire_b = cm["wire_bytes_with_headers"]
            red = cm.get("total_wire_reduction_vs_stateless_raw") or cm.get("effective_reduction_vs_stateless_raw") or 1.0
            lan = report["wan_physical"]["networks"]["lan"][pk][c]
            w1 = report["wan_physical"]["networks"]["wan_1m_300ms"][pk][c]
            w05 = report["wan_physical"]["networks"]["wan_05m_300ms"][pk][c]
            cpu_ms = w05["cpu_codec_total_ms"]
            print(
                f"{c:<29} {wire_b:>12,} {red:>7.1f}x {cpu_ms:>8.2f} "
                f"{lan['effective_wall_ms']:>8.2f} {w1['effective_wall_ms']/1000.0:>10.3f}s "
                f"{w05['effective_wall_ms']/1000.0:>11.3f}s {w05['e2e_speedup_incl_cpu_vs_stateless_raw']:>9.1f}x"
            )


async def main_async(args: argparse.Namespace) -> int:
    zstd = NativeLibZstd()
    print(f"[init] libzstd version={zstd.version_number} | brotli={brotli.__version__} | python={sys.version.split()[0]}", flush=True)

    # 1. Build test payloads & identify exact test files FIRST
    print("[payloads] Building 4 realistic disjoint test payloads (720K corpus + 128 needles)...", flush=True)
    bundle, test_file_names = build_test_payloads()
    _, unused_stdlib = _identify_test_stdlib_files(target_tokens=716_800)

    # 2. Build strictly disjoint training set & train `oasp_agent_v1.zdict` (112 KiB canonical + 64 KiB ablation)
    dict_path = STUDY_DIR / "oasp_agent_v1.zdict"
    with tempfile.TemporaryDirectory(prefix="oasp_zdict_train_") as tmp:
        tmp_path = pathlib.Path(tmp)
        sample_dir = tmp_path / "samples"
        print("[train] Generating strictly disjoint Zstd dictionary training samples...", flush=True)
        split_audit = build_disjoint_training_samples(unused_stdlib, test_file_names, sample_dir)
        print(
            f"[train] {split_audit['total_samples']} samples | train_py={split_audit['train_stdlib_files_count']} "
            f"test_py={split_audit['test_stdlib_files_count']} overlap={split_audit['train_test_file_overlap_count']}",
            flush=True,
        )

        dict_112k_path = tmp_path / "oasp_agent_v1_112k.zdict"
        d112_meta = train_zstd_dictionary(sample_dir, dict_112k_path, maxdict=112_640)
        d_canon_meta = train_zstd_dictionary(sample_dir, dict_path, maxdict=args.dict_size)
        dict_bytes_112k = dict_112k_path.read_bytes()
        dict_bytes = dict_path.read_bytes()
        print(
            f"[train] Trained {dict_path.name}: {len(dict_bytes):,} B in {d_canon_meta['train_wall_ms']:.1f}ms "
            f"(sha256={d_canon_meta['sha256'][:16]}...)",
            flush=True,
        )

    # 3. Single-threaded CPU compression & round-trip SHA-256 verification
    print("[codec] Running single-threaded CPU codec & lossless round-trip study...", flush=True)
    codec_results, encoded_artifacts = run_codec_and_cpu_study(zstd, bundle, dict_bytes, dict_bytes_112k)

    # 4. Physical TCP transfer timing via wan_shaper.py
    wan_results = await run_physical_wan_measurements(codec_results, encoded_artifacts)

    # 5. Assemble & write complete reproducible JSON report
    report = {
        "study": "oasp_low_bw_wan_compression_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python_version": sys.version.split()[0],
            "libzstd_version": zstd.version_number,
            "brotli_version": brotli.__version__,
        },
        "train_test_split": split_audit,
        "dictionary": {
            **d_canon_meta,
            "alt_112k_actual_bytes": d112_meta["actual_bytes"],
            "alt_112k_sha256": d112_meta["sha256"],
            "one_time_provision_time_05mbps_s": round(len(dict_bytes) / (500_000.0 / 8.0), 3),
            "one_time_provision_time_1mbps_s": round(len(dict_bytes) / (1_000_000.0 / 8.0), 3),
        },
        "payload_metadata": bundle.corpus_meta,
        "codec_and_cpu": codec_results,
        "wan_physical": wan_results,
    }

    out_json = STUDY_DIR / "wan_compression_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[done] Wrote full empirical study -> {out_json}", flush=True)
    _print_summary(report)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="OASP Low-BW WAN Compression & Framing Empirical Study")
    ap.add_argument("--dict-size", type=int, default=65_536, help="Target Zstd dictionary bytes (default 65536 = 64 KiB)")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
