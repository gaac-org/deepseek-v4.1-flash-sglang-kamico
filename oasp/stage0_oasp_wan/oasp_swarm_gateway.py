#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""oasp_swarm_gateway.py — Normative OASP-SPEC-1.0-DRAFT Full-Conformance Engine & Swarm Gateway.

Zero external pip dependencies required (pure Python 3.12+ asyncio stdlib +
auto-detected accelerated codecs):
  - Zstd: in-process ctypes `libzstd.so.1` (with optional `--zstd-dict <path>`
    `ZSTD_createCDict` / `ZSTD_createDDict`!) -> stdlib `compression.zstd` ->
    `zstandard` -> `/usr/bin/zstd` CLI fallback
  - Brotli: `brotli` -> `brotlicffi` (auto-detected)
  - Gzip: stdlib `gzip` / `zlib`
  - Identity: passthrough

Transports (All 3 Normative Bindings):
  - Same-host Unix Domain Socket (`--uds-path /tmp/...sock`, NDJSON, `chmod 0600`,
    Linux `SO_PEERCRED` -> `principal_id = "unix:uid:<uid>"`)
  - WebSocket `GET /v1/oasp/ws` (echoes `Sec-WebSocket-Protocol: oasp.v1`,
    `TCP_NODELAY`, full-duplex multiplexed pipelining, Text JSON-RPC & Binary Zstd)
  - HTTP: `POST /v1/oasp/rpc`, `POST /v1/chat/completions`, `POST /v1/responses`
    (exact §12.1 retention matrix), `GET /v1/oasp/health`, `GET /v1/oasp/kv/stats`,
    `GET /v1/oasp/stats`, `POST /v1/oasp/stats/reset`, `GET /v1/models`, `GET /health`

Profiles Implemented:
  - `oasp.core.v1` (L0): `oasp/hello`, `ctx.fork`/`ctx.create`, `ctx.inspect`,
    `ctx.drop(cascade)`, `task.submit`, `task.cancel`, `task.attach` (atomic
    replay-to-live handoff + `-32013`), streaming `task/event`, principal ACLs (`-32003`)
  - `oasp.sched.v1` (L1): workload classes, priorities (`0..=255`), §4.3 principal
    ceilings (clamp/reject), §8.3 split TTFT/completion deadlines (`-32020`),
    `task.reprioritize`, `ctx.pin` (`max_pinned_tokens` quota), `ctx.unpin`,
    `ctx.hint`, §11.1 `eff_prio`, §11.2 `wrr_floor` starvation promotion, `engine/state`
  - `oasp.group.v1` (L1): `group.create`, `group.seal`, `group.status`, `group.cancel`,
    `all`/`quorum`/`race`, late-submit `-32014`, `quorum_unreachable`, `straggler_boost`
  - `oasp.cluster.v1` (L2): `kv/residency` push, `task.pause` / `task.resume`
  - `oasp.ctx.compose.v1-exp` (Experimental): `ctx.compose` with disclosed recomputation
  - Stage 0 Swarm Extensions: `ctx.warm`, `ctx.fork_batch`, `task.submit_batch`
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import ctypes
import ctypes.util
import gzip
import hashlib
import importlib
import json
import math
import os
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
import urllib.parse
import uuid
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Normative OASP-SPEC-1.0-DRAFT §13 JSON-RPC Error Codes
# ---------------------------------------------------------------------------

PROTOCOL_VERSION = "oasp/1.0-draft"
SERVER_NAME = "oasp-vllm-sm120-gateway"
SERVER_VERSION = "1.0.0-draft"

ERR_PARSE_ERROR = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL_ERROR = -32603

ERR_PERMISSION_DENIED = -32003
ERR_CTX_NOT_FOUND = -32010
ERR_TASK_NOT_FOUND = -32011
ERR_GROUP_NOT_FOUND = -32012
ERR_REPLAY_CURSOR_EXPIRED = -32013
ERR_GROUP_CLOSED = -32014
ERR_DEADLINE_UNACHIEVABLE = -32020
ERR_OVERLOADED_SHED = -32021
ERR_CONTEXT_WINDOW_EXCEEDED = -32022
ERR_MODALITY_UNSUPPORTED = -32030
ERR_CONSTRAINT_INVALID = -32031
ERR_PREEMPTED_UNRECOVERABLE = -32040

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_UDS_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB (§3.2)

SUPPORTED_PROFILES: tuple[str, ...] = (
    "oasp.core.v1",
    "oasp.sched.v1",
    "oasp.group.v1",
    "oasp.cluster.v1",
    "oasp.ctx.compose.v1-exp",
)

# Normative §8.2 Workload Class Table
CLASS_ORDER: dict[str, int] = {
    "background": 0,
    "batch": 1,
    "agent": 2,
    "control": 3,
    "interactive": 4,
}
CLASS_DEFAULTS: dict[str, dict[str, Any]] = {
    "interactive": {"priority": 220, "preemptible": False, "cache_write": True},
    "control": {"priority": 190, "preemptible": False, "cache_write": False},
    "agent": {"priority": 140, "preemptible": False, "cache_write": True},
    "batch": {"priority": 80, "preemptible": True, "cache_write": True},
    "background": {"priority": 20, "preemptible": True, "cache_write": False},
}
TERMINAL_TASK_STATES = frozenset({"completed", "cancelled", "deadline_missed", "failed"})
SUPPORTED_MODALITIES = ("llm",)


class OaspError(Exception):
    def __init__(self, code: int, message: str, data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            out["data"] = self.data
        return out


def now_ms() -> int:
    return int(time.time() * 1000)


def set_tcp_nodelay(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None:
        try:
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass


def resolve_uds_peer_principal(writer: asyncio.StreamWriter) -> str:
    """Resolve same-host UDS peer UID via Linux `SO_PEERCRED` -> `unix:uid:<uid>` (§4.1.1)."""
    sock = writer.get_extra_info("socket")
    if sock is not None and sock.family == socket.AF_UNIX:
        try:
            so_peercred = getattr(socket, "SO_PEERCRED", 17)
            cred = sock.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i"))
            _pid, uid, _gid = struct.unpack("3i", cred)
            return f"unix:uid:{int(uid)}"
        except OSError:
            pass
    return f"unix:uid:{os.getuid()}"


def normalize_items_to_messages(items: Any) -> list[dict[str, Any]]:
    """Convert OASP `items` / `delta` / `messages` into normalized chat message dicts."""
    if not items:
        return []
    if not isinstance(items, list):
        raise OaspError(ERR_INVALID_PARAMS, "items/messages/delta must be a list")
    out: list[dict[str, Any]] = []
    for it in items:
        if isinstance(it, dict):
            if "role" in it:
                out.append(dict(it))
            elif it.get("type") == "function_call_output":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(it.get("call_id") or ""),
                        "content": str(it.get("output") or ""),
                    }
                )
            elif it.get("type") == "reasoning":
                # §13.1.3: preserve interleaved reasoning continuity in KV prefix
                out.append(dict(it))
            else:
                out.append({"role": "user", "content": json.dumps(it, ensure_ascii=False)})
        elif isinstance(it, str):
            out.append({"role": "user", "content": it})
        else:
            out.append({"role": "user", "content": str(it)})
    return out


def estimate_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Fast character-based token estimate (~4 chars/token) used when upstream /tokenize isn't called."""
    chars = 0
    for m in messages:
        chars += 16
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    chars += len(str(part.get("text", "")))
                else:
                    chars += len(str(part))
        elif c is not None:
            chars += len(str(c))
    if tools:
        chars += len(json.dumps(tools, ensure_ascii=False))
    return max(1, (chars + 3) // 4)


def bpe_safe_trim_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """OASP §7.1 boundary-safe warm-up trim for text messages.

    Trims a single trailing partial word/byte boundary token from the last message
    when eager-warming a non-terminated text suffix so a subsequent child fork
    cannot suffer a BPE merge mismatch across the warm boundary.
    """
    if not messages:
        return [], 0
    trimmed = [dict(m) for m in messages]
    last = trimmed[-1]
    content = last.get("content")
    if isinstance(content, str) and len(content) > 4 and not content.endswith(("\n", " ", "\t")):
        last["content"] = content[:-1]
        return trimmed, 1
    return trimmed, 0


# ---------------------------------------------------------------------------
# Multi-Codec Compression Engine (zstd + optional CDict/DDict, br, gzip, identity)
# ---------------------------------------------------------------------------


class _CtypesLibZstd:
    """Zero-dependency, C-speed in-process Zstd wrapper over system `libzstd.so.1`.

    Supports both standard framing AND dictionary-accelerated compression
    (`ZSTD_createCDict` / `ZSTD_createDDict`) with automatic frame dict-ID
    detection on decompression for seamless mixed-client interop.
    """

    CONTENTSIZE_UNKNOWN = (1 << 64) - 1
    CONTENTSIZE_ERROR = (1 << 64) - 2

    def __init__(self, lib_path: str) -> None:
        self.lib_path = lib_path
        lib = ctypes.CDLL(lib_path)
        self._lib = lib
        self._lock = threading.Lock()

        lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        lib.ZSTD_compressBound.restype = ctypes.c_size_t

        lib.ZSTD_compress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.ZSTD_compress.restype = ctypes.c_size_t

        lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_getFrameContentSize.restype = ctypes.c_uint64

        lib.ZSTD_decompress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.ZSTD_decompress.restype = ctypes.c_size_t

        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint

        lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
        lib.ZSTD_getErrorName.restype = ctypes.c_char_p

        # Streaming decompressor fallback for unknown-content-size zstd frames
        class _InBuffer(ctypes.Structure):
            _fields_ = [
                ("src", ctypes.c_void_p),
                ("size", ctypes.c_size_t),
                ("pos", ctypes.c_size_t),
            ]

        class _OutBuffer(ctypes.Structure):
            _fields_ = [
                ("dst", ctypes.c_void_p),
                ("size", ctypes.c_size_t),
                ("pos", ctypes.c_size_t),
            ]

        self._InBuffer = _InBuffer
        self._OutBuffer = _OutBuffer
        lib.ZSTD_createDStream.argtypes = []
        lib.ZSTD_createDStream.restype = ctypes.c_void_p
        lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDStream.restype = ctypes.c_size_t
        lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_initDStream.restype = ctypes.c_size_t
        lib.ZSTD_decompressStream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_OutBuffer),
            ctypes.POINTER(_InBuffer),
        ]
        lib.ZSTD_decompressStream.restype = ctypes.c_size_t

        # Dictionary APIs (`ZSTD_createCDict` / `ZSTD_createDDict`)
        self._has_dict_api = all(
            hasattr(lib, fn)
            for fn in (
                "ZSTD_createCCtx",
                "ZSTD_freeCCtx",
                "ZSTD_createDCtx",
                "ZSTD_freeDCtx",
                "ZSTD_createCDict",
                "ZSTD_freeCDict",
                "ZSTD_createDDict",
                "ZSTD_freeDDict",
                "ZSTD_compress_usingCDict",
                "ZSTD_decompress_usingDDict",
                "ZSTD_getDictID_fromFrame",
            )
        )
        self._cctx: Any = None
        self._dctx: Any = None
        self._cdict: Any = None
        self._ddict: Any = None
        self.dict_id: int = 0
        self.dict_bytes_len: int = 0
        self._dict_level: int = 3

        if self._has_dict_api:
            lib.ZSTD_createCCtx.argtypes = []
            lib.ZSTD_createCCtx.restype = ctypes.c_void_p
            lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
            lib.ZSTD_freeCCtx.restype = ctypes.c_size_t

            lib.ZSTD_createDCtx.argtypes = []
            lib.ZSTD_createDCtx.restype = ctypes.c_void_p
            lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
            lib.ZSTD_freeDCtx.restype = ctypes.c_size_t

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

            lib.ZSTD_getDictID_fromFrame.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.ZSTD_getDictID_fromFrame.restype = ctypes.c_uint

            if hasattr(lib, "ZSTD_getDictID_fromDDict"):
                lib.ZSTD_getDictID_fromDDict.argtypes = [ctypes.c_void_p]
                lib.ZSTD_getDictID_fromDDict.restype = ctypes.c_uint

    def _check(self, code: int) -> int:
        if self._lib.ZSTD_isError(code):
            msg = self._lib.ZSTD_getErrorName(code)
            raise RuntimeError(f"libzstd error: {msg.decode('utf-8', errors='replace')}")
        return code

    def load_dict(self, dict_bytes: bytes, level: int = 3) -> int:
        """Load a trained Zstd dictionary into native `CDict` and `DDict`."""
        if not self._has_dict_api:
            raise RuntimeError("libzstd on this host does not expose CDict/DDict symbols")
        with self._lock:
            self._free_dict_locked()
            if not self._cctx:
                self._cctx = self._lib.ZSTD_createCCtx()
            if not self._dctx:
                self._dctx = self._lib.ZSTD_createDCtx()
            self._cdict = self._lib.ZSTD_createCDict(dict_bytes, len(dict_bytes), int(level))
            self._ddict = self._lib.ZSTD_createDDict(dict_bytes, len(dict_bytes))
            if not self._cdict or not self._ddict:
                self._free_dict_locked()
                raise RuntimeError("ZSTD_createCDict/ZSTD_createDDict failed")
            self._dict_level = int(level)
            self.dict_bytes_len = len(dict_bytes)
            if hasattr(self._lib, "ZSTD_getDictID_fromDDict"):
                self.dict_id = int(self._lib.ZSTD_getDictID_fromDDict(self._ddict))
            else:
                self.dict_id = 1
            return self.dict_id

    def _free_dict_locked(self) -> None:
        if self._cdict:
            self._lib.ZSTD_freeCDict(self._cdict)
            self._cdict = None
        if self._ddict:
            self._lib.ZSTD_freeDDict(self._ddict)
            self._ddict = None
        self.dict_id = 0
        self.dict_bytes_len = 0

    def __del__(self) -> None:
        try:
            self._free_dict_locked()
            if self._cctx:
                self._lib.ZSTD_freeCCtx(self._cctx)
                self._cctx = None
            if self._dctx:
                self._lib.ZSTD_freeDCtx(self._dctx)
                self._dctx = None
        except Exception:
            pass

    def compress(self, data: bytes, level: int = 3, *, use_dict: bool = True) -> bytes:
        src_len = len(data)
        bound = int(self._lib.ZSTD_compressBound(src_len))
        dst = ctypes.create_string_buffer(bound)
        if use_dict and self._cdict and self._cctx:
            with self._lock:
                written = self._check(
                    int(
                        self._lib.ZSTD_compress_usingCDict(
                            self._cctx, dst, bound, data, src_len, self._cdict
                        )
                    )
                )
            return dst.raw[:written]
        written = self._check(
            int(self._lib.ZSTD_compress(dst, bound, data, src_len, int(level)))
        )
        return dst.raw[:written]

    def decompress(self, data: bytes) -> bytes:
        src_len = len(data)
        if src_len == 0:
            return b""
        frame_dict_id = (
            int(self._lib.ZSTD_getDictID_fromFrame(data, src_len))
            if self._has_dict_api
            else 0
        )
        fcs = int(self._lib.ZSTD_getFrameContentSize(data, src_len))
        if fcs == self.CONTENTSIZE_ERROR:
            raise RuntimeError("libzstd: invalid frame content size")
        if fcs != self.CONTENTSIZE_UNKNOWN and fcs <= 512 * 1024 * 1024:
            dst = ctypes.create_string_buffer(max(1, fcs))
            if frame_dict_id != 0 and self._ddict and self._dctx:
                with self._lock:
                    written = self._check(
                        int(
                            self._lib.ZSTD_decompress_usingDDict(
                                self._dctx, dst, max(1, fcs), data, src_len, self._ddict
                            )
                        )
                    )
            elif self._ddict and self._dctx and self.dict_id == 0:
                # Raw-content dictionary (dict_id == 0): try plain first, fall back to DDict
                rc = int(self._lib.ZSTD_decompress(dst, max(1, fcs), data, src_len))
                if self._lib.ZSTD_isError(rc):
                    with self._lock:
                        written = self._check(
                            int(
                                self._lib.ZSTD_decompress_usingDDict(
                                    self._dctx, dst, max(1, fcs), data, src_len, self._ddict
                                )
                            )
                        )
                else:
                    written = rc
            else:
                written = self._check(
                    int(self._lib.ZSTD_decompress(dst, max(1, fcs), data, src_len))
                )
            return dst.raw[:written]

        # Streaming decode fallback for unknown frame content size
        dstream = self._lib.ZSTD_createDStream()
        if not dstream:
            raise RuntimeError("libzstd: ZSTD_createDStream failed")
        try:
            self._check(int(self._lib.ZSTD_initDStream(dstream)))
            src_buf = ctypes.create_string_buffer(data, src_len)
            in_b = self._InBuffer(ctypes.addressof(src_buf), src_len, 0)
            out_chunk_sz = 131072
            out_raw = ctypes.create_string_buffer(out_chunk_sz)
            chunks: list[bytes] = []
            while in_b.pos < in_b.size:
                out_b = self._OutBuffer(ctypes.addressof(out_raw), out_chunk_sz, 0)
                ret = self._check(
                    int(
                        self._lib.ZSTD_decompressStream(
                            dstream, ctypes.byref(out_b), ctypes.byref(in_b)
                        )
                    )
                )
                if out_b.pos > 0:
                    chunks.append(out_raw.raw[: out_b.pos])
                if ret == 0 and in_b.pos >= in_b.size:
                    break
            return b"".join(chunks)
        finally:
            self._lib.ZSTD_freeDStream(dstream)


class CodecEngine:
    """Auto-detecting multi-codec wire compressor (`zstd`, `zstd+dict`, `br`, `gzip`, `identity`)."""

    def __init__(
        self,
        zstd_level: int = 3,
        gzip_level: int = 5,
        br_quality: int = 4,
        *,
        zstd_dict_path: str | None = None,
    ) -> None:
        self.zstd_level = int(zstd_level)
        self.gzip_level = int(gzip_level)
        self.br_quality = int(br_quality)

        self.zstd_backend: str = "none"
        self._zstd_ctypes: _CtypesLibZstd | None = None
        self._zstd_comp: Any = None
        self._zstd_decomp: Any = None
        self.br_backend: str = "none"
        self._br_mod: Any = None

        self.zstd_dict_loaded: bool = False
        self.zstd_dict_id: int = 0
        self.zstd_dict_bytes: int = 0

        self._detect_zstd(prefer_ctypes=bool(zstd_dict_path))
        self._detect_brotli()

        if zstd_dict_path:
            self.load_zstd_dict(zstd_dict_path)

        self.available_codecs: list[str] = []
        if self.zstd_backend != "none":
            self.available_codecs.append("zstd")
        if self.br_backend != "none":
            self.available_codecs.append("br")
        self.available_codecs.extend(["gzip", "identity"])

    def _try_ctypes_zstd(self) -> bool:
        lib_name = ctypes.util.find_library("zstd")
        for candidate in ([lib_name] if lib_name else []) + ["libzstd.so.1", "libzstd.so"]:
            try:
                wrapper = _CtypesLibZstd(candidate)
                assert wrapper.decompress(wrapper.compress(b"oasp-zstd-check", 3)) == b"oasp-zstd-check"
                self._zstd_ctypes = wrapper
                self._zstd_comp = wrapper.compress
                self._zstd_decomp = wrapper.decompress
                self.zstd_backend = f"ctypes:{candidate}"
                return True
            except Exception:
                continue
        return False

    def _detect_zstd(self, *, prefer_ctypes: bool = False) -> None:
        if prefer_ctypes and self._try_ctypes_zstd():
            return

        # 1. Python 3.14 stdlib PEP 784 `compression.zstd`
        try:
            mod = importlib.import_module("compression.zstd")
            self._zstd_comp = lambda b, lvl=self.zstd_level, **kw: mod.compress(b, level=lvl)
            self._zstd_decomp = mod.decompress
            self.zstd_backend = "stdlib:compression.zstd"
            return
        except Exception:
            pass

        # 2. `zstandard` wheel
        try:
            mod = importlib.import_module("zstandard")
            self._zstd_comp = lambda b, lvl=self.zstd_level, **kw: mod.ZstdCompressor(level=lvl).compress(b)
            self._zstd_decomp = lambda b: mod.ZstdDecompressor().decompress(b)
            self.zstd_backend = "pip:zstandard"
            return
        except Exception:
            pass

        # 3. System shared library `libzstd.so.1` via ctypes (in-process C-speed!)
        if self._try_ctypes_zstd():
            return

        # 4. `/usr/bin/zstd` CLI fallback
        zstd_bin = shutil.which("zstd")
        if zstd_bin:
            self._zstd_comp = lambda b, lvl=self.zstd_level, zb=zstd_bin, **kw: subprocess.run(
                [zb, f"-{int(lvl)}", "-q", "-c"],
                input=b,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            ).stdout
            self._zstd_decomp = lambda b, zb=zstd_bin: subprocess.run(
                [zb, "-d", "-q", "-c"],
                input=b,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            ).stdout
            self.zstd_backend = f"cli:{zstd_bin}"

    def load_zstd_dict(self, path_or_bytes: str | bytes) -> int:
        """Load a Zstd dictionary file or bytes into `ZSTD_createCDict` / `ZSTD_createDDict`."""
        raw = (
            path_or_bytes
            if isinstance(path_or_bytes, (bytes, bytearray))
            else open(path_or_bytes, "rb").read()
        )
        if self._zstd_ctypes is None:
            if not self._try_ctypes_zstd():
                raise RuntimeError("zstd-dict requires libzstd.so.1 via ctypes")
        assert self._zstd_ctypes is not None
        dict_id = self._zstd_ctypes.load_dict(bytes(raw), level=self.zstd_level)
        self.zstd_dict_loaded = True
        self.zstd_dict_id = dict_id
        self.zstd_dict_bytes = len(raw)
        return dict_id

    def _detect_brotli(self) -> None:
        for mod_name in ("brotli", "brotlicffi"):
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, "compress") and hasattr(mod, "decompress"):
                    self._br_mod = mod
                    self.br_backend = f"pip:{mod_name}"
                    return
            except Exception:
                continue

    def supports(self, codec: str) -> bool:
        c = codec.strip().lower()
        if c == "x-gzip":
            c = "gzip"
        return c in self.available_codecs

    def compress(
        self,
        data: bytes,
        codec: str,
        *,
        level: int | None = None,
        use_dict: bool = True,
    ) -> bytes:
        c = codec.strip().lower()
        if c in ("", "identity", "none"):
            return data
        if c in ("gzip", "x-gzip"):
            return gzip.compress(
                data, compresslevel=self.gzip_level if level is None else int(level)
            )
        if c == "zstd":
            if self._zstd_comp is None:
                raise OaspError(ERR_INVALID_PARAMS, "zstd codec is unavailable on this host")
            lvl = self.zstd_level if level is None else int(level)
            if self._zstd_ctypes is not None:
                return self._zstd_ctypes.compress(data, lvl, use_dict=use_dict)
            return self._zstd_comp(data, lvl)
        if c == "br":
            if self._br_mod is None:
                raise OaspError(ERR_INVALID_PARAMS, "brotli codec is unavailable on this host")
            q = self.br_quality if level is None else int(level)
            return self._br_mod.compress(data, quality=q)
        raise OaspError(ERR_INVALID_PARAMS, f"unsupported compression codec: {codec!r}")

    def decompress(self, data: bytes, encoding: str) -> bytes:
        if not encoding:
            return data
        parts = [p.strip().lower() for p in encoding.split(",") if p.strip()]
        out = data
        for enc in reversed(parts):
            if enc in ("identity", "none"):
                continue
            elif enc in ("gzip", "x-gzip"):
                out = gzip.decompress(out)
            elif enc == "deflate":
                out = zlib.decompress(out)
            elif enc == "zstd":
                if self._zstd_decomp is None:
                    raise OaspError(ERR_INVALID_PARAMS, "zstd codec is unavailable on this host")
                out = self._zstd_decomp(out)
            elif enc == "br":
                if self._br_mod is None:
                    raise OaspError(ERR_INVALID_PARAMS, "brotli codec is unavailable on this host")
                out = self._br_mod.decompress(out)
            else:
                raise OaspError(ERR_INVALID_PARAMS, f"unsupported Content-Encoding: {enc!r}")
        return out

    def negotiate_accept_encoding(self, header: str) -> str:
        if not header:
            return "identity"
        priority = {"zstd": 3, "br": 2, "gzip": 1, "x-gzip": 1, "identity": 0}
        candidates: list[tuple[float, int, str]] = []
        for item in header.split(","):
            item = item.strip()
            if not item:
                continue
            segs = [s.strip() for s in item.split(";")]
            enc = segs[0].lower()
            q = 1.0
            for seg in segs[1:]:
                if seg.startswith("q="):
                    try:
                        q = float(seg[2:])
                    except ValueError:
                        q = 0.0
            if q <= 0.0:
                continue
            if enc == "x-gzip":
                enc = "gzip"
            if enc == "*":
                for avail in self.available_codecs:
                    if avail != "identity":
                        candidates.append((q, priority.get(avail, 0), avail))
            elif self.supports(enc):
                candidates.append((q, priority.get(enc, 0), enc))
        if not candidates:
            return "identity"
        candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return candidates[0][2]


DEFAULT_CODEC_ENGINE = CodecEngine()


# ---------------------------------------------------------------------------
# Persistent HTTP/1.1 Keep-Alive Client Pool (for low-latency upstream vLLM)
# ---------------------------------------------------------------------------


async def read_http_message(
    reader: asyncio.StreamReader, *, is_response: bool, timeout: float = 600.0
) -> tuple[str, dict[str, str], bytes, int]:
    """Read an HTTP/1.1 request or response and return `(start_line, headers_lower, body, wire_bytes)`."""
    start_raw = await asyncio.wait_for(reader.readline(), timeout=timeout)
    if not start_raw:
        return "", {}, b"", 0
    wire_bytes = len(start_raw)
    start_line = start_raw.decode("latin-1").rstrip("\r\n")

    headers: dict[str, str] = {}
    while True:
        hline = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not hline:
            break
        wire_bytes += len(hline)
        if hline in (b"\r\n", b"\n"):
            break
        dec = hline.decode("latin-1").rstrip("\r\n")
        if ":" in dec:
            k, v = dec.split(":", 1)
            k_low = k.strip().lower()
            if k_low in headers:
                headers[k_low] = f"{headers[k_low]}, {v.strip()}"
            else:
                headers[k_low] = v.strip()

    te = headers.get("transfer-encoding", "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        while True:
            sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            wire_bytes += len(sz_line)
            sz_str = sz_line.decode("latin-1").strip().split(";", 1)[0]
            if not sz_str:
                break
            chunk_sz = int(sz_str, 16)
            if chunk_sz == 0:
                while True:
                    tr = await asyncio.wait_for(reader.readline(), timeout=timeout)
                    wire_bytes += len(tr)
                    if not tr or tr in (b"\r\n", b"\n"):
                        break
                break
            data = await asyncio.wait_for(reader.readexactly(chunk_sz), timeout=timeout)
            wire_bytes += len(data)
            crlf = await asyncio.wait_for(reader.readexactly(2), timeout=timeout)
            wire_bytes += len(crlf)
            chunks.append(data)
        body = b"".join(chunks)
    elif "content-length" in headers:
        clen = max(0, int(headers["content-length"]))
        if clen > 0:
            body = await asyncio.wait_for(reader.readexactly(clen), timeout=timeout)
            wire_bytes += len(body)
        else:
            body = b""
    elif is_response and headers.get("connection", "").lower() == "close":
        body = await asyncio.wait_for(reader.read(), timeout=timeout)
        wire_bytes += len(body)
    else:
        body = b""

    return start_line, headers, body, wire_bytes


class UpstreamHttpPool:
    """Keep-alive HTTP/1.1 connection pool to upstream vLLM server."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        max_connections: int = 256,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        self.scheme = parsed.scheme or "http"
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._sem = asyncio.Semaphore(max(1, max_connections))
        self._idle: deque[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = deque()
        self._max_idle = max_connections

    async def close(self) -> None:
        while self._idle:
            _, w = self._idle.popleft()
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

    def _release(
        self,
        r: asyncio.StreamReader,
        w: asyncio.StreamWriter,
        reusable: bool,
    ) -> None:
        if reusable and not w.is_closing() and len(self._idle) < self._max_idle:
            self._idle.append((r, w))
        else:
            try:
                w.close()
            except Exception:
                pass

    async def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        timeout: float = 600.0,
    ) -> tuple[int, dict[str, str], bytes]:
        full_path = f"{self.base_path}{path}" if not path.startswith(self.base_path) else path
        req_headers = {
            "Host": f"{self.host}:{self.port}",
            "Connection": "keep-alive",
            "Content-Length": str(len(body)),
        }
        if self.api_key:
            req_headers["Authorization"] = f"Bearer {self.api_key}"
        if headers:
            req_headers.update(headers)

        head_lines = [f"{method} {full_path} HTTP/1.1"]
        for k, v in req_headers.items():
            head_lines.append(f"{k}: {v}")
        wire = ("\r\n".join(head_lines) + "\r\n\r\n").encode("latin-1") + body

        async with self._sem:
            last_exc: Exception | None = None
            for attempt in range(2):
                r, w = await self._acquire()
                reusable = False
                try:
                    w.write(wire)
                    await w.drain()
                    status_line, resp_hdrs, resp_body, _ = await read_http_message(
                        r, is_response=True, timeout=timeout
                    )
                    if not status_line:
                        raise ConnectionResetError("upstream closed connection")
                    parts = status_line.split(" ", 2)
                    status = int(parts[1]) if len(parts) >= 2 else 500
                    conn_hdr = resp_hdrs.get("connection", "").lower()
                    reusable = conn_hdr != "close"
                    self._release(r, w, reusable)
                    return status, resp_hdrs, resp_body
                except Exception as exc:
                    self._release(r, w, False)
                    last_exc = exc
                    if attempt == 0:
                        continue
            assert last_exc is not None
            raise last_exc

    async def request_stream_sse(
        self,
        method: str,
        path: str,
        *,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        timeout: float = 600.0,
        on_sse_obj: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[int, dict[str, str], bytes, bool]:
        """Execute an HTTP/1.1 request expecting `text/event-stream` SSE chunks.

        If upstream replies with non-SSE (e.g. `application/json` or HTTP error),
        cleanly reads the full body and returns `(status, hdrs, body, False)`.
        When upstream replies with `text/event-stream`, parses every `data: {...}`
        line in real time and invokes `on_sse_obj(obj)` immediately!
        """
        full_path = f"{self.base_path}{path}" if not path.startswith(self.base_path) else path
        req_headers = {
            "Host": f"{self.host}:{self.port}",
            "Connection": "keep-alive",
            "Accept": "text/event-stream, application/json",
            "Content-Length": str(len(body)),
        }
        if self.api_key:
            req_headers["Authorization"] = f"Bearer {self.api_key}"
        if headers:
            req_headers.update(headers)

        head_lines = [f"{method} {full_path} HTTP/1.1"]
        for k, v in req_headers.items():
            head_lines.append(f"{k}: {v}")
        wire = ("\r\n".join(head_lines) + "\r\n\r\n").encode("latin-1") + body

        async def _read_headers(reader: asyncio.StreamReader) -> tuple[int, dict[str, str]]:
            start_raw = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not start_raw:
                raise ConnectionResetError("upstream closed connection")
            start_line = start_raw.decode("latin-1").rstrip("\r\n")
            parts = start_line.split(" ", 2)
            st = int(parts[1]) if len(parts) >= 2 else 500
            hdrs: dict[str, str] = {}
            while True:
                hline = await asyncio.wait_for(reader.readline(), timeout=timeout)
                if not hline or hline in (b"\r\n", b"\n"):
                    break
                dec = hline.decode("latin-1").rstrip("\r\n")
                if ":" in dec:
                    k, v = dec.split(":", 1)
                    kl = k.strip().lower()
                    hdrs[kl] = f"{hdrs[kl]}, {v.strip()}" if kl in hdrs else v.strip()
            return st, hdrs

        async def _read_full_body(reader: asyncio.StreamReader, hdrs: dict[str, str]) -> bytes:
            te = hdrs.get("transfer-encoding", "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                while True:
                    sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
                    sz_str = sz_line.decode("latin-1").strip().split(";", 1)[0]
                    if not sz_str:
                        break
                    csz = int(sz_str, 16)
                    if csz == 0:
                        while True:
                            tr = await asyncio.wait_for(reader.readline(), timeout=timeout)
                            if not tr or tr in (b"\r\n", b"\n"):
                                break
                        break
                    chunks.append(await asyncio.wait_for(reader.readexactly(csz), timeout=timeout))
                    await asyncio.wait_for(reader.readexactly(2), timeout=timeout)
                return b"".join(chunks)
            if "content-length" in hdrs:
                clen = max(0, int(hdrs["content-length"]))
                return await asyncio.wait_for(reader.readexactly(clen), timeout=timeout) if clen else b""
            return await asyncio.wait_for(reader.read(), timeout=timeout)

        def _process_sse_buffer(buf: bytearray) -> bool:
            done_seen = False
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line = bytes(buf[:nl]).rstrip(b"\r").decode("utf-8", errors="replace").strip()
                del buf[: nl + 1]
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    payload_s = line[5:].strip()
                    if payload_s == "[DONE]":
                        done_seen = True
                        continue
                    if payload_s and on_sse_obj is not None:
                        try:
                            obj = json.loads(payload_s)
                            if isinstance(obj, dict):
                                on_sse_obj(obj)
                        except json.JSONDecodeError:
                            pass
            return done_seen

        async with self._sem:
            last_exc: Exception | None = None
            for attempt in range(2):
                r, w = await self._acquire()
                reusable = False
                any_emitted = False
                try:
                    w.write(wire)
                    await w.drain()
                    status, resp_hdrs = await _read_headers(r)
                    ctype = resp_hdrs.get("content-type", "").lower()
                    conn_hdr = resp_hdrs.get("connection", "").lower()
                    if status != 200 or "text/event-stream" not in ctype:
                        resp_body = await _read_full_body(r, resp_hdrs)
                        reusable = conn_hdr != "close" and (
                            "chunked" in resp_hdrs.get("transfer-encoding", "").lower()
                            or "content-length" in resp_hdrs
                        )
                        self._release(r, w, reusable)
                        return status, resp_hdrs, resp_body, False

                    sse_buf = bytearray()
                    te = resp_hdrs.get("transfer-encoding", "").lower()
                    if "chunked" in te:
                        while True:
                            sz_line = await asyncio.wait_for(r.readline(), timeout=timeout)
                            sz_str = sz_line.decode("latin-1").strip().split(";", 1)[0]
                            if not sz_str:
                                break
                            csz = int(sz_str, 16)
                            if csz == 0:
                                while True:
                                    tr = await asyncio.wait_for(r.readline(), timeout=timeout)
                                    if not tr or tr in (b"\r\n", b"\n"):
                                        break
                                break
                            data = await asyncio.wait_for(r.readexactly(csz), timeout=timeout)
                            await asyncio.wait_for(r.readexactly(2), timeout=timeout)
                            sse_buf.extend(data)
                            any_emitted = True
                            _process_sse_buffer(sse_buf)
                        reusable = conn_hdr != "close"
                    elif "content-length" in resp_hdrs:
                        rem = max(0, int(resp_hdrs["content-length"]))
                        while rem > 0:
                            chunk = await asyncio.wait_for(r.read(min(rem, 16384)), timeout=timeout)
                            if not chunk:
                                break
                            rem -= len(chunk)
                            sse_buf.extend(chunk)
                            any_emitted = True
                            _process_sse_buffer(sse_buf)
                        reusable = rem == 0 and conn_hdr != "close"
                    else:
                        while True:
                            chunk = await asyncio.wait_for(r.read(16384), timeout=timeout)
                            if not chunk:
                                break
                            sse_buf.extend(chunk)
                            any_emitted = True
                            if _process_sse_buffer(sse_buf):
                                break
                        reusable = False
                    if sse_buf:
                        sse_buf.extend(b"\n")
                        _process_sse_buffer(sse_buf)
                    self._release(r, w, reusable)
                    return status, resp_hdrs, b"", True
                except Exception as exc:
                    self._release(r, w, False)
                    last_exc = exc
                    if attempt == 0 and not any_emitted:
                        continue
                    raise
            assert last_exc is not None
            raise last_exc


# ---------------------------------------------------------------------------
# Security Principals, Connections, Contexts, Tasks & Groups
# ---------------------------------------------------------------------------


@dataclass
class PrincipalCeiling:
    max_class: str = "interactive"
    max_priority: int = 255
    max_pinned_tokens: int = 10_000_000
    max_concurrent_tasks: int = 1024
    ceiling_policy: str = "clamp"  # "clamp" | "reject"
    is_admin: bool = False


class OaspConnection:
    """Active client connection (UDS NDJSON, WS Text/Binary-Zstd, or transient HTTP)."""

    def __init__(
        self,
        *,
        transport: str,
        principal_id: str,
        writer: asyncio.StreamWriter | None = None,
        codecs: CodecEngine | None = None,
        telemetry: "GatewayTelemetry | None" = None,
        require_hello: bool = False,
        prefer_zstd_bin: bool = False,
        use_zstd_dict: bool = False,
    ) -> None:
        self.conn_id = f"conn_{uuid.uuid4().hex[:10]}"
        self.transport = transport  # "uds" | "ws" | "http"
        self.principal_id = principal_id
        self.writer = writer
        self.codecs = codecs
        self.telemetry = telemetry
        self.require_hello = require_hello
        self.hello_done = not require_hello
        self.prefer_zstd_bin = prefer_zstd_bin
        self.use_zstd_dict = use_zstd_dict
        self.accepted_profiles: list[str] = list(SUPPORTED_PROFILES)
        self.engine_state_interval_ms: int = 0
        self.kv_residency_push: bool = False
        self.closed: bool = False
        self._telemetry_task: asyncio.Task[Any] | None = None

    def send_obj(self, obj: Any, *, prefer_zstd: bool | None = None) -> None:
        """Synchronously enqueue an outbound JSON-RPC message in strict FIFO wire order.

        No `await` here: guarantees atomic replay-to-live handoff ordering (§6.3)
        AND sub-100 µs UDS control-plane round-trips!
        """
        if self.closed or self.writer is None or self.writer.is_closing():
            self.closed = True
            return
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if self.transport == "uds":
            wire = raw + b"\n"
            if self.telemetry is not None:
                self.telemetry.raw_resp_bytes += len(raw)
                self.telemetry.wire_resp_bytes += len(wire)
            self.writer.write(wire)
            return

        if self.transport == "ws":
            use_z = self.prefer_zstd_bin if prefer_zstd is None else bool(prefer_zstd)
            if use_z and self.codecs is not None and self.codecs.supports("zstd"):
                wire = self.codecs.compress(raw, "zstd", use_dict=self.use_zstd_dict)
                frame = OaspSwarmGateway._ws_encode_frame(0x02, wire)
            else:
                wire = raw
                frame = OaspSwarmGateway._ws_encode_frame(0x01, wire)
            if self.telemetry is not None:
                self.telemetry.raw_resp_bytes += len(raw)
                self.telemetry.wire_resp_bytes += len(wire)
            self.writer.write(frame)

    def stop_telemetry(self) -> None:
        if self._telemetry_task is not None and not self._telemetry_task.done():
            self._telemetry_task.cancel()
            self._telemetry_task = None


@dataclass
class ContextRecord:
    ctx_id: str
    parent_ctx_id: str | None
    owner_principal_id: str
    model: str
    delta_messages: tuple[dict[str, Any], ...]
    acl_share_with: set[str] = field(default_factory=set)
    tools: list[dict[str, Any]] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    cache_salt: str = ""
    depth: int = 0
    created_at_ms: int = field(default_factory=now_ms)
    estimated_tokens: int = 0
    cached_tokens: int = 0
    tier: str = "l1"
    replica_id: str = "vllm-sm120-0"
    warmed: bool = False
    pinned: bool = False
    pin_mode: str = "none"
    pinned_until_ms: int = 0
    prefix_hash: str = ""
    semantic_boundaries: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    children: set[str] = field(default_factory=set)
    turns: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GroupRecord:
    group_id: str
    owner_principal_id: str
    policy_raw: Any  # "all" | "race" | {"quorum": k}
    policy: str  # "all" | "race" | "quorum"
    quorum_k: int | None
    expected_members: int | None = None
    shared_ctx_id: str | None = None
    straggler_boost: bool = False
    max_concurrency: int | None = None
    deadline_ms: int | None = None
    default_schedule: dict[str, Any] | None = None
    cancel_on_fail: bool = True
    acl_share_with: set[str] = field(default_factory=set)
    created_at_ms: int = field(default_factory=now_ms)
    sealed: bool = False
    state: str = "open"  # "open" | "satisfied" | "cancelled" | "failed"
    task_ids: list[str] = field(default_factory=list)
    completed_task_ids: list[str] = field(default_factory=list)
    failed_task_ids: list[str] = field(default_factory=list)
    cancelled_task_ids: list[str] = field(default_factory=list)
    winner_task_ids: list[str] = field(default_factory=list)
    straggler_promoted_ids: set[str] = field(default_factory=set)
    subscribers: dict[str, OaspConnection] = field(default_factory=dict)

    @property
    def winner_task_id(self) -> str | None:
        return self.winner_task_ids[0] if self.winner_task_ids else None


@dataclass
class TaskRecord:
    task_id: str
    owner_principal_id: str
    ctx_id: str | None
    group_id: str | None
    model: str
    modality: str = "llm"
    delta_messages: list[dict[str, Any]] = field(default_factory=list)
    prefix_ctx_id: str | None = None
    suffix_messages: list[dict[str, Any]] | None = None
    full_messages: list[dict[str, Any]] | None = None
    parent_ctx_id: str | None = None
    tools: list[dict[str, Any]] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    cache_salt: str = ""
    acl_share_with: set[str] = field(default_factory=set)
    effective_class: str = "agent"
    effective_priority: int = 140
    preemptible: bool = False
    clamped: bool = False
    preemption_mode: str = "pause_in_slot"
    ttft_deadline_ms: int | None = None
    completion_deadline_ms: int | None = None
    deadline_policy: str = "best_effort"
    cache_read: bool = True
    cache_write: bool = True
    cache_pin_ttl_ms: int | None = None
    cache_on_complete: str = "keep"
    max_output_tokens: int = 128
    temperature: float = 0.0
    extra_params: dict[str, Any] | None = None
    append_to_ctx: bool = True
    estimated_prompt_tokens: int = 16
    uncached_tokens: int = 16
    test_delay_ms: float = 0.0
    test_fail: bool = False
    test_chunks: int = 1
    test_chunk_delay_ms: float = 0.0
    received_mono: float = field(default_factory=time.monotonic)
    created_at_ms: int = field(default_factory=now_ms)
    finished_at_ms: int = 0
    state: str = "queued"
    paused: bool = False
    straggler_boosted: bool = False
    replica_id: str = "vllm-sm120-0"
    upstream_req_id: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    asyncio_task: asyncio.Task[Any] | None = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=2048))
    latest_seq: int = 0
    subscribers: dict[str, tuple[OaspConnection, int]] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_TASK_STATES

    def effective_schedule_dict(self) -> dict[str, Any]:
        return {
            "class": self.effective_class,
            "priority": self.effective_priority,
            "preemptible": self.preemptible,
            "clamped": self.clamped,
        }


# ---------------------------------------------------------------------------
# Telemetry Counters
# ---------------------------------------------------------------------------


@dataclass
class GatewayTelemetry:
    raw_req_bytes: int = 0
    wire_req_bytes: int = 0
    raw_resp_bytes: int = 0
    wire_resp_bytes: int = 0
    rpc_calls_total: int = 0
    openai_proxy_calls_total: int = 0
    ws_sessions_total: int = 0
    uds_sessions_total: int = 0
    fork_batches: int = 0
    total_forked_children: int = 0
    tasks_submitted_total: int = 0
    tasks_cancelled_total: int = 0
    preemptions_total: int = 0
    deadlines_dropped_total: int = 0
    starvation_promotions_total: int = 0

    def reset(self) -> None:
        self.raw_req_bytes = 0
        self.wire_req_bytes = 0
        self.raw_resp_bytes = 0
        self.wire_resp_bytes = 0
        self.rpc_calls_total = 0
        self.openai_proxy_calls_total = 0
        self.fork_batches = 0
        self.total_forked_children = 0
        self.tasks_submitted_total = 0
        self.tasks_cancelled_total = 0


# ---------------------------------------------------------------------------
# Normative OASP-SPEC-1.0-DRAFT Swarm Gateway
# ---------------------------------------------------------------------------


class OaspSwarmGateway:
    """Normative OASP 1.0-draft Full-Conformance Gateway + Multi-Codec Swarm Engine."""

    def __init__(
        self,
        upstream_url: str,
        *,
        host: str = "127.0.0.1",
        port: int = 18080,
        uds_path: str | None = None,
        api_key: str = "",
        default_model: str = "deepseek-v4.1-flash",
        replica_id: str = "vllm-sm120-0",
        context_window: int = 1_048_576,
        max_slots: int = 64,
        starvation_ms: int = 10_000,
        replay_capacity_events: int = 2048,
        replay_ttl_ms: int = 300_000,
        idempotency_ttl_ms: int = 900_000,
        zstd_level: int = 3,
        zstd_dict_path: str | None = None,
        max_upstream_concurrency: int = 256,
        stream_upstream: bool = True,
        principals_config: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.bound_port = port
        self.uds_path = uds_path
        self.default_model = default_model
        self.replica_id = replica_id
        self.context_window = int(context_window)
        self.max_slots = max(1, int(max_slots))
        self.starvation_ms = max(0, int(starvation_ms))
        self.replay_capacity_events = max(1, int(replay_capacity_events))
        self.replay_ttl_ms = max(1_000, int(replay_ttl_ms))
        self.idempotency_ttl_ms = max(1_000, int(idempotency_ttl_ms))
        self.stream_upstream = bool(stream_upstream)

        self.engine_epoch_id = f"ep_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        self.codecs = CodecEngine(zstd_level=zstd_level, zstd_dict_path=zstd_dict_path)
        _urls = [u.strip() for u in str(upstream_url).split(",") if u.strip()]
        if not _urls:
            _urls = [str(upstream_url)]
        self.upstreams: list[UpstreamHttpPool] = [
            UpstreamHttpPool(u, api_key=api_key, max_connections=max_upstream_concurrency)
            for u in _urls
        ]
        self.upstream = self.upstreams[0]
        self._ctx_island: dict[str, int] = {}
        self._island_rr: int = 0
        self.telemetry = GatewayTelemetry()

        # Principal privilege ceilings & admin roles (§4.3)
        self.principal_ceilings: dict[str, PrincipalCeiling] = {}
        if principals_config:
            for pid, cfg in principals_config.items():
                self.principal_ceilings[pid] = PrincipalCeiling(
                    max_class=str(cfg.get("max_class", "interactive")),
                    max_priority=int(cfg.get("max_priority", 255)),
                    max_pinned_tokens=int(cfg.get("max_pinned_tokens", 10_000_000)),
                    max_concurrent_tasks=int(cfg.get("max_concurrent_tasks", 1024)),
                    ceiling_policy=str(cfg.get("ceiling_policy", "clamp")),
                    is_admin=bool(cfg.get("is_admin", False)),
                )

        # Upstream native capabilities (honestly probed; ZERO soft_keepalive!)
        self.supports_native_pin: bool = False
        self.supports_native_scheduler: bool = False
        self.kv_pin_mode: str = "none"
        self.upstream_models: list[str] = []
        self.upstream_data_origin: str = ""
        self._last_upstream_engine_state: dict[str, Any] | None = None

        # Stateful registries
        self.contexts: dict[str, ContextRecord] = {}
        self.groups: dict[str, GroupRecord] = {}
        self.tasks: dict[str, TaskRecord] = {}
        self.responses_to_ctx: dict[str, str] = {}
        self._active_connections: dict[str, OaspConnection] = {}
        self._idempotency: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}

        # CoW prefix caches
        self._materialized_cache: dict[str, list[dict[str, Any]]] = {}
        self._serialized_prefix_cache: dict[str, bytes] = {}

        # In-gateway L1 scheduler state (§11)
        self._waiting_task_ids: list[str] = []
        self._active_slots: int = 0
        self._last_admission_was_starvation_promo: bool = False
        self._sched_wakeup: asyncio.Event = asyncio.Event()
        self._sched_loop_task: asyncio.Task[Any] | None = None

        self._server: asyncio.Server | None = None
        self._uds_server: asyncio.Server | None = None

    # ------------------------------------------------------------------
    # Principal Resolution, ACLs, & Privilege Ceilings (§4)
    # ------------------------------------------------------------------

    def get_principal_ceiling(self, principal_id: str) -> PrincipalCeiling:
        if principal_id in self.principal_ceilings:
            return self.principal_ceilings[principal_id]
        for pat, ceiling in self.principal_ceilings.items():
            if pat.endswith("*") and principal_id.startswith(pat[:-1]):
                return ceiling
        return PrincipalCeiling()

    def resolve_http_principal(self, headers: dict[str, str]) -> str:
        """Resolve `principal_id` from Bearer token, mTLS SAN, or loopback default (§4.1.2)."""
        auth = headers.get("authorization", "").strip()
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
            if tok:
                return f"token:{tok}"
        mtls_san = headers.get("x-client-cert-san", "").strip()
        if mtls_san:
            return f"mtls:{mtls_san}"
        return "local-default"

    def _assert_acl(
        self,
        principal_id: str,
        owner_principal_id: str,
        acl_share_with: set[str],
    ) -> None:
        if principal_id == owner_principal_id:
            return
        if principal_id in acl_share_with:
            return
        if self.get_principal_ceiling(principal_id).is_admin:
            return
        raise OaspError(
            ERR_PERMISSION_DENIED,
            "permission_denied",
            {"principal_id": principal_id},
        )

    def _can_access(
        self,
        principal_id: str,
        owner_principal_id: str,
        acl_share_with: set[str],
    ) -> bool:
        return (
            principal_id == owner_principal_id
            or principal_id in acl_share_with
            or self.get_principal_ceiling(principal_id).is_admin
        )

    @staticmethod
    def _parse_acl(acl_obj: Any) -> set[str]:
        if not acl_obj:
            return set()
        if not isinstance(acl_obj, dict):
            raise OaspError(ERR_INVALID_PARAMS, "acl must be an object")
        share = acl_obj.get("share_with") or []
        if not isinstance(share, list):
            raise OaspError(ERR_INVALID_PARAMS, "acl.share_with must be an array")
        return {str(s) for s in share if isinstance(s, str) and s}

    def _principal_pinned_tokens(self, principal_id: str, *, exclude_ctx_id: str | None = None) -> int:
        total = 0
        now = now_ms()
        for cid, rec in self.contexts.items():
            if cid == exclude_ctx_id:
                continue
            if rec.owner_principal_id == principal_id and rec.pinned:
                if rec.pinned_until_ms == 0 or rec.pinned_until_ms > now:
                    total += rec.estimated_tokens
        return total

    def _enforce_schedule_ceilings(
        self,
        principal_id: str,
        schedule_params: dict[str, Any] | None,
    ) -> tuple[str, int, bool, bool, str, int | None, int | None, str]:
        """Resolve & enforce §4.3 principal ceilings + §8.2 class defaults."""
        sched = dict(schedule_params or {})
        req_class = str(sched.get("class") or "agent").strip().lower()
        if req_class not in CLASS_ORDER:
            raise OaspError(ERR_INVALID_PARAMS, f"invalid workload class: {req_class!r}")
        defaults = CLASS_DEFAULTS[req_class]
        req_priority = (
            int(sched["priority"]) if sched.get("priority") is not None else int(defaults["priority"])
        )
        if not (0 <= req_priority <= 255):
            raise OaspError(ERR_INVALID_PARAMS, f"priority must be in 0..=255, got {req_priority}")
        preemptible = (
            bool(sched["preemptible"])
            if "preemptible" in sched and sched["preemptible"] is not None
            else bool(defaults["preemptible"])
        )
        preemption_mode = str(sched.get("preemption_mode") or "pause_in_slot")
        if preemption_mode not in ("none", "pause_in_slot", "checkpoint_l15"):
            raise OaspError(ERR_INVALID_PARAMS, f"invalid preemption_mode: {preemption_mode!r}")

        ttft_dl = sched.get("ttft_deadline_ms")
        if ttft_dl is None and sched.get("deadline_ms") is not None:
            ttft_dl = sched["deadline_ms"]
        ttft_dl = int(ttft_dl) if ttft_dl is not None else None
        comp_dl = (
            int(sched["completion_deadline_ms"])
            if sched.get("completion_deadline_ms") is not None
            else None
        )
        dl_policy = str(sched.get("deadline_policy") or "best_effort")
        if dl_policy not in ("best_effort", "drop_if_missed", "abort_if_missed"):
            raise OaspError(ERR_INVALID_PARAMS, f"invalid deadline_policy: {dl_policy!r}")

        ceiling = self.get_principal_ceiling(principal_id)
        max_cls_rank = CLASS_ORDER.get(ceiling.max_class, 4)
        exceeds_class = CLASS_ORDER[req_class] > max_cls_rank
        exceeds_prio = req_priority > ceiling.max_priority
        clamped = False

        if exceeds_class or exceeds_prio:
            if ceiling.ceiling_policy == "reject":
                raise OaspError(
                    ERR_PERMISSION_DENIED,
                    "permission_denied",
                    {
                        "principal_id": principal_id,
                        "required_ceiling": {
                            "max_class": ceiling.max_class,
                            "max_priority": ceiling.max_priority,
                        },
                    },
                )
            if exceeds_class:
                req_class = ceiling.max_class
            if exceeds_prio:
                req_priority = ceiling.max_priority
            clamped = True

        return (
            req_class,
            req_priority,
            preemptible,
            clamped,
            preemption_mode,
            ttft_dl,
            comp_dl,
            dl_policy,
        )

    # ------------------------------------------------------------------
    # Idempotency Deduplication (§6.2)
    # ------------------------------------------------------------------

    def _idempotency_get(
        self, principal_id: str, method: str, key: str | None
    ) -> dict[str, Any] | None:
        if not key:
            return None
        if len(key) > 128:
            raise OaspError(ERR_INVALID_PARAMS, "idempotency_key exceeds 128 bytes")
        now_m = time.monotonic()
        entry = self._idempotency.get((principal_id, method, key))
        if entry is None:
            return None
        exp_m, payload = entry
        if exp_m <= now_m:
            self._idempotency.pop((principal_id, method, key), None)
            return None
        return dict(payload)

    def _idempotency_put(
        self, principal_id: str, method: str, key: str | None, payload: dict[str, Any]
    ) -> None:
        if not key:
            return
        exp_m = time.monotonic() + (self.idempotency_ttl_ms / 1000.0)
        self._idempotency[(principal_id, method, key)] = (exp_m, dict(payload))

    # ------------------------------------------------------------------
    # Startup / Shutdown / Upstream Probing
    # ------------------------------------------------------------------

    async def probe_upstream(self) -> dict[str, Any]:
        """Auto-detect upstream `/v1/models`, `/internal/kv/pin_stats`, `/internal/oasp/engine_state`."""
        try:
            st, m_hdrs, body = await self.upstream.request("GET", "/v1/models", timeout=5.0)
            if m_hdrs.get("x-oasp-data-origin"):
                self.upstream_data_origin = m_hdrs["x-oasp-data-origin"]
            if st == 200:
                data = json.loads(body.decode("utf-8"))
                models = [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]
                if models:
                    self.upstream_models = models
                    self.default_model = models[0]
                    first_m = data["data"][0]
                    if isinstance(first_m, dict) and first_m.get("max_model_len"):
                        self.context_window = int(first_m["max_model_len"])
        except Exception:
            pass

        # Honest probe: native_l1 if /internal/kv/pin_stats returns ok:true, else "none"
        try:
            st, _, body = await self.upstream.request("GET", "/internal/kv/pin_stats", timeout=3.0)
            if st == 200:
                stats = json.loads(body.decode("utf-8"))
                if stats.get("ok") is True:
                    self.supports_native_pin = True
                    self.kv_pin_mode = str(stats.get("pin_mode") or "native_l1")
                else:
                    self.supports_native_pin = False
                    self.kv_pin_mode = "none"
            else:
                self.supports_native_pin = False
                self.kv_pin_mode = "none"
        except Exception:
            self.supports_native_pin = False
            self.kv_pin_mode = "none"

        # Probe native vLLM 0.36 scheduler control plane
        try:
            st, _, body = await self.upstream.request("GET", "/internal/oasp/engine_state", timeout=2.0)
            if st == 200:
                es = json.loads(body.decode("utf-8"))
                if es.get("ok") is True:
                    self.supports_native_scheduler = True
                    self._last_upstream_engine_state = es
        except Exception:
            self.supports_native_scheduler = False

        return {
            "models": self.upstream_models,
            "default_model": self.default_model,
            "supports_native_pin": self.supports_native_pin,
            "supports_native_scheduler": self.supports_native_scheduler,
            "kv_pin_mode": self.kv_pin_mode,
        }

    async def start(self) -> None:
        await self.probe_upstream()
        self._sched_loop_task = asyncio.create_task(self._scheduler_loop())

        self._server = await asyncio.start_server(
            self._handle_http_connection,
            host=self.host,
            port=self.port,
            backlog=512,
        )
        if self._server.sockets:
            self.bound_port = int(self._server.sockets[0].getsockname()[1])

        if self.uds_path:
            if os.path.exists(self.uds_path):
                try:
                    os.unlink(self.uds_path)
                except OSError:
                    pass
            os.makedirs(os.path.dirname(os.path.abspath(self.uds_path)), exist_ok=True)
            self._uds_server = await asyncio.start_unix_server(
                self._handle_uds_connection,
                path=self.uds_path,
                backlog=512,
            )
            # §3.2: MUST set socket file permissions to 0600 (NEVER 0666!)
            os.chmod(self.uds_path, 0o600)

    async def stop(self) -> None:
        for conn in list(self._active_connections.values()):
            conn.stop_telemetry()
            conn.closed = True
        if self._sched_loop_task is not None and not self._sched_loop_task.done():
            self._sched_loop_task.cancel()
            try:
                await self._sched_loop_task
            except (asyncio.CancelledError, Exception):
                pass
        for t in list(self.tasks.values()):
            if t.asyncio_task is not None and not t.asyncio_task.done():
                t.asyncio_task.cancel()
        if self._uds_server is not None:
            self._uds_server.close()
            await self._uds_server.wait_closed()
            self._uds_server = None
            if self.uds_path and os.path.exists(self.uds_path):
                try:
                    os.unlink(self.uds_path)
                except OSError:
                    pass
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for pool in self.upstreams:
            await pool.close()

    def _pick_upstream(self, ctx_id: str | None = None) -> UpstreamHttpPool:
        if len(self.upstreams) <= 1:
            return self.upstream
        if ctx_id:
            idx = self._ctx_island.get(ctx_id)
            if idx is None:
                idx = self._island_rr % len(self.upstreams)
                self._island_rr += 1
                self._ctx_island[ctx_id] = idx
            return self.upstreams[idx % len(self.upstreams)]
        idx = self._island_rr % len(self.upstreams)
        self._island_rr += 1
        return self.upstreams[idx]

    # ------------------------------------------------------------------
    # Context Tree CoW Resolution
    # ------------------------------------------------------------------

    def _materialize_messages(
        self, ctx_id: str, extra_delta: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        if ctx_id not in self.contexts:
            raise OaspError(ERR_CTX_NOT_FOUND, f"context not found: {ctx_id}", {"ctx_id": ctx_id})

        base = self._materialized_cache.get(ctx_id)
        if base is None:
            chain: list[ContextRecord] = []
            cur: str | None = ctx_id
            seen: set[str] = set()
            while cur is not None:
                if cur in seen:
                    raise OaspError(ERR_INTERNAL_ERROR, "cycle detected in context tree")
                seen.add(cur)
                rec = self.contexts.get(cur)
                if rec is None:
                    raise OaspError(ERR_CTX_NOT_FOUND, f"parent context missing: {cur}", {"ctx_id": cur})
                chain.append(rec)
                cur = rec.parent_ctx_id
            chain.reverse()
            base = []
            for rec in chain:
                base.extend(rec.delta_messages)
                if rec.turns:
                    base.extend(rec.turns)
            if len(self.contexts[ctx_id].children) > 0 or self.contexts[ctx_id].parent_ctx_id is None:
                self._materialized_cache[ctx_id] = base

        if not extra_delta:
            return list(base)
        return [*base, *extra_delta]

    def _root_ancestor(self, ctx_id: str) -> str:
        cur = ctx_id
        while True:
            rec = self.contexts.get(cur)
            if rec is None or rec.parent_ctx_id is None:
                return cur
            cur = rec.parent_ctx_id

    # ------------------------------------------------------------------
    # Upstream Inference & Native Two-Tier KV / Scheduler Forwarding
    # ------------------------------------------------------------------

    def _get_serialized_prefix_bytes(self, ctx_id: str) -> bytes:
        cached = self._serialized_prefix_cache.get(ctx_id)
        if cached is not None:
            return cached
        msgs = self._materialize_messages(ctx_id)
        raw = json.dumps(msgs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        prefix = raw[:-1]
        self._serialized_prefix_cache[ctx_id] = prefix
        return prefix

    def _build_upstream_chat_body(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]] | None = None,
        prefix_ctx_id: str | None = None,
        suffix_messages: list[dict[str, Any]] | None = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        cache_salt: str = "",
        vllm_priority: int | None = None,
        stream: bool = False,
        extra_params: dict[str, Any] | None = None,
    ) -> bytes:
        meta: dict[str, Any] = {
            "model": model or self.default_model,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": bool(stream),
        }
        if stream:
            meta["stream_options"] = {"include_usage": True}
        if vllm_priority is not None:
            meta["priority"] = int(vllm_priority)
        if tools:
            meta["tools"] = tools
        if chat_template_kwargs:
            meta["chat_template_kwargs"] = chat_template_kwargs
        if cache_salt:
            meta["cache_salt"] = cache_salt
        if extra_params:
            for k, v in extra_params.items():
                if k not in ("messages", "stream", "stream_upstream"):
                    meta[k] = v

        if prefix_ctx_id is not None:
            prefix_bytes = self._get_serialized_prefix_bytes(prefix_ctx_id)
            meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if suffix_messages:
                suf_bytes = json.dumps(
                    suffix_messages, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                if len(prefix_bytes) > 1:
                    msgs_bytes = prefix_bytes + b"," + suf_bytes[1:]
                else:
                    msgs_bytes = suf_bytes
            else:
                msgs_bytes = prefix_bytes + b"]"
            return meta_bytes[:-1] + b',"messages":' + msgs_bytes + b"}"

        meta["messages"] = messages or []
        return json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    async def _upstream_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]] | None = None,
        prefix_ctx_id: str | None = None,
        suffix_messages: list[dict[str, Any]] | None = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        tools: list[dict[str, Any]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        cache_salt: str = "",
        parent_ctx_id: str | None = None,
        ctx_id: str | None = None,
        vllm_priority: int | None = None,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hdrs = {"Content-Type": "application/json"}
        if parent_ctx_id:
            hdrs["X-OASP-Parent-Ctx-Id"] = parent_ctx_id
        if ctx_id:
            hdrs["X-OASP-Ctx-Id"] = ctx_id
        pool = self._pick_upstream(ctx_id)

        # Engine-native zero-retokenization fast path (`/internal/oasp/ctx_generate`):
        # When the upstream engine cached the immutable parent prefix token_ids on `/internal/kv/warm`,
        # send ONLY the tiny suffix_messages (~300 B) instead of re-serializing & re-tokenizing 2.88 MB!
        if (
            self.supports_native_pin
            and prefix_ctx_id is not None
            and not tools
            and not extra_params
        ):
            ctx_gen_payload: dict[str, Any] = {
                "prefix_ctx_id": prefix_ctx_id,
                "suffix_messages": suffix_messages or [],
                "model": model,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "stream": bool(stream),
            }
            if chat_template_kwargs:
                ctx_gen_payload["chat_template_kwargs"] = chat_template_kwargs
            if cache_salt:
                ctx_gen_payload["cache_salt"] = cache_salt
            if vllm_priority is not None:
                ctx_gen_payload["priority"] = int(vllm_priority)
            ctx_body = json.dumps(ctx_gen_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            t_cg0 = time.monotonic()
            if stream:
                cg_content: list[str] = []
                cg_reasoning: list[str] = []
                cg_usage: dict[str, Any] = {}
                cg_ft_ms: float | None = None

                def _handle_cg_chunk(obj: dict[str, Any]) -> None:
                    nonlocal cg_ft_ms, cg_usage
                    if isinstance(obj.get("usage"), dict) and obj["usage"]:
                        cg_usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        ct = delta.get("content") or ""
                        if (ct or rc) and cg_ft_ms is None:
                            cg_ft_ms = (time.monotonic() - t_cg0) * 1000.0
                        if rc:
                            cg_reasoning.append(str(rc))
                        if ct:
                            ct_s = str(ct)
                            cg_content.append(ct_s)
                            if on_delta is not None:
                                on_delta(ct_s)

                st_cg, _, resp_cg, streamed_cg = await pool.request_stream_sse(
                    "POST",
                    "/internal/oasp/ctx_generate",
                    body=ctx_body,
                    headers=hdrs,
                    timeout=600.0,
                    on_sse_obj=_handle_cg_chunk,
                )
                if st_cg == 200 and streamed_cg:
                    tot_cg = (time.monotonic() - t_cg0) * 1000.0
                    ft_cg = cg_ft_ms if cg_ft_ms is not None else tot_cg
                    msg_cg: dict[str, Any] = {"role": "assistant", "content": "".join(cg_content).lstrip("\n")}
                    if cg_reasoning:
                        msg_cg["reasoning_content"] = "".join(cg_reasoning)
                    return {
                        "choices": [{"index": 0, "message": msg_cg, "finish_reason": "stop"}],
                        "usage": cg_usage,
                        "_oasp_timing": {
                            "streamed": True,
                            "native_ctx_generate": True,
                            "first_token_ms": round(ft_cg, 3),
                            "decode_ms": round(max(0.0, tot_cg - ft_cg), 3),
                            "total_ms": round(tot_cg, 3),
                        },
                    }
                if st_cg not in (404, 405):
                    txt_cg = resp_cg.decode("utf-8", errors="replace")
                    raise OaspError(ERR_INTERNAL_ERROR, f"upstream /internal/oasp/ctx_generate HTTP {st_cg}: {txt_cg[:300]}")
            else:
                st_cg, _, resp_cg = await pool.request(
                    "POST",
                    "/internal/oasp/ctx_generate",
                    body=ctx_body,
                    headers=hdrs,
                    timeout=600.0,
                )
                if st_cg == 200:
                    tot_cg = (time.monotonic() - t_cg0) * 1000.0
                    parsed_cg = json.loads(resp_cg.decode("utf-8"))
                    parsed_cg["_oasp_timing"] = {
                        "streamed": False,
                        "native_ctx_generate": True,
                        "first_token_ms": round(tot_cg, 3),
                        "decode_ms": 0.0,
                        "total_ms": round(tot_cg, 3),
                    }
                    return parsed_cg
                if st_cg not in (404, 405):
                    txt_cg = resp_cg.decode("utf-8", errors="replace")
                    raise OaspError(ERR_INTERNAL_ERROR, f"upstream /internal/oasp/ctx_generate HTTP {st_cg}: {txt_cg[:300]}")

        body = self._build_upstream_chat_body(
            model=model,
            messages=messages,
            prefix_ctx_id=prefix_ctx_id,
            suffix_messages=suffix_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
            cache_salt=cache_salt,
            vllm_priority=vllm_priority,
            stream=stream,
            extra_params=extra_params,
        )
        t_req0 = time.monotonic()
        if stream:
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            usage: dict[str, Any] = {}
            first_token_ms: float | None = None

            def _handle_chunk(obj: dict[str, Any]) -> None:
                nonlocal first_token_ms, usage
                if isinstance(obj.get("usage"), dict) and obj["usage"]:
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    ct = delta.get("content") or ""
                    if (ct or rc) and first_token_ms is None:
                        first_token_ms = (time.monotonic() - t_req0) * 1000.0
                    if rc:
                        reasoning_parts.append(str(rc))
                    if ct:
                        ct_s = str(ct)
                        content_parts.append(ct_s)
                        if on_delta is not None:
                            on_delta(ct_s)

            st, _, resp_body, was_streamed = await pool.request_stream_sse(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers=hdrs,
                timeout=600.0,
                on_sse_obj=_handle_chunk,
            )
            total_ms = (time.monotonic() - t_req0) * 1000.0
            if st != 200:
                txt = resp_body.decode("utf-8", errors="replace")
                if st == 400 and ("context length" in txt.lower() or "maximum context" in txt.lower()):
                    raise OaspError(
                        ERR_CONTEXT_WINDOW_EXCEEDED,
                        txt[:400],
                        {"token_count": 0, "context_window": self.context_window},
                    )
                raise OaspError(ERR_INTERNAL_ERROR, f"upstream HTTP {st}: {txt[:400]}")
            if was_streamed:
                ft_ms = first_token_ms if first_token_ms is not None else total_ms
                full_content = "".join(content_parts)
                full_reasoning = "".join(reasoning_parts)
                msg: dict[str, Any] = {"role": "assistant", "content": full_content}
                if full_reasoning:
                    msg["reasoning_content"] = full_reasoning
                return {
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": usage,
                    "_oasp_timing": {
                        "streamed": True,
                        "first_token_ms": round(ft_ms, 3),
                        "decode_ms": round(max(0.0, total_ms - ft_ms), 3),
                        "total_ms": round(total_ms, 3),
                    },
                }
            # Fallback if upstream responded with non-streaming application/json
            parsed = json.loads(resp_body.decode("utf-8"))
            parsed["_oasp_timing"] = {
                "streamed": False,
                "first_token_ms": round(total_ms, 3),
                "decode_ms": 0.0,
                "total_ms": round(total_ms, 3),
            }
            return parsed

        st, _, resp_body = await pool.request(
            "POST", "/v1/chat/completions", body=body, headers=hdrs, timeout=600.0
        )
        total_ms = (time.monotonic() - t_req0) * 1000.0
        if st != 200:
            txt = resp_body.decode("utf-8", errors="replace")
            if st == 400 and ("context length" in txt.lower() or "maximum context" in txt.lower()):
                raise OaspError(
                    ERR_CONTEXT_WINDOW_EXCEEDED,
                    txt[:400],
                    {"token_count": 0, "context_window": self.context_window},
                )
            raise OaspError(ERR_INTERNAL_ERROR, f"upstream HTTP {st}: {txt[:400]}")
        parsed = json.loads(resp_body.decode("utf-8"))
        parsed["_oasp_timing"] = {
            "streamed": False,
            "first_token_ms": round(total_ms, 3),
            "decode_ms": 0.0,
            "total_ms": round(total_ms, 3),
        }
        return parsed

    async def _upstream_warm_kv(
        self,
        rec: ContextRecord,
        *,
        pin_ttl_ms: int | None = None,
        tier: str = "l1",
        bpe_boundary_trim: bool = True,
    ) -> dict[str, Any]:
        messages = self._materialize_messages(rec.ctx_id)
        warm_messages = messages
        bpe_trimmed = 0
        if bpe_boundary_trim:
            warm_messages, bpe_trimmed = bpe_safe_trim_messages(messages)

        if self.supports_native_pin:
            # Send full un-trimmed base prefix with add_generation_prompt=False so the
            # engine caches exact prefix token_ids for zero-retokenization `/internal/oasp/ctx_generate`!
            payload: dict[str, Any] = {
                "ctx_id": rec.ctx_id,
                "parent_ctx_id": rec.parent_ctx_id,
                "model": rec.model,
                "messages": messages,
                "add_generation_prompt": False,
                "cache_salt": rec.cache_salt,
                "tier": tier,
                "bpe_boundary_trim": False,
            }
            if rec.tools:
                payload["tools"] = rec.tools
            if rec.chat_template_kwargs:
                payload["chat_template_kwargs"] = rec.chat_template_kwargs
            if pin_ttl_ms:
                payload["pin_ttl_ms"] = int(pin_ttl_ms)
            warm_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            warm_resps = await asyncio.gather(
                *[
                    p.request(
                        "POST",
                        "/internal/kv/warm",
                        body=warm_body,
                        headers={"Content-Type": "application/json"},
                        timeout=600.0,
                    )
                    for p in self.upstreams
                ]
            )
            st, _, resp_body = warm_resps[0]
            for st_i, _, rb_i in warm_resps:
                if st_i != 200:
                    raise OaspError(
                        ERR_INTERNAL_ERROR,
                        f"upstream /internal/kv/warm HTTP {st_i}: {rb_i.decode('utf-8', errors='replace')[:240]}",
                    )
            res = json.loads(resp_body.decode("utf-8"))
            rec.warmed = True
            rec.pinned = bool(res.get("pinned", True))
            rec.pin_mode = str(res.get("pin_mode") or self.kv_pin_mode)
            rec.tier = str(res.get("tier") or tier)
            rec.pinned_until_ms = int(res.get("pinned_until_ms") or 0)
            rec.prefix_hash = str(res.get("prefix_hash") or rec.prefix_hash)
            if res.get("prompt_tokens"):
                rec.estimated_tokens = int(res["prompt_tokens"])
            rec.cached_tokens = int(res.get("cached_tokens") or max(0, rec.estimated_tokens - bpe_trimmed))
            res.setdefault("bpe_trimmed_tokens", bpe_trimmed)
            return res

        # Upstream lacks native pin: explicit 1-token warm ONLY on eager warm
        resp = await self._upstream_chat_completion(
            model=rec.model,
            messages=warm_messages,
            max_tokens=1,
            temperature=0.0,
            tools=rec.tools,
            chat_template_kwargs=rec.chat_template_kwargs,
            cache_salt=rec.cache_salt,
            ctx_id=rec.ctx_id,
        )
        usage = resp.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or rec.estimated_tokens)
        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        rec.warmed = True
        rec.pinned = False
        rec.pin_mode = "none"
        rec.tier = "l1"
        rec.estimated_tokens = prompt_tokens
        rec.cached_tokens = max(cached_tokens, max(0, prompt_tokens - bpe_trimmed))
        return {
            "ok": True,
            "ctx_id": rec.ctx_id,
            "warm_fast_path": False,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": rec.cached_tokens,
            "bpe_trimmed_tokens": bpe_trimmed,
            "pinned": False,
            "pinned_blocks": 0,
            "pinned_tokens": 0,
            "pin_mode": "none",
        }

    async def _upstream_pin_kv(
        self,
        rec: ContextRecord,
        *,
        ttl_ms: int = 300_000,
        tier: str = "l1",
    ) -> dict[str, Any]:
        if not self.supports_native_pin:
            rec.pinned = False
            rec.pin_mode = "none"
            rec.pinned_until_ms = now_ms() + int(ttl_ms)
            return {
                "ok": True,
                "ctx_id": rec.ctx_id,
                "tier": tier,
                "pinned": False,
                "pinned_blocks": 0,
                "pinned_tokens": 0,
                "pinned_until_ms": rec.pinned_until_ms,
                "pin_mode": "none",
                "note": "upstream lacks /internal/kv/pin; soft_keepalive disabled",
            }
        payload: dict[str, Any] = {
            "ctx_id": rec.ctx_id,
            "parent_ctx_id": rec.parent_ctx_id,
            "model": rec.model,
            "messages": self._materialize_messages(rec.ctx_id),
            "cache_salt": rec.cache_salt,
            "pin_ttl_ms": int(ttl_ms),
            "tier": tier,
        }
        if rec.prefix_hash:
            payload["prefix_hash"] = rec.prefix_hash
        pin_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        pin_resps = await asyncio.gather(
            *[
                p.request(
                    "POST",
                    "/internal/kv/pin",
                    body=pin_body,
                    headers={"Content-Type": "application/json"},
                    timeout=30.0,
                )
                for p in self.upstreams
            ]
        )
        st, _, resp_body = pin_resps[0]
        if st != 200:
            raise OaspError(
                ERR_INTERNAL_ERROR,
                f"upstream /internal/kv/pin HTTP {st}: {resp_body.decode('utf-8', errors='replace')[:240]}",
            )
        res = json.loads(resp_body.decode("utf-8"))
        prev_tier = rec.tier
        rec.pinned = bool(res.get("pinned", False))
        rec.pin_mode = str(res.get("pin_mode") or self.kv_pin_mode)
        rec.tier = str(res.get("tier") or tier)
        rec.pinned_until_ms = int(res.get("pinned_until_ms") or (now_ms() + int(ttl_ms)))
        rec.prefix_hash = str(res.get("prefix_hash") or rec.prefix_hash)
        if prev_tier != rec.tier:
            self._broadcast_kv_residency(rec, prev_tier, rec.tier)
        return res

    async def _upstream_unpin_kv(
        self, ctx_id: str, *, cascade: bool = False, invalidate: bool = False
    ) -> dict[str, Any]:
        if not self.supports_native_pin:
            return {"ok": True, "ctx_id": ctx_id, "released": False, "pin_mode": "none"}
        unpin_body = json.dumps(
            {"ctx_id": ctx_id, "cascade": bool(cascade), "invalidate": bool(invalidate)}
        ).encode("utf-8")
        unpin_resps = await asyncio.gather(
            *[
                p.request(
                    "POST",
                    "/internal/kv/unpin",
                    body=unpin_body,
                    headers={"Content-Type": "application/json"},
                    timeout=15.0,
                )
                for p in self.upstreams
            ]
        )
        st, _, resp_body = unpin_resps[0]
        if st == 200:
            return json.loads(resp_body.decode("utf-8"))
        return {"ok": False, "ctx_id": ctx_id, "released": False, "pin_mode": self.kv_pin_mode}

    async def _upstream_hint_kv(
        self,
        rec: ContextRecord,
        state: str,
        *,
        eta_ms: int | None = None,
        target_tier: str | None = None,
    ) -> dict[str, Any] | None:
        if not self.supports_native_pin:
            return None
        try:
            payload: dict[str, Any] = {
                "ctx_id": rec.ctx_id,
                "state": state,
                "eta_ms": eta_ms,
                "target_tier": target_tier,
                "cache_salt": rec.cache_salt,
            }
            hint_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            hint_resps = await asyncio.gather(
                *[
                    p.request(
                        "POST",
                        "/internal/kv/hint",
                        body=hint_body,
                        headers={"Content-Type": "application/json"},
                        timeout=10.0,
                    )
                    for p in self.upstreams
                ]
            )
            st, _, resp_body = hint_resps[0]
            if st == 200:
                return json.loads(resp_body.decode("utf-8"))
        except Exception:
            pass
        return None

    async def _upstream_sched_call(self, endpoint: str, payload: dict[str, Any]) -> None:
        if not self.supports_native_scheduler:
            return
        try:
            sched_body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            await asyncio.gather(
                *[
                    p.request(
                        "POST",
                        endpoint,
                        body=sched_body,
                        headers={"Content-Type": "application/json"},
                        timeout=5.0,
                    )
                    for p in self.upstreams
                ],
                return_exceptions=True,
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Notifications: `task/event`, `group/event`, `kv/residency`, `engine/state`
    # ------------------------------------------------------------------

    def _emit_task_event(
        self,
        trec: TaskRecord,
        event_type: str,
        extra: dict[str, Any] | None = None,
        *,
        terminal_state: str | None = None,
    ) -> dict[str, Any] | None:
        """Atomically record and push a monotonic `task/event` (§6.3, §8.4, §8.6)."""
        if trec.is_terminal:
            return None
        trec.latest_seq += 1
        params: dict[str, Any] = {
            "task_id": trec.task_id,
            "seq": trec.latest_seq,
            "ts_ms": now_ms(),
            "type": event_type,
        }
        if extra:
            params.update(extra)
        trec.events.append(params)
        if terminal_state is not None:
            trec.state = terminal_state
            trec.finished_at_ms = now_ms()
            trec.done_event.set()

        notif = {"jsonrpc": "2.0", "method": "task/event", "params": params}
        dead: list[str] = []
        for cid, (conn, min_live_seq) in list(trec.subscribers.items()):
            if conn.closed:
                dead.append(cid)
                continue
            if trec.latest_seq > min_live_seq:
                conn.send_obj(notif)
        for cid in dead:
            trec.subscribers.pop(cid, None)
        return params

    def _emit_group_event(
        self,
        grp: GroupRecord,
        event_type: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        params: dict[str, Any] = {
            "group_id": grp.group_id,
            "ts_ms": now_ms(),
            "type": event_type,
        }
        if extra:
            params.update(extra)
        notif = {"jsonrpc": "2.0", "method": "group/event", "params": params}
        dead: list[str] = []
        for cid, conn in list(grp.subscribers.items()):
            if conn.closed:
                dead.append(cid)
                continue
            conn.send_obj(notif)
        for cid in dead:
            grp.subscribers.pop(cid, None)

    def _broadcast_kv_residency(
        self, rec: ContextRecord, prev_tier: str, new_tier: str
    ) -> None:
        """Emit `kv/residency` to every subscribed connection with `kv_residency_push=true` (§10.2)."""
        params = {
            "ctx_id": rec.ctx_id,
            "replica_id": rec.replica_id,
            "prev_tier": prev_tier,
            "tier": new_tier,
            "token_count": rec.estimated_tokens,
            "ts_ms": now_ms(),
        }
        notif = {"jsonrpc": "2.0", "method": "kv/residency", "params": params}
        for conn in list(self._active_connections.values()):
            if conn.closed or not conn.kv_residency_push:
                continue
            if self._can_access(conn.principal_id, rec.owner_principal_id, rec.acl_share_with):
                conn.send_obj(notif)

    # ------------------------------------------------------------------
    # L1 Scheduler: §11.1 eff_prio + §11.2 wrr_floor + §8.3 Split Deadlines
    # ------------------------------------------------------------------

    def _prefill_queue_tokens(self) -> int:
        total = 0
        for tid in self._waiting_task_ids:
            t = self.tasks.get(tid)
            if t is not None and not t.paused and not t.is_terminal:
                total += t.uncached_tokens
        return total

    def _estimate_ttft_ms(
        self,
        uncached_tokens: int,
        workload_class: str,
        *,
        test_delay_ms: float = 0.0,
    ) -> int:
        q_tokens = self._prefill_queue_tokens()
        # Base prefill + queue wait model (ms)
        slot_wait = 0
        if self._active_slots >= self.max_slots:
            slot_wait = max(150, (q_tokens // 50) + 100)
        elif q_tokens > 0:
            slot_wait = max(10, q_tokens // 100)
        prefill_ms = max(20, uncached_tokens // 20)
        class_adj = {"interactive": 0, "control": 5, "agent": 15, "batch": 40, "background": 80}.get(
            workload_class, 15
        )
        return int(round(slot_wait + prefill_ms + class_adj + max(0.0, test_delay_ms)))

    def _compute_eff_prio(self, trec: TaskRecord, now_mono: float) -> int:
        """Exact OASP §11.1 effective priority scoring formula."""
        wait_s = max(0.0, now_mono - trec.received_mono)
        delta_straggler = 25 if trec.straggler_boosted else 0
        delta_slack = 0
        if trec.ttft_deadline_ms is not None:
            est_ttft = self._estimate_ttft_ms(trec.uncached_tokens, trec.effective_class)
            slack_ms = trec.ttft_deadline_ms - est_ttft
            if slack_ms <= 500:
                delta_slack = 20
            elif slack_ms <= 2000:
                delta_slack = 10
        cap = 255 if trec.effective_priority >= 200 else 199
        return min(
            cap,
            trec.effective_priority + delta_straggler + delta_slack + int(math.floor(wait_s * 2.0)),
        )

    def _select_next_waiting_task(self) -> TaskRecord | None:
        """Select next waiting task using §11.1 `eff_prio` + §11.2 `wrr_floor`."""
        now_m = time.monotonic()
        eligible: list[TaskRecord] = []
        alive_ids: list[str] = []
        for tid in self._waiting_task_ids:
            t = self.tasks.get(tid)
            if t is None or t.is_terminal:
                continue
            alive_ids.append(tid)
            if not t.paused:
                eligible.append(t)
        self._waiting_task_ids = alive_ids
        if not eligible:
            return None

        # §11.2 Starvation-free floor (`wrr_floor`)
        if self.starvation_ms > 0 and not self._last_admission_was_starvation_promo:
            starved = [
                t for t in eligible if (now_m - t.received_mono) * 1000.0 >= self.starvation_ms
            ]
            if starved:
                chosen = min(starved, key=lambda t: t.received_mono)
                self._waiting_task_ids.remove(chosen.task_id)
                self._last_admission_was_starvation_promo = True
                self.telemetry.starvation_promotions_total += 1
                return chosen

        self._last_admission_was_starvation_promo = False

        def _sort_key(t: TaskRecord) -> tuple[int, int, int, float]:
            eff = self._compute_eff_prio(t, now_m)
            # Tie-breaks (§11.1): (1) SJF for control, (2) L1 KV locality, (3) FIFO
            sjf = -t.uncached_tokens if t.effective_class == "control" else 0
            rec = self.contexts.get(t.ctx_id) if t.ctx_id else None
            l1_hit = 1 if (rec is not None and rec.tier == "l1") else 0
            return (eff, sjf, l1_hit, -t.received_mono)

        chosen = max(eligible, key=_sort_key)
        self._waiting_task_ids.remove(chosen.task_id)
        return chosen

    async def _scheduler_loop(self) -> None:
        while True:
            while self._active_slots < self.max_slots:
                nxt = self._select_next_waiting_task()
                if nxt is None:
                    break
                self._active_slots += 1
                nxt.state = "admitted"
                nxt.asyncio_task = asyncio.create_task(self._execute_task(nxt))
            self._sched_wakeup.clear()
            await self._sched_wakeup.wait()

    def _wake_scheduler(self) -> None:
        self._sched_wakeup.set()

    async def _execute_task(self, trec: TaskRecord) -> None:
        """Execute a single admitted task through §8.4 state machine & §8.3 deadlines."""
        slot_held = True
        t0 = time.monotonic()

        def _release_slot() -> None:
            nonlocal slot_held
            if slot_held:
                slot_held = False
                self._active_slots = max(0, self._active_slots - 1)
                self._wake_scheduler()

        try:
            if trec.is_terminal or trec.paused:
                return

            trec.state = "prefilling"
            self._emit_task_event(trec, "task.prefilling", {"prompt_tokens": trec.estimated_prompt_tokens})

            # Helper to enforce `abort_if_missed` completion deadline
            async def _await_with_deadline(coro: Any) -> Any:
                if trec.deadline_policy == "abort_if_missed" and trec.completion_deadline_ms is not None:
                    rem = (trec.received_mono + trec.completion_deadline_ms / 1000.0) - time.monotonic()
                    if rem <= 0:
                        raise asyncio.TimeoutError("completion_deadline_ms exceeded")
                    return await asyncio.wait_for(coro, timeout=rem)
                return await coro

            if trec.test_delay_ms > 0:
                await _await_with_deadline(asyncio.sleep(trec.test_delay_ms / 1000.0))

            if trec.test_fail:
                raise RuntimeError("injected task execution failure")

            if trec.paused or trec.is_terminal:
                return

            vllm_prio = 255 - trec.effective_priority
            want_stream = (
                self.stream_upstream
                and int(trec.test_chunks) <= 1
                and int(trec.test_chunk_delay_ms) <= 0
                and bool((trec.extra_params or {}).get("stream_upstream", True))
            )
            live_deltas_emitted = 0

            def _on_live_delta(piece: str) -> None:
                nonlocal live_deltas_emitted
                if trec.paused or trec.is_terminal:
                    return
                if trec.state != "generating":
                    trec.state = "generating"
                live_deltas_emitted += 1
                self._emit_task_event(trec, "task.delta", {"kind": "text", "delta": piece})

            resp = await _await_with_deadline(
                self._upstream_chat_completion(
                    model=trec.model,
                    messages=trec.full_messages,
                    prefix_ctx_id=trec.prefix_ctx_id,
                    suffix_messages=trec.suffix_messages,
                    max_tokens=trec.max_output_tokens,
                    temperature=trec.temperature,
                    tools=trec.tools,
                    chat_template_kwargs=trec.chat_template_kwargs,
                    cache_salt=trec.cache_salt,
                    parent_ctx_id=trec.parent_ctx_id,
                    ctx_id=trec.ctx_id,
                    vllm_priority=vllm_prio,
                    stream=want_stream,
                    on_delta=_on_live_delta if want_stream else None,
                    extra_params=trec.extra_params,
                )
            )

            if trec.paused or trec.is_terminal:
                return

            trec.state = "generating"
            choices = resp.get("choices") or []
            content = ""
            if choices and isinstance(choices[0], dict):
                content = str((choices[0].get("message") or {}).get("content") or "")

            timing = resp.get("_oasp_timing") or {}
            # Emit 1 or N streaming `task.delta` notifications if not already streamed live
            if live_deltas_emitted == 0:
                n_chunks = max(1, int(trec.test_chunks))
                if n_chunks == 1 or len(content) < n_chunks:
                    if content:
                        self._emit_task_event(trec, "task.delta", {"kind": "text", "delta": content})
                    else:
                        self._emit_task_event(trec, "task.delta", {"kind": "text", "delta": ""})
                else:
                    step = max(1, (len(content) + n_chunks - 1) // n_chunks)
                    for idx in range(0, len(content), step):
                        if trec.paused or trec.is_terminal:
                            return
                        piece = content[idx : idx + step]
                        self._emit_task_event(trec, "task.delta", {"kind": "text", "delta": piece})
                        if trec.test_chunk_delay_ms > 0:
                            await _await_with_deadline(asyncio.sleep(trec.test_chunk_delay_ms / 1000.0))

            if trec.paused or trec.is_terminal:
                return

            rec = self.contexts.get(trec.ctx_id) if trec.ctx_id else None
            if rec is not None and trec.append_to_ctx and trec.cache_on_complete == "keep":
                if trec.delta_messages:
                    rec.turns.extend(trec.delta_messages)
                if content:
                    rec.turns.append({"role": "assistant", "content": content})
                self._materialized_cache.pop(rec.ctx_id, None)
                self._serialized_prefix_cache.pop(rec.ctx_id, None)

            usage = resp.get("usage") or {}
            kv_tier = rec.tier if (rec is not None and trec.cache_read) else "cold"
            if not trec.cache_write:
                kv_tier = "cold"

            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
            first_token_ms = float(timing.get("first_token_ms", elapsed_ms))
            decode_ms = float(timing.get("decode_ms", 0.0))
            result_obj = {
                "task_id": trec.task_id,
                "ctx_id": trec.ctx_id if trec.cache_on_complete == "keep" else None,
                "group_id": trec.group_id,
                "replica_id": trec.replica_id,
                "state": "completed",
                "status": "completed",
                "deduplicated": False,
                "effective_schedule": trec.effective_schedule_dict(),
                "content": content,
                "output": content,
                "usage": usage,
                "kv_tier": kv_tier,
                "elapsed_ms": elapsed_ms,
                "first_token_ms": round(first_token_ms, 3),
                "decode_ms": round(decode_ms, 3),
                "streamed_upstream": bool(timing.get("streamed", False)),
            }
            trec.result = result_obj

            # Handle `cache.on_complete == "drop"` (§12.1)
            if trec.cache_on_complete == "drop" and rec is not None:
                self._drop_context_local(rec.ctx_id, cascade=False)

            self._emit_task_event(
                trec,
                "task.completed",
                {
                    "ctx_id": result_obj["ctx_id"],
                    "output": content,
                    "usage": usage,
                    "kv_tier": kv_tier,
                    "first_token_ms": result_obj["first_token_ms"],
                    "decode_ms": result_obj["decode_ms"],
                },
                terminal_state="completed",
            )
            _release_slot()
            if trec.group_id and trec.group_id in self.groups:
                self._on_group_member_terminal(self.groups[trec.group_id], trec)

        except asyncio.TimeoutError:
            self.telemetry.deadlines_dropped_total += 1
            self._emit_task_event(
                trec,
                "task.deadline_missed",
                {
                    "code": ERR_DEADLINE_UNACHIEVABLE,
                    "phase": "decode",
                    "deadline_ms": trec.completion_deadline_ms,
                },
                terminal_state="deadline_missed",
            )
            _release_slot()
            if trec.group_id and trec.group_id in self.groups:
                self._on_group_member_terminal(self.groups[trec.group_id], trec)

        except asyncio.CancelledError:
            if trec.paused:
                # Pause preempted the coroutine without terminating the task!
                _release_slot()
                return
            if not trec.is_terminal:
                self.telemetry.tasks_cancelled_total += 1
                self._emit_task_event(
                    trec,
                    "task.cancelled",
                    {"reason": "cancelled"},
                    terminal_state="cancelled",
                )
            _release_slot()
            if trec.group_id and trec.group_id in self.groups:
                self._on_group_member_terminal(self.groups[trec.group_id], trec)
            raise

        except Exception as exc:
            trec.error = str(exc)
            err_code = exc.code if isinstance(exc, OaspError) else ERR_INTERNAL_ERROR
            self._emit_task_event(
                trec,
                "task.failed",
                {"code": err_code, "error": str(exc)},
                terminal_state="failed",
            )
            _release_slot()
            if trec.group_id and trec.group_id in self.groups:
                self._on_group_member_terminal(self.groups[trec.group_id], trec)

        finally:
            _release_slot()

    # ------------------------------------------------------------------
    # Group State Machine (§9.2)
    # ------------------------------------------------------------------

    def _cancel_task_internal(self, tid: str, *, reason: str = "cancelled") -> bool:
        trec = self.tasks.get(tid)
        if trec is None or trec.is_terminal:
            return False
        trec.paused = False
        if tid in self._waiting_task_ids:
            self._waiting_task_ids.remove(tid)
        self.telemetry.tasks_cancelled_total += 1
        self._emit_task_event(
            trec,
            "task.cancelled",
            {"reason": reason},
            terminal_state="cancelled",
        )
        if trec.asyncio_task is not None and not trec.asyncio_task.done():
            trec.asyncio_task.cancel()
        return True

    def _on_group_member_terminal(self, grp: GroupRecord, trec: TaskRecord) -> None:
        tid = trec.task_id
        if trec.state == "completed":
            if tid not in grp.completed_task_ids:
                grp.completed_task_ids.append(tid)
        elif trec.state == "cancelled":
            if tid not in grp.cancelled_task_ids:
                grp.cancelled_task_ids.append(tid)
        else:
            if tid not in grp.failed_task_ids:
                grp.failed_task_ids.append(tid)
        self._evaluate_group_state(grp)

    def _evaluate_group_state(self, grp: GroupRecord) -> None:
        """Apply exact OASP §9.2 rules 1–6."""
        if grp.state in ("satisfied", "failed", "cancelled"):
            return

        total = len(grp.task_ids)
        completed = len(grp.completed_task_ids)
        active_ids = [
            tid
            for tid in grp.task_ids
            if tid in self.tasks and not self.tasks[tid].is_terminal
        ]
        active = len(active_ids)

        # Rule 4: Early satisfaction for `race` and `quorum(k)` (even if open!)
        if grp.policy in ("race", "quorum"):
            req_k = 1 if grp.policy == "race" else max(1, int(grp.quorum_k or 1))
            if completed >= req_k:
                grp.state = "satisfied"
                grp.sealed = True
                grp.winner_task_ids = list(grp.completed_task_ids[:req_k])
                cancelled_siblings: list[str] = []
                for other_id in active_ids:
                    if self._cancel_task_internal(other_id, reason="group_satisfied"):
                        cancelled_siblings.append(other_id)
                        if other_id not in grp.cancelled_task_ids:
                            grp.cancelled_task_ids.append(other_id)
                self._emit_group_event(
                    grp,
                    "group.satisfied",
                    {
                        "winner_task_ids": list(grp.winner_task_ids),
                        "cancelled_task_ids": cancelled_siblings,
                    },
                )
                return

        # Rule 2 & 5: For sealed OR fixed `expected_members` groups
        fixed_or_sealed = grp.sealed or (grp.expected_members is not None)
        if fixed_or_sealed:
            if grp.policy == "all":
                required = grp.expected_members if grp.expected_members is not None else total
            elif grp.policy == "quorum":
                required = max(1, int(grp.quorum_k or 1))
            else:
                required = 1

            unsubmitted = (
                max(0, grp.expected_members - total)
                if (grp.expected_members is not None and not grp.sealed)
                else 0
            )
            # Rule 2: `policy: "all"` satisfies ONLY when `sealed == True`!
            if grp.policy == "all" and grp.sealed and total > 0 and completed >= total:
                grp.state = "satisfied"
                grp.winner_task_ids = list(grp.completed_task_ids)
                self._emit_group_event(
                    grp,
                    "group.satisfied",
                    {"winner_task_ids": list(grp.winner_task_ids), "cancelled_task_ids": []},
                )
                return

            # Rule 5: Impossible quorum -> immediate `failed` (`quorum_unreachable`)!
            if (completed + active + unsubmitted) < required:
                grp.state = "failed"
                grp.sealed = True
                cancelled_siblings = []
                if grp.cancel_on_fail:
                    for other_id in active_ids:
                        if self._cancel_task_internal(other_id, reason="quorum_unreachable"):
                            cancelled_siblings.append(other_id)
                            if other_id not in grp.cancelled_task_ids:
                                grp.cancelled_task_ids.append(other_id)
                self._emit_group_event(
                    grp,
                    "group.failed",
                    {
                        "reason": "quorum_unreachable",
                        "completed": completed,
                        "required": required,
                        "cancelled_task_ids": cancelled_siblings,
                    },
                )
                return

        # Rule 6: Straggler priority elevation (ONLY when `sealed == True`!)
        if grp.straggler_boost and grp.sealed and total > 0 and active >= 1:
            if completed >= math.ceil(0.75 * total):
                owner_ceil = self.get_principal_ceiling(grp.owner_principal_id)
                for tid in active_ids:
                    if tid in grp.straggler_promoted_ids:
                        continue
                    trec = self.tasks.get(tid)
                    if trec is None or trec.is_terminal:
                        continue
                    grp.straggler_promoted_ids.add(tid)
                    trec.straggler_boosted = True
                    new_prio = min(owner_ceil.max_priority, trec.effective_priority + 25)
                    trec.effective_priority = new_prio
                    self._emit_task_event(
                        trec,
                        "task.reprioritized",
                        {
                            "reason": "straggler_boost",
                            "effective_schedule": trec.effective_schedule_dict(),
                        },
                    )

    # ------------------------------------------------------------------
    # Engine State Snapshot (§10.1)
    # ------------------------------------------------------------------

    def _build_engine_state_sync(self) -> dict[str, Any]:
        up = self._last_upstream_engine_state or {}
        l1_entries = sum(1 for c in self.contexts.values() if c.tier == "l1")
        l15_entries = sum(1 for c in self.contexts.values() if c.tier == "l1.5")
        l2_entries = sum(1 for c in self.contexts.values() if c.tier in ("l2", "l2_striped_ssd"))
        l1_tokens = int(up.get("l1_tokens", sum(c.estimated_tokens for c in self.contexts.values() if c.tier == "l1")))
        l1_pct = float(up.get("l1_pct", round(min(100.0, (l1_tokens / max(1, self.context_window * 8)) * 100.0), 2)))
        q_toks = max(self._prefill_queue_tokens(), int(up.get("prefill_queue_tokens", 0)))
        active_slots = max(self._active_slots, int(up.get("active_slots", 0)))
        max_slots = int(up.get("max_slots", self.max_slots))

        models_list = self.upstream_models or [self.default_model]
        starv_policy = "wrr_floor" if self.starvation_ms > 0 else "strict_priority"
        preempt_mode = "checkpoint_l15" if up.get("l15_offload_enabled") else "pause_in_slot"

        return {
            "ts_ms": now_ms(),
            "engine_epoch_id": self.engine_epoch_id,
            "replicas": [
                {
                    "id": self.replica_id,
                    "models": models_list,
                    "active_slots": active_slots,
                    "max_slots": max_slots,
                    "prefill_queue_tokens": q_toks,
                    "starvation_policy": starv_policy,
                    "preemption_mode": preempt_mode,
                    "estimated_ttft_ms": {
                        cls: self._estimate_ttft_ms(256, cls)
                        for cls in ("interactive", "control", "agent", "batch", "background")
                    },
                    "kv_occupancy": {
                        "l1_entries": l1_entries,
                        "l1_tokens": l1_tokens,
                        "l1_pct": l1_pct,
                        "l15_entries": max(l15_entries, int(up.get("l15_entries", 0))),
                        "l2_entries": l2_entries,
                    },
                    "counters": {
                        "preemptions_total": self.telemetry.preemptions_total + int(up.get("preemptions_total", 0)),
                        "deadlines_dropped_total": self.telemetry.deadlines_dropped_total,
                        "cancellations_total": self.telemetry.tasks_cancelled_total,
                        "starvation_promotions_total": self.telemetry.starvation_promotions_total,
                    },
                    "overload": bool(up.get("overload", False)) or (active_slots >= max_slots and q_toks > 0),
                }
            ],
        }

    async def _refresh_upstream_engine_state(self) -> None:
        if not self.supports_native_scheduler:
            return
        try:
            st, _, body = await self.upstream.request("GET", "/internal/oasp/engine_state", timeout=2.0)
            if st == 200:
                es = json.loads(body.decode("utf-8"))
                if es.get("ok"):
                    self._last_upstream_engine_state = es
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Synchronous Fast-Path Dispatch (sub-100 µs UDS RTT & atomic attach!)
    # ------------------------------------------------------------------

    _SYNC_METHODS = frozenset(
        {
            "oasp/hello",
            "session.hello",
            "hello",
            "ctx.inspect",
            "task.attach",
            "group.create",
            "group.seal",
            "group.status",
            "engine/state.get",
        }
    )

    def _dispatch_sync_rpc(
        self,
        method: str,
        params: dict[str, Any],
        conn: OaspConnection,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Execute synchronous RPC without yielding to event loop.

        Returns `(result_dict, immediate_followup_notifications)`.
        """
        self.telemetry.rpc_calls_total += 1
        if method in ("oasp/hello", "session.hello", "hello"):
            return self._rpc_hello(method, params, conn), []
        if conn.require_hello and not conn.hello_done:
            raise OaspError(
                ERR_INVALID_REQUEST,
                "oasp/hello must be the first request on this connection",
            )
        if method == "ctx.inspect":
            return self._rpc_ctx_inspect(params, conn), []
        if method == "task.attach":
            return self._rpc_task_attach(params, conn)
        if method == "group.create":
            return self._rpc_group_create(params, conn), []
        if method == "group.seal":
            return self._rpc_group_seal(params, conn), []
        if method == "group.status":
            return self._rpc_group_status(params, conn), []
        if method == "engine/state.get":
            return self._build_engine_state_sync(), []
        raise OaspError(ERR_METHOD_NOT_FOUND, f"unknown sync method: {method}")

    # ------------------------------------------------------------------
    # OASP JSON-RPC Method Dispatch (All 19+1 Normative RPCs + Stage 0)
    # ------------------------------------------------------------------

    async def dispatch_rpc(
        self,
        method: str,
        params: dict[str, Any],
        *,
        conn: OaspConnection | None = None,
        emit_event: Any = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if conn is None:
            conn = OaspConnection(transport="http", principal_id="local-default")

        if method in self._SYNC_METHODS:
            if method == "engine/state.get" and self.supports_native_scheduler:
                await self._refresh_upstream_engine_state()
            return self._dispatch_sync_rpc(method, params, conn)

        self.telemetry.rpc_calls_total += 1
        if conn.require_hello and not conn.hello_done:
            raise OaspError(
                ERR_INVALID_REQUEST,
                "oasp/hello must be the first request on this connection",
            )

        if method in ("ctx.fork", "ctx.create"):
            return await self._rpc_ctx_fork(params, conn), []
        if method == "ctx.warm":
            return await self._rpc_ctx_warm(params, conn), []
        if method == "ctx.fork_batch":
            return await self._rpc_ctx_fork_batch(params, conn, emit_event=emit_event), []
        if method == "ctx.pin":
            return await self._rpc_ctx_pin(params, conn), []
        if method == "ctx.unpin":
            return await self._rpc_ctx_unpin(params, conn), []
        if method == "ctx.hint":
            return await self._rpc_ctx_hint(params, conn), []
        if method == "ctx.drop":
            return await self._rpc_ctx_drop(params, conn), []
        if method == "ctx.compose":
            return await self._rpc_ctx_compose(params, conn), []
        if method == "task.submit":
            return await self._rpc_task_submit(params, conn, emit_event=emit_event), []
        if method == "task.submit_batch":
            return await self._rpc_task_submit_batch(params, conn, emit_event=emit_event), []
        if method == "task.reprioritize":
            return await self._rpc_task_reprioritize(params, conn), []
        if method == "task.cancel":
            return await self._rpc_task_cancel(params, conn), []
        if method == "task.pause":
            return await self._rpc_task_pause(params, conn), []
        if method == "task.resume":
            return await self._rpc_task_resume(params, conn), []
        if method == "group.cancel":
            return await self._rpc_group_cancel(params, conn, emit_event=emit_event), []
        raise OaspError(ERR_METHOD_NOT_FOUND, f"unknown OASP method: {method}")

    # --- §5 Handshake: oasp/hello ---

    def _rpc_hello(
        self, method: str, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        if method == "oasp/hello":
            proto = params.get("protocol")
            if proto != PROTOCOL_VERSION:
                raise OaspError(
                    ERR_INVALID_PARAMS,
                    f"unsupported protocol {proto!r}; expected {PROTOCOL_VERSION!r}",
                )

        req_profiles = params.get("profiles")
        if isinstance(req_profiles, list) and req_profiles:
            accepted = [p for p in req_profiles if p in SUPPORTED_PROFILES]
            if "oasp.core.v1" not in accepted:
                accepted.insert(0, "oasp.core.v1")
        else:
            accepted = ["oasp.core.v1", "oasp.sched.v1", "oasp.group.v1", "oasp.cluster.v1"]

        conn.accepted_profiles = accepted
        conn.hello_done = True

        telem = params.get("telemetry") or {}
        if isinstance(telem, dict):
            interval_ms = int(telem.get("engine_state_interval_ms") or 0)
            conn.engine_state_interval_ms = max(0, interval_ms)
            conn.kv_residency_push = bool(telem.get("kv_residency_push", False))
            conn.stop_telemetry()
            if conn.engine_state_interval_ms > 0 and conn.transport in ("uds", "ws"):
                conn._telemetry_task = asyncio.create_task(self._periodic_engine_state_loop(conn))

        ceiling = self.get_principal_ceiling(conn.principal_id)
        models_ids = self.upstream_models or [self.default_model]
        kv_tiers = ["l1", "l1.5", "l2"] if self.supports_native_pin else ["l1", "l1.5"]
        preemption_modes = ["pause_in_slot", "checkpoint_l15"]
        models_desc = [
            {
                "id": mid,
                "modality": "llm",
                "context_window": self.context_window,
                "kv_tiers": kv_tiers,
                "preemption_modes": preemption_modes,
                "supports_constraints": [],
            }
            for mid in models_ids
        ]

        return {
            "protocol": PROTOCOL_VERSION,
            "engine_epoch_id": self.engine_epoch_id,
            "principal_id": conn.principal_id,
            "server": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "accepted_profiles": accepted,
            "limits": {
                "replay_capacity_events": self.replay_capacity_events,
                "replay_ttl_ms": self.replay_ttl_ms,
                "idempotency_ttl_ms": self.idempotency_ttl_ms,
                "max_class": ceiling.max_class,
                "max_priority": ceiling.max_priority,
                "max_pinned_tokens": ceiling.max_pinned_tokens,
                "max_frame_bytes": MAX_UDS_FRAME_BYTES,
            },
            "models": models_desc,
            "engine_state": self._build_engine_state_sync(),
            # Stage 0 compatibility fields
            "default_model": self.default_model,
            "kv_pin_mode": self.kv_pin_mode,
            "supports_native_pin": self.supports_native_pin,
            "supports_native_scheduler": self.supports_native_scheduler,
            "supports_fork_batch": True,
            "available_codecs": self.codecs.available_codecs,
            "zstd_backend": self.codecs.zstd_backend,
            "zstd_dict_loaded": self.codecs.zstd_dict_loaded,
        }

    async def _periodic_engine_state_loop(self, conn: OaspConnection) -> None:
        try:
            while not conn.closed and conn.engine_state_interval_ms > 0:
                await asyncio.sleep(max(0.05, conn.engine_state_interval_ms / 1000.0))
                if conn.closed:
                    break
                conn.send_obj(
                    {
                        "jsonrpc": "2.0",
                        "method": "engine/state",
                        "params": self._build_engine_state_sync(),
                    }
                )
        except asyncio.CancelledError:
            pass

    # --- §7 Context Management: ctx.* ---

    async def _rpc_ctx_fork(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        idem_key = params.get("idempotency_key")
        cached_resp = self._idempotency_get(conn.principal_id, "ctx.fork", idem_key)
        if cached_resp is not None:
            cached_resp["deduplicated"] = True
            return cached_resp

        parent_id = params.get("parent_ctx_id") or params.get("parent")
        parent: ContextRecord | None = None
        if parent_id is not None:
            parent = self.contexts.get(str(parent_id))
            if parent is None:
                raise OaspError(
                    ERR_CTX_NOT_FOUND,
                    f"parent context not found: {parent_id}",
                    {"ctx_id": str(parent_id)},
                )
            self._assert_acl(conn.principal_id, parent.owner_principal_id, parent.acl_share_with)

        raw_items = params.get("items")
        if raw_items is None:
            raw_items = params.get("delta") if parent is not None else params.get("messages")
        if raw_items is None and parent is not None:
            raw_items = params.get("messages")
        if raw_items is None and parent is None:
            raw_items = params.get("delta")

        messages = normalize_items_to_messages(raw_items)
        instructions = params.get("instructions")
        if instructions and parent is None:
            messages = [{"role": "system", "content": str(instructions)}, *messages]

        if parent is None and not messages and not instructions:
            # Allow empty root only if explicitly passed empty list; validate non-list earlier
            pass

        acl_share = self._parse_acl(params.get("acl"))
        ctx_id = str(params.get("ctx_id") or f"ctx_{uuid.uuid4().hex[:12]}")
        model = str(params.get("model") or (parent.model if parent else self.default_model))
        tools = params.get("tools", parent.tools if parent else None)
        ctk = params.get("chat_template_kwargs", parent.chat_template_kwargs if parent else None)
        reasoning_effort = params.get(
            "reasoning_effort", parent.reasoning_effort if parent else None
        )
        cache_salt = str(params.get("cache_salt", parent.cache_salt if parent else ""))
        delta_toks = estimate_tokens(messages, tools if parent is None else None) if messages else 0
        total_toks = (parent.estimated_tokens if parent else 0) + delta_toks

        if total_toks > self.context_window:
            raise OaspError(
                ERR_CONTEXT_WINDOW_EXCEEDED,
                "context_window_exceeded",
                {"token_count": total_toks, "context_window": self.context_window},
            )

        # Parse pin options (`pin: {tier, ttl_ms}` OR Stage 0 `pin_ttl_ms`)
        pin_obj = params.get("pin")
        pin_ttl_ms: int | None = None
        pin_tier = str(params.get("tier") or "l1")
        if isinstance(pin_obj, dict):
            pin_ttl_ms = int(pin_obj["ttl_ms"])
            if pin_obj.get("tier"):
                pin_tier = str(pin_obj["tier"])
        elif params.get("pin_ttl_ms") or params.get("ttl_ms"):
            pin_ttl_ms = int(params.get("pin_ttl_ms") or params.get("ttl_ms"))

        # Check principal `max_pinned_tokens` quota BEFORE pinning!
        if pin_ttl_ms is not None:
            ceiling = self.get_principal_ceiling(conn.principal_id)
            cur_pinned = self._principal_pinned_tokens(conn.principal_id)
            if (cur_pinned + total_toks) > ceiling.max_pinned_tokens:
                raise OaspError(
                    ERR_PERMISSION_DENIED,
                    "permission_denied",
                    {
                        "principal_id": conn.principal_id,
                        "required_ceiling": {
                            "max_pinned_tokens": ceiling.max_pinned_tokens,
                            "requested_tokens": cur_pinned + total_toks,
                        },
                    },
                )

        rec = ContextRecord(
            ctx_id=ctx_id,
            parent_ctx_id=str(parent_id) if parent_id else None,
            owner_principal_id=conn.principal_id,
            acl_share_with=acl_share,
            model=model,
            delta_messages=tuple(messages),
            tools=tools,
            chat_template_kwargs=ctk,
            reasoning_effort=reasoning_effort,
            cache_salt=cache_salt,
            depth=(parent.depth + 1) if parent else 0,
            estimated_tokens=total_toks,
            cached_tokens=parent.cached_tokens if parent else 0,
            tier="l1",
            replica_id=self.replica_id,
            pin_mode=self.kv_pin_mode,
            semantic_boundaries=list(params.get("semantic_boundaries") or []),
            metadata=dict(params.get("metadata") or {}),
        )
        self.contexts[ctx_id] = rec
        if parent is not None:
            parent.children.add(ctx_id)
        else:
            self._materialized_cache[ctx_id] = list(messages)

        # Parse `warm`: normative `"eager" | "lazy" | "none"` OR Stage 0 bool `True/False`
        warm_raw = params.get("warm", "none")
        if isinstance(warm_raw, bool):
            warm_mode = "eager" if warm_raw else "none"
        else:
            warm_mode = str(warm_raw or "none").strip().lower()

        warm_res: dict[str, Any] | None = None
        pin_res: dict[str, Any] | None = None
        if warm_mode == "eager":
            warm_res = await self._upstream_warm_kv(
                rec,
                pin_ttl_ms=pin_ttl_ms,
                tier=pin_tier,
                bpe_boundary_trim=True,
            )
        elif pin_ttl_ms is not None:
            pin_res = await self._upstream_pin_kv(rec, ttl_ms=pin_ttl_ms, tier=pin_tier)

        out: dict[str, Any] = {
            "ctx_id": ctx_id,
            "parent_ctx_id": rec.parent_ctx_id,
            "owner_principal_id": rec.owner_principal_id,
            "deduplicated": False,
            "model": rec.model,
            "token_count": rec.estimated_tokens,
            "cached_tokens": rec.cached_tokens,
            "tier": rec.tier,
            "replica_id": rec.replica_id,
            # Stage 0 compatibility fields
            "depth": rec.depth,
            "estimated_tokens": rec.estimated_tokens,
            "warmed": rec.warmed,
            "pinned": rec.pinned,
            "pin_mode": rec.pin_mode,
            "pinned_until_ms": rec.pinned_until_ms,
        }
        if rec.semantic_boundaries:
            last_b = rec.semantic_boundaries[-1]
            restored = min(rec.cached_tokens, int(last_b.get("prefix_token_estimate", rec.cached_tokens)))
            out["semantic_checkpoint"] = {
                "restored_boundary_id": str(last_b.get("boundary_id", "b_0")),
                "restored_prefix_tokens": restored,
                "re_prefill_tokens": max(0, rec.estimated_tokens - restored),
            }
        if warm_res is not None:
            out["warm"] = warm_res
        if pin_res is not None:
            out["pin"] = pin_res

        self._idempotency_put(conn.principal_id, "ctx.fork", idem_key, out)
        return out

    async def _rpc_ctx_warm(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        ctx_id = str(params.get("ctx_id") or "")
        rec = self.contexts.get(ctx_id)
        if rec is None:
            raise OaspError(ERR_CTX_NOT_FOUND, f"context not found: {ctx_id}", {"ctx_id": ctx_id})
        self._assert_acl(conn.principal_id, rec.owner_principal_id, rec.acl_share_with)
        return await self._upstream_warm_kv(
            rec,
            pin_ttl_ms=params.get("pin_ttl_ms") or params.get("ttl_ms"),
            tier=str(params.get("tier") or "l1"),
            bpe_boundary_trim=bool(params.get("bpe_boundary_trim", True)),
        )

    def _rpc_ctx_inspect(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        ctx_id = str(params.get("ctx_id") or "")
        rec = self.contexts.get(ctx_id)
        if rec is None:
            raise OaspError(ERR_CTX_NOT_FOUND, f"context not found: {ctx_id}", {"ctx_id": ctx_id})
        self._assert_acl(conn.principal_id, rec.owner_principal_id, rec.acl_share_with)
        return {
            # Exact OASP §7.2 required fields
            "ctx_id": rec.ctx_id,
            "parent_ctx_id": rec.parent_ctx_id,
            "owner_principal_id": rec.owner_principal_id,
            "model": rec.model,
            "token_count": rec.estimated_tokens,
            "tier": rec.tier,
            "replica_id": rec.replica_id,
            "pinned_until_ms": rec.pinned_until_ms,
            "children_count": len(rec.children),
            "created_at_ms": rec.created_at_ms,
            # Stage 0 compatibility fields
            "root_ctx_id": self._root_ancestor(ctx_id),
            "depth": rec.depth,
            "children": sorted(rec.children)[:64],
            "delta_message_count": len(rec.delta_messages),
            "turns_count": len(rec.turns),
            "estimated_tokens": rec.estimated_tokens,
            "warmed": rec.warmed,
            "pinned": rec.pinned,
            "pin_mode": rec.pin_mode,
            "prefix_hash": rec.prefix_hash,
        }

    async def _rpc_ctx_pin(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        ctx_id = str(params.get("ctx_id") or "")
        rec = self.contexts.get(ctx_id)
        if rec is None:
            raise OaspError(ERR_CTX_NOT_FOUND, f"context not found: {ctx_id}", {"ctx_id": ctx_id})
        self._assert_acl(conn.principal_id, rec.owner_principal_id, rec.acl_share_with)

        ttl_ms = int(params.get("ttl_ms") or params.get("pin_ttl_ms") or 300_000)
        tier = str(params.get("tier") or "l1").strip().lower()
        if tier not in ("l1", "l1.5", "l2"):
            raise OaspError(ERR_INVALID_PARAMS, f"invalid pin tier: {tier!r}")

        # §4.3 & §7.2: Enforce caller's `max_pinned_tokens` quota (`-32003`)
        ceiling = self.get_principal_ceiling(conn.principal_id)
        cur_pinned = self._principal_pinned_tokens(conn.principal_id, exclude_ctx_id=ctx_id)
        if (cur_pinned + rec.estimated_tokens) > ceiling.max_pinned_tokens:
            raise OaspError(
                ERR_PERMISSION_DENIED,
                "permission_denied",
                {
                    "principal_id": conn.principal_id,
                    "required_ceiling": {
                        "max_pinned_tokens": ceiling.max_pinned_tokens,
                        "requested_tokens": cur_pinned + rec.estimated_tokens,
                    },
                },
            )

        res = await self._upstream_pin_kv(rec, ttl_ms=ttl_ms, tier=tier)
        if self.supports_native_pin:
            rec.pinned = bool(res.get("pinned", True))
        return {
            "ok": True,
            "ctx_id": ctx_id,
            "tier": rec.tier,
            "pinned_until_ms": rec.pinned_until_ms,
            "pinned": rec.pinned,
            "pin_mode": rec.pin_mode,
            "pinned_blocks": int(res.get("pinned_blocks", 0)),
            "pinned_tokens": int(res.get("pinned_tokens", 0)),
        }

    async def _rpc_ctx_unpin(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        ctx_id = str(params.get("ctx_id") or "")
        rec = self.contexts.get(ctx_id)
        if rec is None:
            raise OaspError(ERR_CTX_NOT_FOUND, f"context not found: {ctx_id}", {"ctx_id": ctx_id})
        self._assert_acl(conn.principal_id, rec.owner_principal_id, rec.acl_share_with)
        cascade = bool(params.get("cascade", False))
        res = await self._upstream_unpin_kv(ctx_id, cascade=cascade, invalidate=False)
        for cid in self._collect_subtree(ctx_id, cascade=cascade):
            c = self.contexts.get(cid)
            if c is not None and self._can_access(conn.principal_id, c.owner_principal_id, c.acl_share_with):
                c.pinned = False
                c.pinned_until_ms = 0
        return {
            "ok": True,
            "ctx_id": ctx_id,
            "released": bool(res.get("released", False)),
            "pin_mode": self.kv_pin_mode,
        }

    async def _rpc_ctx_hint(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        ctx_id = str(params.get("ctx_id") or "")
        state = str(params.get("state") or "").strip().lower()
        if state not in ("active", "tool_wait", "prefetch", "cold"):
            raise OaspError(ERR_INVALID_PARAMS, f"invalid ctx.hint state: {state!r}")
        rec = self.contexts.get(ctx_id)
        if rec is None:
            raise OaspError(ERR_CTX_NOT_FOUND, f"context not found: {ctx_id}", {"ctx_id": ctx_id})
        self._assert_acl(conn.principal_id, rec.owner_principal_id, rec.acl_share_with)

        eta_ms = params.get("eta_ms")
        target_tier = params.get("target_tier")
        prev_tier = rec.tier

        up_res = await self._upstream_hint_kv(rec, state, eta_ms=eta_ms, target_tier=target_tier)
        if up_res and up_res.get("ok") and up_res.get("tier"):
            new_tier = str(up_res["tier"])
        elif target_tier in ("l1", "l1.5", "l2", "evicted"):
            new_tier = str(target_tier)
        elif state == "tool_wait":
            new_tier = "l1.5"
        elif state in ("prefetch", "active"):
            new_tier = "l1"
        else:
            new_tier = "l2"

        rec.tier = new_tier
        if prev_tier != new_tier:
            self._broadcast_kv_residency(rec, prev_tier, new_tier)

        return {
            "ok": True,
            "ctx_id": ctx_id,
            "state": state,
            "prev_tier": prev_tier,
            "tier": new_tier,
            "eta_ms": eta_ms,
        }

    def _collect_subtree(
        self,
        ctx_id: str,
        *,
        cascade: bool,
        principal_id: str | None = None,
    ) -> list[str]:
        if ctx_id not in self.contexts:
            return []
        if not cascade:
            return [ctx_id]
        out: list[str] = []
        q: deque[str] = deque([ctx_id])
        seen: set[str] = set()
        while q:
            cur = q.popleft()
            if cur in seen or cur not in self.contexts:
                continue
            rec = self.contexts[cur]
            if principal_id is not None and not self._can_access(
                principal_id, rec.owner_principal_id, rec.acl_share_with
            ):
                continue
            seen.add(cur)
            out.append(cur)
            for ch in sorted(rec.children):
                if ch not in seen:
                    q.append(ch)
        return out

    def _drop_context_local(self, ctx_id: str, *, cascade: bool, principal_id: str | None = None) -> tuple[list[str], int]:
        to_drop = self._collect_subtree(ctx_id, cascade=cascade, principal_id=principal_id)
        freed_tokens = 0
        for cid in to_drop:
            rec = self.contexts.pop(cid, None)
            self._materialized_cache.pop(cid, None)
            self._serialized_prefix_cache.pop(cid, None)
            if rec is not None:
                freed_tokens += rec.estimated_tokens
                if rec.parent_ctx_id and rec.parent_ctx_id in self.contexts:
                    self.contexts[rec.parent_ctx_id].children.discard(cid)
        return to_drop, freed_tokens

    async def _rpc_ctx_drop(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        ctx_id = str(params.get("ctx_id") or "")
        # §7.2: `cascade` defaults to `false`!
        cascade = bool(params.get("cascade", False))
        rec = self.contexts.get(ctx_id)
        if rec is None:
            raise OaspError(ERR_CTX_NOT_FOUND, f"context not found: {ctx_id}", {"ctx_id": ctx_id})
        self._assert_acl(conn.principal_id, rec.owner_principal_id, rec.acl_share_with)

        if self.supports_native_pin:
            await self._upstream_unpin_kv(ctx_id, cascade=cascade, invalidate=True)

        dropped_ids, freed_tokens_est = self._drop_context_local(
            ctx_id, cascade=cascade, principal_id=conn.principal_id
        )
        return {
            "ok": True,
            "deleted": True,
            "ctx_id": ctx_id,
            "cascade": cascade,
            "dropped_ids": dropped_ids,
            "freed_tokens_est": freed_tokens_est,
            # Stage 0 compatibility fields
            "dropped_count": len(dropped_ids),
            "dropped_ctx_ids": dropped_ids[:64],
        }

    async def _rpc_ctx_compose(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        """Experimental non-prefix modular block composition (`oasp.ctx.compose.v1-exp`, §7.3)."""
        blocks = params.get("blocks")
        if not isinstance(blocks, list) or not blocks:
            raise OaspError(ERR_INVALID_PARAMS, "ctx.compose requires non-empty list 'blocks'")
        recompute_ratio = float(params.get("recompute_ratio", 0.15))
        if not (0.0 <= recompute_ratio <= 1.0):
            raise OaspError(ERR_INVALID_PARAMS, "recompute_ratio must be in [0.0, 1.0]")

        merged_msgs: list[dict[str, Any]] = []
        base_model = str(params.get("model") or self.default_model)
        for bid in blocks:
            rec = self.contexts.get(str(bid))
            if rec is None:
                raise OaspError(ERR_CTX_NOT_FOUND, f"block context not found: {bid}", {"ctx_id": str(bid)})
            self._assert_acl(conn.principal_id, rec.owner_principal_id, rec.acl_share_with)
            merged_msgs.extend(self._materialize_messages(rec.ctx_id))
            if not params.get("model"):
                base_model = rec.model

        ctx_id = str(params.get("ctx_id") or f"ctx_cmp_{uuid.uuid4().hex[:10]}")
        toks = estimate_tokens(merged_msgs)
        new_rec = ContextRecord(
            ctx_id=ctx_id,
            parent_ctx_id=None,
            owner_principal_id=conn.principal_id,
            acl_share_with=self._parse_acl(params.get("acl")),
            model=base_model,
            delta_messages=tuple(merged_msgs),
            estimated_tokens=toks,
            tier="l1",
            replica_id=self.replica_id,
        )
        self.contexts[ctx_id] = new_rec
        self._materialized_cache[ctx_id] = list(merged_msgs)
        return {
            "ctx_id": ctx_id,
            "owner_principal_id": conn.principal_id,
            "model": base_model,
            "token_count": toks,
            "source_blocks": [str(b) for b in blocks],
            "experimental": True,
            "profile": "oasp.ctx.compose.v1-exp",
            "recompute_ratio": recompute_ratio,
            "selective_attention_recomputation": True,
            "exact_full_attention_equivalent": False,
        }

    # --- Stage 0 High-Leverage 1-RTT Batch Fan-Out Extension (`ctx.fork_batch`) ---

    async def _rpc_ctx_fork_batch(
        self,
        params: dict[str, Any],
        conn: OaspConnection,
        *,
        emit_event: Any = None,
    ) -> dict[str, Any]:
        """Single-RTT N-way (e.g. 128-way) swarm fan-out with per-child deltas & group policy."""
        t0 = time.monotonic()
        parent_id = str(params.get("parent_ctx_id") or params.get("parent") or "")
        parent = self.contexts.get(parent_id)
        if parent is None:
            raise OaspError(ERR_CTX_NOT_FOUND, f"parent context not found: {parent_id}", {"ctx_id": parent_id})
        self._assert_acl(conn.principal_id, parent.owner_principal_id, parent.acl_share_with)

        children_spec = params.get("children")
        if not isinstance(children_spec, list) or not children_spec:
            raise OaspError(ERR_INVALID_PARAMS, "ctx.fork_batch requires non-empty list 'children'")

        self.telemetry.fork_batches += 1
        self.telemetry.total_forked_children += len(children_spec)

        pin_parent_ttl = params.get("pin_parent_ttl_ms")
        if pin_parent_ttl and self.supports_native_pin:
            await self._upstream_pin_kv(parent, ttl_ms=int(pin_parent_ttl))

        self._get_serialized_prefix_bytes(parent_id)

        execute = bool(params.get("execute", False))
        default_model = str(params.get("model") or parent.model)
        default_max_tokens = int(params.get("max_tokens", 128))
        default_temp = float(params.get("temperature", 0.0))
        policy = str(params.get("group_policy") or "all").lower()
        quorum_k = params.get("quorum_k")
        concurrency = max(1, int(params.get("concurrency", len(children_spec))))

        created: list[tuple[dict[str, Any], ContextRecord]] = []
        for idx, spec in enumerate(children_spec):
            if not isinstance(spec, dict):
                raise OaspError(ERR_INVALID_PARAMS, f"children[{idx}] must be an object")
            delta = normalize_items_to_messages(spec.get("delta") or spec.get("messages") or [])
            cid = str(spec.get("ctx_id") or f"{parent_id}_f{idx:03d}_{uuid.uuid4().hex[:6]}")
            rec = ContextRecord(
                ctx_id=cid,
                parent_ctx_id=parent_id,
                owner_principal_id=conn.principal_id,
                acl_share_with=set(parent.acl_share_with),
                model=str(spec.get("model") or default_model),
                delta_messages=tuple(delta),
                tools=spec.get("tools", parent.tools),
                chat_template_kwargs=spec.get("chat_template_kwargs", parent.chat_template_kwargs),
                cache_salt=str(spec.get("cache_salt", parent.cache_salt)),
                depth=parent.depth + 1,
                estimated_tokens=parent.estimated_tokens + (estimate_tokens(delta) if delta else 0),
                tier=parent.tier,
                replica_id=self.replica_id,
                pin_mode=self.kv_pin_mode,
            )
            self.contexts[cid] = rec
            self._ctx_island[cid] = idx % len(self.upstreams)
            parent.children.add(cid)
            created.append((spec, rec))

        if not execute:
            return {
                "parent_ctx_id": parent_id,
                "count": len(created),
                "children": [
                    {
                        "index": i,
                        "label": spec.get("label", f"child_{i}"),
                        "ctx_id": rec.ctx_id,
                        "estimated_tokens": rec.estimated_tokens,
                    }
                    for i, (spec, rec) in enumerate(created)
                ],
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
                "kv_pin_mode": self.kv_pin_mode,
            }

        gid = str(params.get("group_id") or f"grp_{uuid.uuid4().hex[:10]}")
        grp = GroupRecord(
            group_id=gid,
            owner_principal_id=conn.principal_id,
            policy_raw={"quorum": int(quorum_k)} if policy == "quorum" else policy,
            policy=policy,
            quorum_k=int(quorum_k) if quorum_k is not None else None,
            expected_members=len(created),
            sealed=True,
        )
        self.groups[gid] = grp

        batch_sem = asyncio.Semaphore(concurrency)
        results_by_idx: dict[int, dict[str, Any]] = {}
        task_map: dict[str, tuple[int, asyncio.Task[Any]]] = {}
        first_done_mono: float | None = None
        first_tok_all_ms: list[float] = []

        async def _run_child(idx: int, spec: dict[str, Any], rec: ContextRecord, tid: str) -> None:
            nonlocal first_done_mono
            trec = self.tasks[tid]
            trec.state = "generating"
            c_t0 = time.monotonic()
            try:
                async with batch_sem:
                    resp = await self._upstream_chat_completion(
                        model=rec.model,
                        prefix_ctx_id=parent_id,
                        suffix_messages=list(rec.delta_messages),
                        max_tokens=int(spec.get("max_tokens", default_max_tokens)),
                        temperature=float(spec.get("temperature", default_temp)),
                        tools=rec.tools,
                        chat_template_kwargs=rec.chat_template_kwargs,
                        cache_salt=rec.cache_salt,
                        parent_ctx_id=parent_id,
                        ctx_id=rec.ctx_id,
                        stream=self.stream_upstream,
                        extra_params=spec.get("extra_params"),
                    )
                c_end = time.monotonic()
                if first_done_mono is None:
                    first_done_mono = c_end
                choices = resp.get("choices") or []
                content = ""
                if choices and isinstance(choices[0], dict):
                    content = str((choices[0].get("message") or {}).get("content") or "")
                if content:
                    rec.turns.append({"role": "assistant", "content": content})
                usage = resp.get("usage") or {}
                timing = resp.get("_oasp_timing") or {}
                c_elapsed_ms = round((c_end - c_t0) * 1000.0, 3)
                c_ft_ms = round(float(timing.get("first_token_ms", c_elapsed_ms)), 3)
                # Wall-clock offset from batch start t0 to this child's first token
                c_ft_from_t0_ms = round(((c_t0 - t0) * 1000.0) + c_ft_ms, 3)
                first_tok_all_ms.append(c_ft_from_t0_ms)
                trec.state = "completed"
                trec.finished_at_ms = now_ms()
                trec.done_event.set()
                item = {
                    "index": idx,
                    "label": spec.get("label", f"child_{idx}"),
                    "ctx_id": rec.ctx_id,
                    "task_id": tid,
                    "status": "completed",
                    "content": content,
                    "usage": usage,
                    "first_token_ms": c_ft_ms,
                    "first_token_from_batch_ms": c_ft_from_t0_ms,
                    "decode_ms": round(float(timing.get("decode_ms", 0.0)), 3),
                    "streamed_upstream": bool(timing.get("streamed", False)),
                    "elapsed_ms": c_elapsed_ms,
                }
                trec.result = item
                results_by_idx[idx] = item
                grp.completed_task_ids.append(tid)
                if emit_event:
                    await emit_event("task.completed", {"task_id": tid, "group_id": gid, **item})
            except asyncio.CancelledError:
                trec.state = "cancelled"
                trec.finished_at_ms = now_ms()
                trec.done_event.set()
                grp.cancelled_task_ids.append(tid)
                self.telemetry.tasks_cancelled_total += 1
                results_by_idx[idx] = {
                    "index": idx,
                    "label": spec.get("label", f"child_{idx}"),
                    "ctx_id": rec.ctx_id,
                    "task_id": tid,
                    "status": "cancelled",
                }
                raise
            except Exception as exc:
                trec.state = "failed"
                trec.error = str(exc)
                trec.finished_at_ms = now_ms()
                trec.done_event.set()
                grp.failed_task_ids.append(tid)
                results_by_idx[idx] = {
                    "index": idx,
                    "label": spec.get("label", f"child_{idx}"),
                    "ctx_id": rec.ctx_id,
                    "task_id": tid,
                    "status": "failed",
                    "error": str(exc),
                }

        for idx, (spec, rec) in enumerate(created):
            tid = f"tsk_{uuid.uuid4().hex[:10]}"
            self.telemetry.tasks_submitted_total += 1
            trec = TaskRecord(
                task_id=tid,
                owner_principal_id=conn.principal_id,
                ctx_id=rec.ctx_id,
                group_id=gid,
                model=rec.model,
                events=deque(maxlen=self.replay_capacity_events),
            )
            self.tasks[tid] = trec
            grp.task_ids.append(tid)
            atask = asyncio.create_task(_run_child(idx, spec, rec, tid))
            trec.asyncio_task = atask
            task_map[tid] = (idx, atask)

        pending = {t for _, t in task_map.values()}
        target_successes = (
            1
            if policy == "race"
            else (max(1, int(quorum_k or 1)) if policy == "quorum" else len(pending))
        )

        while pending:
            _done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if policy in ("race", "quorum") and len(grp.completed_task_ids) >= target_successes:
                grp.state = "satisfied"
                grp.winner_task_ids = list(grp.completed_task_ids[:target_successes])
                for pt in pending:
                    if not pt.done():
                        pt.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                pending = set()
                break

        if grp.state == "open":
            grp.state = "satisfied" if len(grp.completed_task_ids) >= target_successes else "failed"
            if grp.state == "satisfied":
                grp.winner_task_ids = list(grp.completed_task_ids)

        total_elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        ordered = [results_by_idx[i] for i in range(len(created))]
        sum_prompt = sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in ordered)
        sum_cached = sum(
            int(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            for r in ordered
        )
        sum_comp = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in ordered)

        sorted_ft = sorted(first_tok_all_ms)
        ft_min = round(sorted_ft[0], 3) if sorted_ft else total_elapsed_ms
        ft_p50 = round(sorted_ft[len(sorted_ft) // 2], 3) if sorted_ft else total_elapsed_ms
        ft_max = round(sorted_ft[-1], 3) if sorted_ft else total_elapsed_ms
        return {
            "parent_ctx_id": parent_id,
            "group_id": gid,
            "group_policy": policy,
            "group_state": grp.state,
            "winner_task_id": grp.winner_task_id,
            "winner_task_ids": list(grp.winner_task_ids),
            "count": len(ordered),
            "completed_count": len(grp.completed_task_ids),
            "cancelled_count": len(grp.cancelled_task_ids),
            "failed_count": len(grp.failed_task_ids),
            "children": ordered,
            "aggregate_usage": {
                "prompt_tokens": sum_prompt,
                "cached_tokens": sum_cached,
                "completion_tokens": sum_comp,
            },
            "first_any_token_ms": ft_min,
            "all_first_token_p50_ms": ft_p50,
            "all_first_token_max_ms": ft_max,
            "first_completion_ms": round(((first_done_mono or time.monotonic()) - t0) * 1000.0, 3),
            "elapsed_ms": total_elapsed_ms,
            "kv_pin_mode": self.kv_pin_mode,
        }

    # --- §8 Task Lifecycle: task.* ---

    async def _rpc_task_submit(
        self,
        params: dict[str, Any],
        conn: OaspConnection,
        *,
        emit_event: Any = None,
    ) -> dict[str, Any]:
        # §6.2 Idempotency deduplication
        idem_key = params.get("idempotency_key")
        cached = self._idempotency_get(conn.principal_id, "task.submit", idem_key)
        if cached is not None:
            orig_tid = cached.get("task_id")
            if orig_tid and orig_tid in self.tasks and conn.transport in ("uds", "ws"):
                orig_trec = self.tasks[orig_tid]
                # §6.2.4: deduplication subscribes calling connection to live `task/event`
                orig_trec.subscribers[conn.conn_id] = (conn, orig_trec.latest_seq)
            cached["deduplicated"] = True
            return cached

        modality = str(params.get("modality") or "llm").strip().lower()
        if modality not in SUPPORTED_MODALITIES:
            raise OaspError(
                ERR_MODALITY_UNSUPPORTED,
                f"modality unsupported: {modality}",
                {"modality": modality, "supported": list(SUPPORTED_MODALITIES)},
            )

        # Group membership & boundary check (§9.2 rule 3 -> `-32014`)
        group_id = params.get("group_id")
        grp: GroupRecord | None = None
        if group_id is not None:
            grp = self.groups.get(str(group_id))
            if grp is None:
                raise OaspError(ERR_GROUP_NOT_FOUND, f"group not found: {group_id}", {"group_id": str(group_id)})
            self._assert_acl(conn.principal_id, grp.owner_principal_id, grp.acl_share_with)
            if (
                grp.sealed
                or grp.state in ("satisfied", "failed", "cancelled")
                or (grp.expected_members is not None and len(grp.task_ids) >= grp.expected_members)
            ):
                raise OaspError(
                    ERR_GROUP_CLOSED,
                    "group_closed",
                    {"group_id": grp.group_id, "state": grp.state if grp.state != "open" else "sealed"},
                )

        # Context lookup & ACL check (§4.2 -> `-32003`)
        ctx_id = params.get("ctx_id")
        raw_delta = params.get("delta") if "delta" in params else params.get("messages")
        delta = normalize_items_to_messages(raw_delta or [])

        rec: ContextRecord | None = None
        prefix_ctx_id: str | None = None
        suffix_msgs: list[dict[str, Any]] | None = None
        full_msgs: list[dict[str, Any]] | None = None
        if ctx_id:
            rec = self.contexts.get(str(ctx_id))
            if rec is None:
                raise OaspError(ERR_CTX_NOT_FOUND, f"context not found: {ctx_id}", {"ctx_id": str(ctx_id)})
            self._assert_acl(conn.principal_id, rec.owner_principal_id, rec.acl_share_with)
            if rec.parent_ctx_id is not None and rec.parent_ctx_id in self.contexts:
                prefix_ctx_id = rec.parent_ctx_id
                suffix_msgs = [*rec.delta_messages, *rec.turns, *delta]
            else:
                prefix_ctx_id = rec.ctx_id
                suffix_msgs = list(delta)
            model = str(params.get("model") or rec.model)
            parent_ctx_id = rec.parent_ctx_id or rec.ctx_id
            tools = (params.get("generation") or {}).get("tools") or params.get("tools", rec.tools)
            ctk = params.get("chat_template_kwargs", rec.chat_template_kwargs)
            cache_salt = str(params.get("cache_salt", rec.cache_salt))
            prompt_tokens = rec.estimated_tokens + (estimate_tokens(delta) if delta else 0)
            uncached_tokens = max(1, prompt_tokens - rec.cached_tokens) if rec.warmed else prompt_tokens
        else:
            if not delta:
                raise OaspError(ERR_INVALID_PARAMS, "task.submit requires ctx_id or non-empty delta")
            full_msgs = list(delta)
            model = str(params.get("model") or self.default_model)
            parent_ctx_id = None
            tools = (params.get("generation") or {}).get("tools") or params.get("tools")
            ctk = params.get("chat_template_kwargs")
            cache_salt = str(params.get("cache_salt") or "")
            prompt_tokens = estimate_tokens(delta, tools)
            uncached_tokens = prompt_tokens

        # Generation & cache policy parsing
        gen = dict(params.get("generation") or {})
        max_out = int(gen.get("max_output_tokens") or params.get("max_tokens") or 128)
        temperature = float(gen.get("temperature", params.get("temperature", 0.0)))
        if gen.get("output_constraint") is not None and not isinstance(gen["output_constraint"], dict):
            raise OaspError(ERR_CONSTRAINT_INVALID, "output_constraint must be an object", {"reason": "not an object"})

        # §13.1.2 Context window overflow check (`-32022`)
        if (prompt_tokens + max_out) > self.context_window:
            raise OaspError(
                ERR_CONTEXT_WINDOW_EXCEEDED,
                "context_window_exceeded",
                {"token_count": prompt_tokens, "context_window": self.context_window},
            )

        # §4.3 Scheduling & privilege ceiling enforcement
        sched_in = params.get("schedule")
        if sched_in is None and grp is not None and grp.default_schedule:
            sched_in = grp.default_schedule
        (
            eff_cls,
            eff_prio,
            preemptible,
            clamped,
            preempt_mode,
            ttft_dl,
            comp_dl,
            dl_policy,
        ) = self._enforce_schedule_ceilings(conn.principal_id, sched_in)

        # Check principal `max_concurrent_tasks`
        ceiling = self.get_principal_ceiling(conn.principal_id)
        active_for_principal = sum(
            1
            for t in self.tasks.values()
            if t.owner_principal_id == conn.principal_id and not t.is_terminal
        )
        if active_for_principal >= ceiling.max_concurrent_tasks:
            raise OaspError(
                ERR_PERMISSION_DENIED,
                "permission_denied",
                {
                    "principal_id": conn.principal_id,
                    "required_ceiling": {"max_concurrent_tasks": ceiling.max_concurrent_tasks},
                },
            )

        # §8.3 Split deadline pre-admission fast-fail (`-32020`) BEFORE allocating any slot!
        test_delay_ms = float(params.get("_test_delay_ms") or 0.0)
        est_ttft_ms = self._estimate_ttft_ms(uncached_tokens, eff_cls, test_delay_ms=test_delay_ms)
        est_comp_ms = est_ttft_ms + max(10, max_out * 2)
        if dl_policy in ("drop_if_missed", "abort_if_missed"):
            if ttft_dl is not None and est_ttft_ms > ttft_dl:
                self.telemetry.deadlines_dropped_total += 1
                raise OaspError(
                    ERR_DEADLINE_UNACHIEVABLE,
                    "deadline_unachievable",
                    {"phase": "admission", "estimated_ms": est_ttft_ms, "deadline_ms": ttft_dl},
                )
            if comp_dl is not None and est_comp_ms > comp_dl:
                self.telemetry.deadlines_dropped_total += 1
                raise OaspError(
                    ERR_DEADLINE_UNACHIEVABLE,
                    "deadline_unachievable",
                    {"phase": "admission", "estimated_ms": est_comp_ms, "deadline_ms": comp_dl},
                )

        # Cache policy (§8.1 & §8.2 defaults)
        cache_in = dict(params.get("cache") or {})
        cache_read = bool(cache_in.get("read", True))
        cache_write = bool(cache_in.get("write", CLASS_DEFAULTS[eff_cls]["cache_write"]))
        cache_pin_ttl = cache_in.get("pin_ttl_ms")
        cache_on_complete = str(cache_in.get("on_complete") or "keep")

        tid = str(params.get("task_id") or f"tsk_{uuid.uuid4().hex[:10]}")
        self.telemetry.tasks_submitted_total += 1
        trec = TaskRecord(
            task_id=tid,
            owner_principal_id=conn.principal_id,
            ctx_id=str(ctx_id) if ctx_id else None,
            group_id=grp.group_id if grp else None,
            model=model,
            modality=modality,
            delta_messages=delta,
            prefix_ctx_id=prefix_ctx_id,
            suffix_messages=suffix_msgs,
            full_messages=full_msgs,
            parent_ctx_id=parent_ctx_id,
            tools=tools,
            chat_template_kwargs=ctk,
            cache_salt=cache_salt,
            acl_share_with=self._parse_acl(params.get("acl")),
            effective_class=eff_cls,
            effective_priority=eff_prio,
            preemptible=preemptible,
            clamped=clamped,
            preemption_mode=preempt_mode,
            ttft_deadline_ms=ttft_dl,
            completion_deadline_ms=comp_dl,
            deadline_policy=dl_policy,
            cache_read=cache_read,
            cache_write=cache_write,
            cache_pin_ttl_ms=int(cache_pin_ttl) if cache_pin_ttl is not None else None,
            cache_on_complete=cache_on_complete,
            max_output_tokens=max_out,
            temperature=temperature,
            extra_params=params.get("extra_params"),
            append_to_ctx=bool(params.get("append_to_ctx", True)),
            estimated_prompt_tokens=prompt_tokens,
            uncached_tokens=uncached_tokens,
            test_delay_ms=test_delay_ms,
            test_fail=bool(params.get("_test_fail", False)),
            test_chunks=max(1, int(params.get("_test_chunks", 1))),
            test_chunk_delay_ms=float(params.get("_test_chunk_delay_ms") or 0.0),
            replica_id=self.replica_id,
            events=deque(maxlen=self.replay_capacity_events),
        )
        self.tasks[tid] = trec

        if conn.transport in ("uds", "ws"):
            trec.subscribers[conn.conn_id] = (conn, 0)

        if grp is not None:
            grp.task_ids.append(tid)
            if conn.transport in ("uds", "ws"):
                grp.subscribers[conn.conn_id] = conn
            # §9.2 rule 1: fixed `expected_members` auto-seals on N-th member!
            if grp.expected_members is not None and len(grp.task_ids) >= grp.expected_members:
                grp.sealed = True

        # Emit initial `task.queued` event (seq=1)
        self._emit_task_event(
            trec,
            "task.queued",
            {"effective_schedule": trec.effective_schedule_dict(), "estimated_ttft_ms": est_ttft_ms},
        )
        self._waiting_task_ids.append(tid)
        self._wake_scheduler()

        admission_result = {
            "task_id": tid,
            "ctx_id": trec.ctx_id,
            "group_id": trec.group_id,
            "replica_id": trec.replica_id,
            "state": "queued",
            "status": "queued",
            "deduplicated": False,
            "effective_schedule": trec.effective_schedule_dict(),
            "estimated_ttft_ms": est_ttft_ms,
        }
        self._idempotency_put(conn.principal_id, "task.submit", idem_key, admission_result)

        # Streaming transports (UDS/WS) return immediate normative admission result;
        # stateless HTTP defaults to wait=True for Stage 0 compatibility unless wait=False!
        default_wait = conn.transport == "http"
        wait_complete = bool(params.get("wait", default_wait))
        if not wait_complete:
            return admission_result

        await trec.done_event.wait()
        if trec.state == "completed" and trec.result is not None:
            return dict(trec.result)
        if trec.state == "deadline_missed":
            raise OaspError(
                ERR_DEADLINE_UNACHIEVABLE,
                "deadline_unachievable",
                {"phase": "decode", "deadline_ms": trec.completion_deadline_ms},
            )
        if trec.state == "cancelled":
            return {"task_id": tid, "state": "cancelled", "status": "cancelled"}
        raise OaspError(ERR_INTERNAL_ERROR, trec.error or "task failed")

    async def _rpc_task_submit_batch(
        self,
        params: dict[str, Any],
        conn: OaspConnection,
        *,
        emit_event: Any = None,
    ) -> dict[str, Any]:
        """Stage 0 single-RTT multi-turn follow-up across N existing child contexts."""
        t0 = time.monotonic()
        tasks_spec = params.get("tasks")
        if not isinstance(tasks_spec, list) or not tasks_spec:
            raise OaspError(ERR_INVALID_PARAMS, "task.submit_batch requires non-empty 'tasks'")
        concurrency = max(1, int(params.get("concurrency", len(tasks_spec))))
        default_max_tokens = int(params.get("max_tokens", 128))
        default_temp = float(params.get("temperature", 0.0))
        sem = asyncio.Semaphore(concurrency)

        async def _one(idx: int, spec: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                sub = dict(spec)
                sub.setdefault("max_tokens", default_max_tokens)
                sub.setdefault("temperature", default_temp)
                sub["wait"] = True
                res = await self._rpc_task_submit(sub, conn, emit_event=emit_event)
                res["index"] = idx
                return res

        results = await asyncio.gather(
            *[_one(i, s) for i, s in enumerate(tasks_spec)],
            return_exceptions=True,
        )
        items: list[dict[str, Any]] = []
        for idx, r in enumerate(results):
            if isinstance(r, Exception):
                items.append({"index": idx, "status": "failed", "error": str(r)})
            else:
                items.append(r)

        sum_prompt = sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in items)
        sum_cached = sum(
            int(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            for r in items
        )
        sum_comp = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in items)

        ft_vals = sorted(
            float(r["first_token_ms"])
            for r in items
            if isinstance(r.get("first_token_ms"), (int, float))
        )
        return {
            "count": len(items),
            "results": items,
            "aggregate_usage": {
                "prompt_tokens": sum_prompt,
                "cached_tokens": sum_cached,
                "completion_tokens": sum_comp,
            },
            "first_token_p50_ms": round(ft_vals[len(ft_vals) // 2], 3) if ft_vals else 0.0,
            "first_token_max_ms": round(ft_vals[-1], 3) if ft_vals else 0.0,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
        }

    async def _rpc_task_reprioritize(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        tid = str(params.get("task_id") or "")
        trec = self.tasks.get(tid)
        if trec is None:
            raise OaspError(ERR_TASK_NOT_FOUND, f"task not found: {tid}", {"task_id": tid})
        self._assert_acl(conn.principal_id, trec.owner_principal_id, trec.acl_share_with)

        sched_update = {
            "class": params.get("class", trec.effective_class),
            "priority": params.get("priority", trec.effective_priority),
            "preemptible": params.get("preemptible", trec.preemptible),
            "preemption_mode": trec.preemption_mode,
            "ttft_deadline_ms": params.get("ttft_deadline_ms", trec.ttft_deadline_ms),
            "completion_deadline_ms": params.get("completion_deadline_ms", trec.completion_deadline_ms),
            "deadline_policy": trec.deadline_policy,
        }
        eff_cls, eff_prio, preemptible, clamped, _pm, ttft_dl, comp_dl, _dlp = (
            self._enforce_schedule_ceilings(conn.principal_id, sched_update)
        )
        trec.effective_class = eff_cls
        trec.effective_priority = eff_prio
        trec.preemptible = preemptible
        trec.clamped = clamped
        trec.ttft_deadline_ms = ttft_dl
        trec.completion_deadline_ms = comp_dl

        if trec.upstream_req_id:
            await self._upstream_sched_call(
                "/internal/oasp/reprioritize",
                {"request_id": trec.upstream_req_id, "oasp_priority": eff_prio},
            )
        if not trec.is_terminal:
            self._emit_task_event(
                trec,
                "task.reprioritized",
                {"effective_schedule": trec.effective_schedule_dict()},
            )
        return {
            "ok": True,
            "task_id": tid,
            "state": trec.state,
            "effective_schedule": trec.effective_schedule_dict(),
        }

    async def _rpc_task_cancel(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        tid = str(params.get("task_id") or "")
        trec = self.tasks.get(tid)
        if trec is None:
            raise OaspError(ERR_TASK_NOT_FOUND, f"task not found: {tid}", {"task_id": tid})
        self._assert_acl(conn.principal_id, trec.owner_principal_id, trec.acl_share_with)

        reason = str(params.get("reason") or "client_cancelled")
        # §8.5: Calls on an already-terminal task MUST be idempotent and MUST NOT emit duplicate events!
        if trec.is_terminal:
            return {"task_id": tid, "cancelled": False, "state": trec.state}

        did_cancel = self._cancel_task_internal(tid, reason=reason)
        if trec.asyncio_task is not None and not trec.asyncio_task.done():
            try:
                await trec.asyncio_task
            except (asyncio.CancelledError, Exception):
                pass
        if trec.group_id and trec.group_id in self.groups:
            self._on_group_member_terminal(self.groups[trec.group_id], trec)
        return {"task_id": tid, "cancelled": did_cancel, "state": trec.state}

    def _rpc_task_attach(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Atomic bounded replay-to-live handoff (§6.3)."""
        tid = str(params.get("task_id") or "")
        trec = self.tasks.get(tid)
        if trec is None:
            raise OaspError(ERR_TASK_NOT_FOUND, f"task not found: {tid}", {"task_id": tid})
        self._assert_acl(conn.principal_id, trec.owner_principal_id, trec.acl_share_with)

        if trec.finished_at_ms > 0 and (now_ms() - trec.finished_at_ms) > self.replay_ttl_ms:
            raise OaspError(ERR_TASK_NOT_FOUND, f"task replay expired: {tid}", {"task_id": tid})

        after_seq = int(params.get("after_seq", 0))
        if after_seq < 0:
            raise OaspError(ERR_INVALID_PARAMS, "after_seq must be >= 0")

        latest = trec.latest_seq
        earliest = trec.events[0]["seq"] if trec.events else (latest + 1)

        # §6.3 rule 3: Cursor expiration check -> `-32013` with `{earliest_seq, latest_seq}`
        if latest > 0 and (
            (after_seq > 0 and after_seq + 1 < earliest)
            or (after_seq == 0 and earliest > 1)
        ):
            raise OaspError(
                ERR_REPLAY_CURSOR_EXPIRED,
                "replay_cursor_expired",
                {"earliest_seq": earliest, "latest_seq": latest},
            )

        # §6.3 rule 4: Atomic snapshot + live watermark registration (zero await!)
        replay_events = [ev for ev in trec.events if after_seq < ev["seq"] <= latest]
        if conn.transport in ("uds", "ws"):
            trec.subscribers[conn.conn_id] = (conn, latest)

        result = {
            "task_id": tid,
            "state": trec.state,
            "replayed": len(replay_events),
            "earliest_seq": earliest,
            "latest_seq": latest,
        }
        followups = [
            {"jsonrpc": "2.0", "method": "task/event", "params": ev}
            for ev in replay_events
        ]
        return result, followups

    async def _rpc_task_pause(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        """L2 `oasp.cluster.v1` mid-flight pause with host-memory L1.5 retention."""
        tid = str(params.get("task_id") or "")
        trec = self.tasks.get(tid)
        if trec is None:
            raise OaspError(ERR_TASK_NOT_FOUND, f"task not found: {tid}", {"task_id": tid})
        self._assert_acl(conn.principal_id, trec.owner_principal_id, trec.acl_share_with)
        if trec.is_terminal:
            return {"ok": False, "task_id": tid, "state": trec.state, "paused": False}

        keep_kv = str(params.get("keep_kv") or "l1.5")
        if keep_kv not in ("l1.5", "drop"):
            raise OaspError(ERR_INVALID_PARAMS, f"invalid keep_kv: {keep_kv!r}")

        trec.paused = True
        if tid in self._waiting_task_ids:
            self._waiting_task_ids.remove(tid)
        if trec.upstream_req_id:
            await self._upstream_sched_call(
                "/internal/oasp/pause",
                {"request_id": trec.upstream_req_id, "keep_kv": keep_kv},
            )
        if trec.asyncio_task is not None and not trec.asyncio_task.done():
            trec.asyncio_task.cancel()
            try:
                await trec.asyncio_task
            except (asyncio.CancelledError, Exception):
                pass
        trec.state = "preempted"
        self.telemetry.preemptions_total += 1
        self._emit_task_event(trec, "task.preempted", {"keep_kv": keep_kv})
        return {"ok": True, "task_id": tid, "state": "preempted", "keep_kv": keep_kv, "paused": True}

    async def _rpc_task_resume(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        """L2 `oasp.cluster.v1` resume previously paused task."""
        tid = str(params.get("task_id") or "")
        trec = self.tasks.get(tid)
        if trec is None:
            raise OaspError(ERR_TASK_NOT_FOUND, f"task not found: {tid}", {"task_id": tid})
        self._assert_acl(conn.principal_id, trec.owner_principal_id, trec.acl_share_with)
        if trec.is_terminal:
            return {"ok": False, "task_id": tid, "state": trec.state, "resumed": False}

        trec.paused = False
        if trec.upstream_req_id:
            await self._upstream_sched_call(
                "/internal/oasp/resume",
                {"request_id": trec.upstream_req_id, "oasp_priority": trec.effective_priority},
            )
        trec.state = "queued"
        self._emit_task_event(trec, "task.resumed", {})
        if tid not in self._waiting_task_ids:
            self._waiting_task_ids.append(tid)
        self._wake_scheduler()
        return {"ok": True, "task_id": tid, "state": "queued", "resumed": True}

    # --- §9 Correlated Task Groups: group.* ---

    def _rpc_group_create(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        idem_key = params.get("idempotency_key")
        cached = self._idempotency_get(conn.principal_id, "group.create", idem_key)
        if cached is not None:
            cached["deduplicated"] = True
            return cached

        policy_raw = params.get("policy", "all")
        if isinstance(policy_raw, dict):
            if "quorum" not in policy_raw or int(policy_raw["quorum"]) < 1:
                raise OaspError(ERR_INVALID_PARAMS, "quorum policy requires {'quorum': k >= 1}")
            policy = "quorum"
            quorum_k = int(policy_raw["quorum"])
        else:
            policy = str(policy_raw).strip().lower()
            if policy not in ("all", "race", "quorum"):
                raise OaspError(ERR_INVALID_PARAMS, f"unsupported group policy: {policy!r}")
            quorum_k = params.get("quorum_k")
            if policy == "quorum":
                if quorum_k is None or int(quorum_k) < 1:
                    raise OaspError(ERR_INVALID_PARAMS, "quorum policy requires quorum_k >= 1")
                quorum_k = int(quorum_k)
                policy_raw = {"quorum": quorum_k}

        exp_members = params.get("expected_members")
        if exp_members is not None:
            exp_members = int(exp_members)
            if exp_members < 1:
                raise OaspError(ERR_INVALID_PARAMS, "expected_members must be >= 1")

        shared_ctx_id = params.get("shared_ctx_id")
        if shared_ctx_id is not None:
            srec = self.contexts.get(str(shared_ctx_id))
            if srec is None:
                raise OaspError(
                    ERR_CTX_NOT_FOUND,
                    f"shared_ctx_id not found: {shared_ctx_id}",
                    {"ctx_id": str(shared_ctx_id)},
                )
            self._assert_acl(conn.principal_id, srec.owner_principal_id, srec.acl_share_with)

        gid = str(params.get("group_id") or f"grp_{uuid.uuid4().hex[:10]}")
        grp = GroupRecord(
            group_id=gid,
            owner_principal_id=conn.principal_id,
            policy_raw=policy_raw,
            policy=policy,
            quorum_k=quorum_k,
            expected_members=exp_members,
            shared_ctx_id=str(shared_ctx_id) if shared_ctx_id else None,
            straggler_boost=bool(params.get("straggler_boost", False)),
            max_concurrency=int(params["max_concurrency"]) if params.get("max_concurrency") else None,
            deadline_ms=int(params["deadline_ms"]) if params.get("deadline_ms") else None,
            default_schedule=params.get("default_schedule"),
            cancel_on_fail=bool(params.get("cancel_on_fail", True)),
            acl_share_with=self._parse_acl(params.get("acl")),
        )
        if conn.transport in ("uds", "ws"):
            grp.subscribers[conn.conn_id] = conn
        self.groups[gid] = grp

        out = {
            "group_id": gid,
            "policy": policy_raw,
            "expected_members": grp.expected_members,
            "sealed": grp.sealed,
            "shared_ctx_id": grp.shared_ctx_id,
            "deduplicated": False,
            # Stage 0 compatibility fields
            "quorum_k": grp.quorum_k,
            "state": grp.state,
        }
        self._idempotency_put(conn.principal_id, "group.create", idem_key, out)
        return out

    def _rpc_group_seal(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        gid = str(params.get("group_id") or "")
        grp = self.groups.get(gid)
        if grp is None:
            raise OaspError(ERR_GROUP_NOT_FOUND, f"group not found: {gid}", {"group_id": gid})
        self._assert_acl(conn.principal_id, grp.owner_principal_id, grp.acl_share_with)
        if conn.transport in ("uds", "ws"):
            grp.subscribers[conn.conn_id] = conn

        grp.sealed = True
        self._evaluate_group_state(grp)
        status = self._rpc_group_status({"group_id": gid}, conn)
        status["total_members"] = len(grp.task_ids)
        return status

    def _rpc_group_status(
        self, params: dict[str, Any], conn: OaspConnection
    ) -> dict[str, Any]:
        gid = str(params.get("group_id") or "")
        grp = self.groups.get(gid)
        if grp is None:
            raise OaspError(ERR_GROUP_NOT_FOUND, f"group not found: {gid}", {"group_id": gid})
        self._assert_acl(conn.principal_id, grp.owner_principal_id, grp.acl_share_with)
        active = sum(
            1 for tid in grp.task_ids if tid in self.tasks and not self.tasks[tid].is_terminal
        )
        return {
            # Exact OASP §9.1 fields
            "group_id": grp.group_id,
            "policy": grp.policy_raw,
            "state": grp.state,
            "expected_members": grp.expected_members,
            "sealed": grp.sealed,
            "total": len(grp.task_ids),
            "active": active,
            "completed": len(grp.completed_task_ids),
            "failed": len(grp.failed_task_ids),
            "cancelled": len(grp.cancelled_task_ids),
            "winner_task_ids": list(grp.winner_task_ids),
            # Stage 0 compatibility fields
            "quorum_k": grp.quorum_k,
            "winner_task_id": grp.winner_task_id,
            "task_count": len(grp.task_ids),
            "completed_task_ids": list(grp.completed_task_ids),
            "failed_task_ids": list(grp.failed_task_ids),
            "cancelled_task_ids": list(grp.cancelled_task_ids),
        }

    async def _rpc_group_cancel(
        self,
        params: dict[str, Any],
        conn: OaspConnection,
        *,
        emit_event: Any = None,
    ) -> dict[str, Any]:
        gid = str(params.get("group_id") or "")
        grp = self.groups.get(gid)
        if grp is None:
            raise OaspError(ERR_GROUP_NOT_FOUND, f"group not found: {gid}", {"group_id": gid})
        self._assert_acl(conn.principal_id, grp.owner_principal_id, grp.acl_share_with)
        reason = str(params.get("reason") or "group_cancelled")

        cancelled_ids: list[str] = []
        to_await: list[asyncio.Task[Any]] = []
        for tid in grp.task_ids:
            trec = self.tasks.get(tid)
            if trec and not trec.is_terminal:
                if self._cancel_task_internal(tid, reason=reason):
                    cancelled_ids.append(tid)
                    if tid not in grp.cancelled_task_ids:
                        grp.cancelled_task_ids.append(tid)
                if trec.asyncio_task and not trec.asyncio_task.done():
                    to_await.append(trec.asyncio_task)
        if to_await:
            await asyncio.gather(*to_await, return_exceptions=True)

        grp.state = "cancelled"
        grp.sealed = True
        self._emit_group_event(
            grp, "group.cancelled", {"reason": reason, "cancelled_task_ids": cancelled_ids}
        )
        if emit_event:
            await emit_event("group.cancelled", {"group_id": gid, "cancelled_task_ids": cancelled_ids})
        return {
            "group_id": gid,
            "state": grp.state,
            "cancelled_task_ids": cancelled_ids,
        }

    # ------------------------------------------------------------------
    # Stats & KV Stats Endpoint Payloads
    # ------------------------------------------------------------------

    async def build_stats(self) -> dict[str, Any]:
        up_pin_stats: dict[str, Any] | None = None
        if self.supports_native_pin:
            try:
                st, _, body = await self.upstream.request(
                    "GET", "/internal/kv/pin_stats", timeout=3.0
                )
                if st == 200:
                    up_pin_stats = json.loads(body.decode("utf-8"))
            except Exception:
                up_pin_stats = None

        t = self.telemetry
        req_ratio = (t.raw_req_bytes / t.wire_req_bytes) if t.wire_req_bytes > 0 else 1.0
        resp_ratio = (t.raw_resp_bytes / t.wire_resp_bytes) if t.wire_resp_bytes > 0 else 1.0
        tot_raw = t.raw_req_bytes + t.raw_resp_bytes
        tot_wire = t.wire_req_bytes + t.wire_resp_bytes
        tot_ratio = (tot_raw / tot_wire) if tot_wire > 0 else 1.0

        active_pins = (
            int(up_pin_stats.get("active_pins", 0))
            if isinstance(up_pin_stats, dict)
            else sum(1 for c in self.contexts.values() if c.pinned)
        )

        return {
            "ok": True,
            "protocol": PROTOCOL_VERSION,
            "engine_epoch_id": self.engine_epoch_id,
            "kv_pin_mode": self.kv_pin_mode,
            "supports_native_pin": self.supports_native_pin,
            "supports_native_scheduler": self.supports_native_scheduler,
            "available_codecs": self.codecs.available_codecs,
            "zstd_backend": self.codecs.zstd_backend,
            "zstd_dict_loaded": self.codecs.zstd_dict_loaded,
            "zstd_dict_id": self.codecs.zstd_dict_id,
            "br_backend": self.codecs.br_backend,
            "raw_req_bytes": t.raw_req_bytes,
            "wire_req_bytes": t.wire_req_bytes,
            "raw_resp_bytes": t.raw_resp_bytes,
            "wire_resp_bytes": t.wire_resp_bytes,
            "req_compression_ratio": round(req_ratio, 4),
            "resp_compression_ratio": round(resp_ratio, 4),
            "compression_ratio": round(tot_ratio, 4),
            "active_contexts": len(self.contexts),
            "active_pins": active_pins,
            "active_groups": len(self.groups),
            "active_slots": self._active_slots,
            "max_slots": self.max_slots,
            "fork_batches": t.fork_batches,
            "total_forked_children": t.total_forked_children,
            "rpc_calls_total": t.rpc_calls_total,
            "openai_proxy_calls_total": t.openai_proxy_calls_total,
            "ws_sessions_total": t.ws_sessions_total,
            "uds_sessions_total": t.uds_sessions_total,
            "tasks_submitted_total": t.tasks_submitted_total,
            "tasks_cancelled_total": t.tasks_cancelled_total,
            "preemptions_total": t.preemptions_total,
            "deadlines_dropped_total": t.deadlines_dropped_total,
            "starvation_promotions_total": t.starvation_promotions_total,
            "upstream_pin_stats": up_pin_stats,
        }

    # ------------------------------------------------------------------
    # Transport 1: Same-Host Unix Domain Socket (`oasp+uds`, NDJSON, 0600, SO_PEERCRED)
    # ------------------------------------------------------------------

    async def _handle_uds_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.telemetry.uds_sessions_total += 1
        principal_id = resolve_uds_peer_principal(writer)
        conn = OaspConnection(
            transport="uds",
            principal_id=principal_id,
            writer=writer,
            codecs=self.codecs,
            telemetry=self.telemetry,
            require_hello=True,
        )
        self._active_connections[conn.conn_id] = conn
        in_flight: set[asyncio.Task[Any]] = set()

        async def _dispatch_async(req_id: Any, method: str, params: dict[str, Any], is_notif: bool) -> None:
            try:
                res, followups = await self.dispatch_rpc(method, params, conn=conn)
                if not is_notif:
                    conn.send_obj({"jsonrpc": "2.0", "id": req_id, "result": res})
                for f in followups:
                    conn.send_obj(f)
            except OaspError as err:
                if not is_notif:
                    conn.send_obj({"jsonrpc": "2.0", "id": req_id, "error": err.to_dict()})
            except Exception as exc:
                if not is_notif:
                    conn.send_obj(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": OaspError(ERR_INTERNAL_ERROR, str(exc)).to_dict(),
                        }
                    )

        try:
            while True:
                try:
                    line = await reader.readline()
                except ValueError:
                    conn.send_obj(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": OaspError(ERR_INVALID_REQUEST, "frame exceeds max_frame_bytes").to_dict(),
                        }
                    )
                    break
                if not line:
                    break
                if len(line) > MAX_UDS_FRAME_BYTES:
                    conn.send_obj(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": OaspError(ERR_INVALID_REQUEST, "frame exceeds 16 MiB").to_dict(),
                        }
                    )
                    continue
                self.telemetry.wire_req_bytes += len(line)
                self.telemetry.raw_req_bytes += len(line)

                try:
                    obj = json.loads(line)
                except Exception as exc:
                    conn.send_obj(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": OaspError(ERR_PARSE_ERROR, str(exc)).to_dict(),
                        }
                    )
                    continue

                if not isinstance(obj, dict) or obj.get("jsonrpc") != "2.0":
                    conn.send_obj(
                        {
                            "jsonrpc": "2.0",
                            "id": obj.get("id") if isinstance(obj, dict) else None,
                            "error": OaspError(ERR_INVALID_REQUEST, "invalid JSON-RPC 2.0 frame").to_dict(),
                        }
                    )
                    continue

                is_notif = "id" not in obj
                req_id = obj.get("id")
                method = obj.get("method")
                params = obj.get("params") if "params" in obj else {}
                if not isinstance(method, str) or not isinstance(params, dict):
                    if not is_notif:
                        conn.send_obj(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": OaspError(ERR_INVALID_REQUEST, "invalid method/params").to_dict(),
                            }
                        )
                    continue

                # Ultra-fast synchronous inline path (sub-100 µs RTT + atomic `task.attach`!)
                if method in self._SYNC_METHODS:
                    try:
                        res, followups = self._dispatch_sync_rpc(method, params, conn)
                        if not is_notif:
                            conn.send_obj({"jsonrpc": "2.0", "id": req_id, "result": res})
                        for f in followups:
                            conn.send_obj(f)
                    except OaspError as err:
                        if not is_notif:
                            conn.send_obj({"jsonrpc": "2.0", "id": req_id, "error": err.to_dict()})
                    except Exception as exc:
                        if not is_notif:
                            conn.send_obj(
                                {
                                    "jsonrpc": "2.0",
                                    "id": req_id,
                                    "error": OaspError(ERR_INTERNAL_ERROR, str(exc)).to_dict(),
                                }
                            )
                else:
                    # Full-duplex multiplexed pipelining for async methods
                    t = asyncio.create_task(_dispatch_async(req_id, method, params, is_notif))
                    in_flight.add(t)
                    t.add_done_callback(in_flight.discard)

                if writer.transport is not None and writer.transport.get_write_buffer_size() > 65536:
                    await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            conn.closed = True
            conn.stop_telemetry()
            self._active_connections.pop(conn.conn_id, None)
            for t in list(in_flight):
                if not t.done():
                    t.cancel()
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Transport 2 & 3: HTTP/1.1 Keep-Alive & RFC 6455 WebSocket (`/v1/oasp/ws`)
    # ------------------------------------------------------------------

    async def _send_http_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: Any,
        *,
        accept_encoding: str = "",
        use_zstd_dict: bool = False,
        keep_alive: bool = True,
        track_telemetry: bool = True,
    ) -> None:
        raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        chosen_enc = self.codecs.negotiate_accept_encoding(accept_encoding)
        wire_body = (
            self.codecs.compress(raw_bytes, chosen_enc, use_dict=use_zstd_dict)
            if chosen_enc != "identity"
            else raw_bytes
        )
        if track_telemetry:
            self.telemetry.raw_resp_bytes += len(raw_bytes)
            self.telemetry.wire_resp_bytes += len(wire_body)

        reason = {200: "OK", 400: "Bad Request", 403: "Forbidden", 404: "Not Found", 500: "Internal Server Error"}.get(
            status, "OK"
        )
        hdrs = [
            f"HTTP/1.1 {status} {reason}",
            "Content-Type: application/json",
            f"Content-Length: {len(wire_body)}",
            "Vary: Accept-Encoding",
            f"X-OASP-Pin-Mode: {self.kv_pin_mode}",
            f"X-OASP-Epoch: {self.engine_epoch_id}",
            f"Connection: {'keep-alive' if keep_alive else 'close'}",
        ]
        if chosen_enc != "identity":
            hdrs.append(f"Content-Encoding: {chosen_enc}")
        if self.upstream_data_origin:
            hdrs.append(f"X-OASP-Data-Origin: {self.upstream_data_origin}")
        writer.write(("\r\n".join(hdrs) + "\r\n\r\n").encode("latin-1") + wire_body)
        await writer.drain()

    async def _handle_http_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        set_tcp_nodelay(writer)
        try:
            while True:
                start_line, headers, body, _ = await read_http_message(
                    reader, is_response=False, timeout=900.0
                )
                if not start_line:
                    break
                parts = start_line.split(" ")
                if len(parts) < 2:
                    break
                method, raw_target = parts[0].upper(), parts[1]
                path = urllib.parse.urlsplit(raw_target).path
                keep_alive = headers.get("connection", "").lower() != "close"
                accept_enc = headers.get("accept-encoding", "")
                use_dict = headers.get("x-oasp-zstd-dict", "").strip() in ("1", "true", "yes")
                principal_id = self.resolve_http_principal(headers)

                # WebSocket Upgrade on `/v1/oasp/ws`
                if (
                    method == "GET"
                    and path == "/v1/oasp/ws"
                    and "websocket" in headers.get("upgrade", "").lower()
                ):
                    await self._handle_websocket(reader, writer, headers, principal_id)
                    return

                # Telemetry & Health endpoints (do NOT pollute wire telemetry counters!)
                if method == "GET" and path == "/v1/oasp/stats":
                    stats = await self.build_stats()
                    await self._send_http_json(
                        writer, 200, stats, accept_encoding=accept_enc, keep_alive=keep_alive, track_telemetry=False
                    )
                    if not keep_alive:
                        break
                    continue

                if method == "GET" and path == "/v1/oasp/kv/stats":
                    stats = await self.build_stats()
                    kv_payload = {
                        "ok": True,
                        "kv_pin_mode": self.kv_pin_mode,
                        "active_contexts": len(self.contexts),
                        "active_pins": stats["active_pins"],
                        "kv_occupancy": self._build_engine_state_sync()["replicas"][0]["kv_occupancy"],
                        "upstream_pin_stats": stats["upstream_pin_stats"],
                    }
                    await self._send_http_json(
                        writer, 200, kv_payload, accept_encoding=accept_enc, keep_alive=keep_alive, track_telemetry=False
                    )
                    if not keep_alive:
                        break
                    continue

                if method == "POST" and path == "/v1/oasp/stats/reset":
                    self.telemetry.reset()
                    await self._send_http_json(
                        writer, 200, {"ok": True}, accept_encoding=accept_enc, keep_alive=keep_alive, track_telemetry=False
                    )
                    if not keep_alive:
                        break
                    continue

                if method == "GET" and path in ("/health", "/v1/oasp/health"):
                    await self._send_http_json(
                        writer,
                        200,
                        {
                            "ok": True,
                            "protocol": PROTOCOL_VERSION,
                            "engine_epoch_id": self.engine_epoch_id,
                            "kv_pin_mode": self.kv_pin_mode,
                            "supports_native_scheduler": self.supports_native_scheduler,
                            "codecs": self.codecs.available_codecs,
                            "zstd_dict_loaded": self.codecs.zstd_dict_loaded,
                            "uds_path": self.uds_path,
                        },
                        accept_encoding=accept_enc,
                        keep_alive=keep_alive,
                        track_telemetry=False,
                    )
                    if not keep_alive:
                        break
                    continue

                if method == "GET" and path == "/v1/models":
                    st, _, ubody = await self.upstream.request("GET", "/v1/models", timeout=10.0)
                    parsed = json.loads(ubody.decode("utf-8")) if st == 200 else {"data": []}
                    await self._send_http_json(
                        writer, st, parsed, accept_encoding=accept_enc, keep_alive=keep_alive, track_telemetry=False
                    )
                    if not keep_alive:
                        break
                    continue

                # Decode request body (multi-codec: zstd / zstd+dict / br / gzip / identity)
                wire_req_len = len(body)
                content_enc = headers.get("content-encoding", "")
                try:
                    raw_body = self.codecs.decompress(body, content_enc) if body else b""
                except Exception as exc:
                    await self._send_http_json(
                        writer,
                        400,
                        {"error": f"request decompression failed ({content_enc}): {exc}"},
                        accept_encoding=accept_enc,
                        keep_alive=keep_alive,
                        track_telemetry=False,
                    )
                    if not keep_alive:
                        break
                    continue

                self.telemetry.wire_req_bytes += wire_req_len
                self.telemetry.raw_req_bytes += len(raw_body)

                http_conn = OaspConnection(
                    transport="http",
                    principal_id=principal_id,
                    require_hello=False,
                )

                if method == "POST" and path == "/v1/oasp/rpc":
                    resp_obj = await self._handle_rpc_http(raw_body, http_conn)
                    await self._send_http_json(
                        writer, 200, resp_obj, accept_encoding=accept_enc, use_zstd_dict=use_dict, keep_alive=keep_alive
                    )
                elif method == "POST" and path == "/v1/chat/completions":
                    st, resp_obj = await self._handle_openai_chat(raw_body, http_conn)
                    await self._send_http_json(
                        writer, st, resp_obj, accept_encoding=accept_enc, use_zstd_dict=use_dict, keep_alive=keep_alive
                    )
                elif method == "POST" and path == "/v1/responses":
                    st, resp_obj = await self._handle_openai_responses(raw_body, http_conn)
                    await self._send_http_json(
                        writer, st, resp_obj, accept_encoding=accept_enc, use_zstd_dict=use_dict, keep_alive=keep_alive
                    )
                else:
                    await self._send_http_json(
                        writer,
                        404,
                        {"error": f"not found: {method} {path}"},
                        accept_encoding=accept_enc,
                        keep_alive=keep_alive,
                        track_telemetry=False,
                    )

                if not keep_alive:
                    break
        except (asyncio.TimeoutError, ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _handle_single_rpc_obj(
        self, obj: Any, conn: OaspConnection, *, emit_event: Any = None
    ) -> dict[str, Any] | None:
        if not isinstance(obj, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": OaspError(ERR_INVALID_REQUEST, "request must be object").to_dict(),
            }
        is_notif = "id" not in obj
        req_id = obj.get("id")
        method = obj.get("method")
        params = obj.get("params") if "params" in obj else {}
        if not isinstance(method, str) or not isinstance(params, dict):
            if is_notif:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": OaspError(ERR_INVALID_REQUEST, "invalid method/params").to_dict(),
            }
        try:
            result, _followups = await self.dispatch_rpc(method, params, conn=conn, emit_event=emit_event)
            if is_notif:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except OaspError as err:
            if is_notif:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "error": err.to_dict()}
        except Exception as exc:
            if is_notif:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": OaspError(ERR_INTERNAL_ERROR, str(exc)).to_dict(),
            }

    async def _handle_rpc_http(self, raw_body: bytes, conn: OaspConnection) -> Any:
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": None, "error": OaspError(ERR_PARSE_ERROR, str(exc)).to_dict()}
        if isinstance(parsed, list):
            out = await asyncio.gather(*[self._handle_single_rpc_obj(item, conn) for item in parsed])
            return [r for r in out if r is not None]
        res = await self._handle_single_rpc_obj(parsed, conn)
        return res if res is not None else {"ok": True}

    async def _handle_openai_chat(
        self, raw_body: bytes, conn: OaspConnection
    ) -> tuple[int, dict[str, Any]]:
        self.telemetry.openai_proxy_calls_total += 1
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return 400, {"error": {"message": f"invalid json: {exc}"}}

        oasp_ctx_id = req.pop("oasp_ctx_id", None)
        if oasp_ctx_id:
            rec = self.contexts.get(oasp_ctx_id)
            if rec is None:
                return 404, {"error": {"message": f"oasp_ctx_id not found: {oasp_ctx_id}"}}
            if not self._can_access(conn.principal_id, rec.owner_principal_id, rec.acl_share_with):
                return 403, {"error": {"message": "permission_denied"}}
            delta = req.get("messages") or []
            req["messages"] = self._materialize_messages(oasp_ctx_id, delta)

        if req.get("stream"):
            try:
                res = await self._upstream_chat_completion(
                    model=str(req.get("model") or self.default_model),
                    messages=req.get("messages") or [],
                    max_tokens=int(req.get("max_tokens") or 128),
                    temperature=float(req.get("temperature", 0.0)),
                    tools=req.get("tools"),
                    chat_template_kwargs=req.get("chat_template_kwargs"),
                    cache_salt=str(req.get("cache_salt") or ""),
                    stream=True,
                )
                return 200, res
            except OaspError as exc:
                st_err = 400 if exc.code == ERR_CONTEXT_WINDOW_EXCEEDED else 500
                return st_err, {"error": {"message": exc.message, "code": exc.code}}

        body = json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        st, _, resp_body = await self._pick_upstream(oasp_ctx_id).request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
            timeout=600.0,
        )
        try:
            return st, json.loads(resp_body.decode("utf-8"))
        except Exception:
            return st, {"raw": resp_body.decode("utf-8", errors="replace")}

    async def _handle_openai_responses(
        self, raw_body: bytes, conn: OaspConnection
    ) -> tuple[int, dict[str, Any]]:
        """OpenAI `/v1/responses` adapter implementing exact OASP §12.1 Retention Matrix."""
        self.telemetry.openai_proxy_calls_total += 1
        try:
            req = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            return 400, {"error": {"message": f"invalid json: {exc}"}}

        store = bool(req.get("store", True))
        x_cache = req.get("x_ominix_cache") or {}
        cache_retention = str(x_cache.get("cache_retention") or "default").strip().lower()
        generate = bool(req.get("generate", True))

        inp = req.get("input")
        delta: list[dict[str, Any]] = []
        if isinstance(inp, str):
            delta = [{"role": "user", "content": inp}]
        elif isinstance(inp, list):
            delta = normalize_items_to_messages(inp)

        prev_resp_id = req.get("previous_response_id")
        model = str(req.get("model") or self.default_model)

        # §12.1: If `previous_response_id` was created with `store=false` (or unknown) -> HTTP 404!
        if prev_resp_id is not None:
            if prev_resp_id not in self.responses_to_ctx:
                return 404, {"error": {"message": f"previous_response_id not found: {prev_resp_id}"}}
            parent_ctx = self.responses_to_ctx[prev_resp_id]
            forked = await self._rpc_ctx_fork(
                {
                    "parent_ctx_id": parent_ctx,
                    "items": delta,
                    "model": model,
                    "warm": "eager" if (not generate) else "none",
                },
                conn,
            )
            ctx_id = forked["ctx_id"]
        else:
            instructions = req.get("instructions")
            created = await self._rpc_ctx_fork(
                {
                    "instructions": instructions,
                    "items": delta,
                    "model": model,
                    "warm": "eager" if (not generate) else "none",
                },
                conn,
            )
            ctx_id = created["ctx_id"]

        resp_id = f"resp_{uuid.uuid4().hex[:14]}"

        # Row 5: `generate: false` -> `ctx.fork(warm: "eager")` with no decode!
        if not generate:
            if store:
                self.responses_to_ctx[resp_id] = ctx_id
            return 200, {
                "id": resp_id,
                "object": "response",
                "model": model,
                "store": store,
                "cache_retention": cache_retention,
                "oasp_ctx_id": ctx_id if store else None,
                "output_text": "",
                "output": [],
                "usage": {"prompt_tokens": self.contexts[ctx_id].estimated_tokens, "completion_tokens": 0},
            }

        # Rows 1–4: orthogonal `store` × `cache_retention` matrix!
        cache_write = cache_retention != "none"
        on_complete = "keep" if store else "drop"
        task_res = await self._rpc_task_submit(
            {
                "ctx_id": ctx_id,
                "delta": [],
                "model": model,
                "cache": {"read": True, "write": cache_write, "on_complete": on_complete},
                "generation": {
                    "max_output_tokens": int(req.get("max_output_tokens") or req.get("max_tokens") or 128),
                    "temperature": float(req.get("temperature", 0.0)),
                },
                "wait": True,
            },
            conn,
        )

        if store:
            self.responses_to_ctx[resp_id] = ctx_id

        return 200, {
            "id": resp_id,
            "object": "response",
            "model": model,
            "store": store,
            "cache_retention": cache_retention,
            "oasp_ctx_id": ctx_id if store else None,
            "output_text": task_res.get("content", ""),
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": task_res.get("content", "")}],
                }
            ],
            "usage": task_res.get("usage") or {},
            "kv_tier": task_res.get("kv_tier", "l1" if cache_write else "cold"),
        }

    # ------------------------------------------------------------------
    # Transport 3: RFC 6455 WebSocket (`/v1/oasp/ws`)
    # ------------------------------------------------------------------

    @staticmethod
    async def _ws_read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
        try:
            hdr = await reader.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionResetError):
            return None
        b0, b1 = hdr[0], hdr[1]
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]
        mask_key = await reader.readexactly(4) if masked else b""
        payload = await reader.readexactly(length) if length > 0 else b""
        if masked and payload:
            payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        return opcode, payload

    @staticmethod
    def _ws_encode_frame(opcode: int, payload: bytes) -> bytes:
        n = len(payload)
        first = 0x80 | (opcode & 0x0F)
        if n < 126:
            head = bytes([first, n])
        elif n < 65536:
            head = struct.pack("!BBH", first, 126, n)
        else:
            head = struct.pack("!BBQ", first, 127, n)
        return head + payload

    async def _handle_websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: dict[str, str],
        principal_id: str,
    ) -> None:
        self.telemetry.ws_sessions_total += 1
        ws_key = headers.get("sec-websocket-key", "")
        accept = base64.b64encode(
            hashlib.sha1((ws_key + WS_GUID).encode("ascii")).digest()
        ).decode("ascii")

        # §3.3: Echo `Sec-WebSocket-Protocol: oasp.v1` when offered!
        req_subprotos = [p.strip() for p in headers.get("sec-websocket-protocol", "").split(",") if p.strip()]
        echo_oasp_v1 = "oasp.v1" in req_subprotos
        use_zstd_bin = "zstd" in headers.get("x-oasp-codec", "").lower() and self.codecs.supports("zstd")
        use_dict = headers.get("x-oasp-zstd-dict", "").strip() in ("1", "true", "yes")

        # Enforce `oasp/hello`-first on normative `oasp.v1` WS sessions; preserve Stage 0 legacy WS tests
        require_hello = echo_oasp_v1 or ("x-oasp-codec" not in headers)

        resp_hdrs = [
            "HTTP/1.1 101 Switching Protocols",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Accept: {accept}",
            f"X-OASP-Codec: {'zstd' if use_zstd_bin else 'identity'}",
        ]
        if echo_oasp_v1:
            resp_hdrs.append("Sec-WebSocket-Protocol: oasp.v1")
        writer.write(("\r\n".join(resp_hdrs) + "\r\n\r\n").encode("latin-1"))
        await writer.drain()

        conn = OaspConnection(
            transport="ws",
            principal_id=principal_id,
            writer=writer,
            codecs=self.codecs,
            telemetry=self.telemetry,
            require_hello=require_hello,
            prefer_zstd_bin=use_zstd_bin,
            use_zstd_dict=use_dict,
        )
        self._active_connections[conn.conn_id] = conn
        in_flight: set[asyncio.Task[Any]] = set()

        async def _dispatch_one_async(
            obj: Any, *, prefer_zstd: bool
        ) -> None:
            if not isinstance(obj, dict):
                conn.send_obj(
                    {"jsonrpc": "2.0", "id": None, "error": OaspError(ERR_INVALID_REQUEST, "request must be object").to_dict()},
                    prefer_zstd=prefer_zstd,
                )
                return
            is_notif = "id" not in obj
            req_id = obj.get("id")
            method = obj.get("method")
            params = obj.get("params") if "params" in obj else {}
            if not isinstance(method, str) or not isinstance(params, dict):
                if not is_notif:
                    conn.send_obj(
                        {"jsonrpc": "2.0", "id": req_id, "error": OaspError(ERR_INVALID_REQUEST, "invalid method/params").to_dict()},
                        prefer_zstd=prefer_zstd,
                    )
                return
            try:
                res, followups = await self.dispatch_rpc(method, params, conn=conn)
                if not is_notif:
                    conn.send_obj({"jsonrpc": "2.0", "id": req_id, "result": res}, prefer_zstd=prefer_zstd)
                for f in followups:
                    conn.send_obj(f, prefer_zstd=prefer_zstd)
            except OaspError as err:
                if not is_notif:
                    conn.send_obj({"jsonrpc": "2.0", "id": req_id, "error": err.to_dict()}, prefer_zstd=prefer_zstd)
            except Exception as exc:
                if not is_notif:
                    conn.send_obj(
                        {"jsonrpc": "2.0", "id": req_id, "error": OaspError(ERR_INTERNAL_ERROR, str(exc)).to_dict()},
                        prefer_zstd=prefer_zstd,
                    )

        try:
            while True:
                frame = await self._ws_read_frame(reader)
                if frame is None:
                    break
                opcode, payload = frame
                if opcode == 0x08:  # Close
                    writer.write(self._ws_encode_frame(0x08, b""))
                    await writer.drain()
                    break
                if opcode == 0x09:  # Ping
                    writer.write(self._ws_encode_frame(0x0A, payload))
                    await writer.drain()
                    continue
                if opcode not in (0x01, 0x02):
                    continue

                self.telemetry.wire_req_bytes += len(payload)
                is_bin_zstd = opcode == 0x02
                pref_z = is_bin_zstd or use_zstd_bin
                try:
                    raw = self.codecs.decompress(payload, "zstd") if is_bin_zstd else payload
                    self.telemetry.raw_req_bytes += len(raw)
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    conn.send_obj(
                        {"jsonrpc": "2.0", "id": None, "error": OaspError(ERR_PARSE_ERROR, str(exc)).to_dict()},
                        prefer_zstd=pref_z,
                    )
                    continue

                if isinstance(parsed, list):
                    async def _batch(items: list[Any], pz: bool) -> None:
                        res_list = await asyncio.gather(
                            *[self._handle_single_rpc_obj(it, conn) for it in items]
                        )
                        filtered = [r for r in res_list if r is not None]
                        if filtered:
                            conn.send_obj(filtered, prefer_zstd=pz)

                    bt = asyncio.create_task(_batch(parsed, pref_z))
                    in_flight.add(bt)
                    bt.add_done_callback(in_flight.discard)
                elif isinstance(parsed, dict) and parsed.get("method") in self._SYNC_METHODS:
                    # Synchronous atomic inline path (`oasp/hello`, `ctx.inspect`, `task.attach`, etc.)
                    is_notif = "id" not in parsed
                    req_id = parsed.get("id")
                    method = parsed.get("method")
                    params = parsed.get("params") if "params" in parsed else {}
                    try:
                        res, followups = self._dispatch_sync_rpc(method, params, conn)
                        if not is_notif:
                            conn.send_obj({"jsonrpc": "2.0", "id": req_id, "result": res}, prefer_zstd=pref_z)
                        for f in followups:
                            conn.send_obj(f, prefer_zstd=pref_z)
                    except OaspError as err:
                        if not is_notif:
                            conn.send_obj({"jsonrpc": "2.0", "id": req_id, "error": err.to_dict()}, prefer_zstd=pref_z)
                else:
                    # Full-duplex multiplexed pipelining for async requests!
                    t = asyncio.create_task(_dispatch_one_async(parsed, prefer_zstd=pref_z))
                    in_flight.add(t)
                    t.add_done_callback(in_flight.discard)

                if writer.transport is not None and writer.transport.get_write_buffer_size() > 65536:
                    await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        finally:
            conn.closed = True
            conn.stop_telemetry()
            self._active_connections.pop(conn.conn_id, None)
            for t in list(in_flight):
                if not t.done():
                    t.cancel()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


async def _run_server(args: argparse.Namespace) -> int:
    principals_cfg = None
    if args.principals_json:
        with open(args.principals_json, "r", encoding="utf-8") as f:
            principals_cfg = json.load(f)

    gw = OaspSwarmGateway(
        upstream_url=args.upstream,
        host=args.host,
        port=args.port,
        uds_path=args.uds_path or None,
        api_key=args.api_key,
        default_model=args.default_model,
        replica_id=args.replica_id,
        context_window=args.context_window,
        max_slots=args.max_slots,
        starvation_ms=args.starvation_ms,
        replay_capacity_events=args.replay_capacity_events,
        zstd_level=args.zstd_level,
        zstd_dict_path=args.zstd_dict or None,
        max_upstream_concurrency=args.max_concurrency,
        stream_upstream=not args.no_upstream_stream,
        principals_config=principals_cfg,
    )
    await gw.start()
    print(
        json.dumps(
            {
                "event": "oasp_swarm_gateway_ready",
                "protocol": PROTOCOL_VERSION,
                "engine_epoch_id": gw.engine_epoch_id,
                "listen": f"{gw.host}:{gw.bound_port}",
                "uds_path": gw.uds_path,
                "upstream": args.upstream,
                "kv_pin_mode": gw.kv_pin_mode,
                "supports_native_scheduler": gw.supports_native_scheduler,
                "available_codecs": gw.codecs.available_codecs,
                "zstd_backend": gw.codecs.zstd_backend,
                "zstd_dict_loaded": gw.codecs.zstd_dict_loaded,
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
    await gw.stop()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="OASP 1.0-draft Full-Conformance & Multi-Codec Swarm Gateway")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--uds-path", default="", help="Optional same-host Unix Domain Socket path (chmod 0600)")
    ap.add_argument("--upstream", default="http://127.0.0.1:8000", help="Upstream vLLM base URL")
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    ap.add_argument("--default-model", default="deepseek-v4.1-flash")
    ap.add_argument("--replica-id", default="vllm-sm120-0")
    ap.add_argument("--context-window", type=int, default=1_048_576)
    ap.add_argument("--max-slots", type=int, default=64)
    ap.add_argument("--starvation-ms", type=int, default=10_000)
    ap.add_argument("--replay-capacity-events", type=int, default=2048)
    ap.add_argument("--zstd-level", type=int, default=3)
    ap.add_argument("--zstd-dict", default="", help="Optional path to trained Zstd dictionary")
    ap.add_argument("--max-concurrency", type=int, default=256)
    ap.add_argument("--no-upstream-stream", action="store_true", help="Disable upstream SSE streaming (fallback to stream=false)")
    ap.add_argument("--principals-json", default="", help="Optional JSON file mapping principal_id -> ceiling config")
    args = ap.parse_args()
    return asyncio.run(_run_server(args))


if __name__ == "__main__":
    raise SystemExit(main())
