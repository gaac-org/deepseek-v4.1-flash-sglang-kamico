# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.36 Native OASP Two-Tier KV (L1 VRAM + L1.5 DDR5) & Scheduler Control Module.

Designed against exact pinned vLLM 0.36.0rc1 (`edgepod-vllm-base:pinned-5abeebdb`,
sha256:4e7e3f07a5375eec055616e994157291656b5f87bbd008ad6d7c248901db4086).

Activation:
  Toggleable via environment variable `VLLM_OASP_NATIVE_KV=1` (default `0`).
  When disabled (`0`), zero endpoints are mounted and zero scheduler/step hooks run.

Architecture:
  1. EngineCore-side `OaspKvPinManager` (Two-Tier L1 VRAM + L1.5 DDR5):
     - **L1 VRAM (`BlockPool`)**:
       * Computes exact prefix `BlockHash` chains matching vLLM 0.36
         `vllm.v1.core.kv_cache_utils.hash_block_tokens` (including `cache_salt`
         on block 0 and `num_hash_lookahead_tokens`).
       * Resolves physical cached blocks via
         `kv_cache_manager.coordinator.find_longest_cache_hit(...)`.
       * Hard-pins blocks via `block_pool.touch(blocks)` (incrementing `ref_cnt`
         and removing them from `free_block_queue` so background traffic CANNOT
         evict them while all forked children still share them via CoW prefix hits).
     - **L1.5 DDR5 (`CPUOffloadingManager.RetentionLeases` via `KvHintsEnvelope`)**:
       * Constructs normative vLLM 0.36 `vllm.v1.kv_hints.protocol.{KvHintsEnvelope,
         KvHintAction}` (`protocol_version="0.1"`, `action_version="1.0"`, actions
         `cpu.retain`, `cpu.release`, `cpu.invalidate`) wired directly into
         `CPUOffloadingManager.RetentionLeases` (`v1/kv_offload/cpu/{hints,retention,manager}.py`)!
       * `tier="l1.5"` / `"l2"` applies `cpu.retain(lease_id=ctx_id, ttl_s=ttl_ms/1000.0)`;
         `unpin` applies `cpu.release`; `ctx.drop(cascade=True, invalidate=True)` applies
         `cpu.invalidate`.
       * `ctx.hint(state="tool_wait")` releases L1 VRAM `BlockPool` ref while preserving
         the L1.5 DDR5 retention lease; `ctx.hint(state="prefetch")` re-acquires L1 VRAM
         (and signals warm re-promotion from L1.5 → L1 when needed).
  2. EngineCore-side `OaspSchedulerController` (Native Scheduler Control):
     - `oasp_reprioritize(request_id, oasp_priority)` → sets `req.priority = 255 - oasp_priority`
       (vLLM `Request.__lt__` gives smaller values higher priority) and re-heapifies
       `scheduler.waiting` (`PriorityRequestQueue` / `TalliedRequestQueue`).
     - `oasp_pause(request_id, keep_kv="l1.5")` → safely preempts a running request via
       `scheduler._preempt_request` (preserving offloaded blocks in DDR5 L1.5 when
       `OffloadingConnector` is active) and parks it in a paused table until resumed.
     - `oasp_resume(request_id)` → re-enqueues the paused request back into `scheduler.waiting`.
     - `oasp_engine_state()` → returns real live `active_slots`, `max_slots`, `waiting_count`,
       `prefill_queue_tokens`, `l1_pct`, `l1_tokens`, `l15_entries`, `preemptions_total`,
       `pinned_blocks`, `pinned_tokens`.
  3. API Server FastAPI router:
     - `/internal/kv/{warm, pin, unpin, hint, pin_stats, pin_groups}`
     - `/internal/oasp/{reprioritize, pause, resume, engine_state}`
"""

from __future__ import annotations

import hashlib
import heapq
import logging
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

try:
    from fastapi import Request  # Required at module globals for PEP 563 + FastAPI DI
except ImportError:
    Request = Any  # type: ignore[misc, assignment]

logger = logging.getLogger("vllm.oasp_native_kv")

# ---------------------------------------------------------------------------
# Environment configuration (strictly opt-in; default disabled)
# ---------------------------------------------------------------------------

ENV_ENABLE = "VLLM_OASP_NATIVE_KV"
ENV_MAX_PIN_FRACTION = "VLLM_OASP_MAX_PIN_FRACTION"
ENV_DEFAULT_TTL_MS = "VLLM_OASP_DEFAULT_PIN_TTL_MS"
ENV_MAX_TTL_MS = "VLLM_OASP_MAX_PIN_TTL_MS"

DEFAULT_MAX_PIN_FRACTION = 0.85
DEFAULT_PIN_TTL_MS = 300_000
DEFAULT_MAX_TTL_MS = 3_600_000
_REAP_MIN_INTERVAL_S = 0.25

KV_HINTS_PROTOCOL_VERSION = "0.1"
KV_HINTS_ACTION_VERSION = "1.0"
CPU_RETAIN_ACTION = "cpu.retain"
CPU_RELEASE_ACTION = "cpu.release"
CPU_INVALIDATE_ACTION = "cpu.invalidate"


def is_oasp_native_kv_enabled() -> bool:
    """Return True iff `VLLM_OASP_NATIVE_KV` is explicitly enabled (default False)."""
    raw = os.environ.get(ENV_ENABLE, "0").strip().lower()
    return raw in ("1", "true", "on", "yes")


def _max_pin_fraction() -> float:
    try:
        val = float(os.environ.get(ENV_MAX_PIN_FRACTION, str(DEFAULT_MAX_PIN_FRACTION)))
        return max(0.05, min(0.98, val))
    except ValueError:
        return DEFAULT_MAX_PIN_FRACTION


def _default_ttl_ms() -> int:
    try:
        return max(1_000, int(os.environ.get(ENV_DEFAULT_TTL_MS, str(DEFAULT_PIN_TTL_MS))))
    except ValueError:
        return DEFAULT_PIN_TTL_MS


def _max_ttl_ms() -> int:
    try:
        return max(10_000, int(os.environ.get(ENV_MAX_TTL_MS, str(DEFAULT_MAX_TTL_MS))))
    except ValueError:
        return DEFAULT_MAX_TTL_MS


def _clamp_ttl_ms(ttl_ms: int | None) -> int:
    if ttl_ms is None or ttl_ms <= 0:
        return _default_ttl_ms()
    return max(1, min(int(ttl_ms), _max_ttl_ms()))


def _now_ms() -> int:
    return int(time.time() * 1000)


# ---------------------------------------------------------------------------
# Native vLLM 0.36 KvHintsEnvelope Builders (L1.5 DDR5 RetentionLeases)
# ---------------------------------------------------------------------------


def build_cpu_retain_envelope(
    lease_id: str,
    ttl_s: float,
    *,
    message_id: str | None = None,
) -> Any:
    """Construct a vLLM 0.36 `KvHintsEnvelope` with a `cpu.retain` action."""
    from vllm.v1.kv_hints.protocol import KvHintAction, KvHintsEnvelope

    clamped_ttl_s = max(0.001, min(float(ttl_s), 3600.0))
    msg_id = message_id or f"oasp-retain-{uuid.uuid4().hex[:12]}"
    return KvHintsEnvelope(
        protocol_version=KV_HINTS_PROTOCOL_VERSION,
        message_id=msg_id,
        actions=[
            KvHintAction(
                action_id=f"act-{uuid.uuid4().hex[:10]}",
                action_type=CPU_RETAIN_ACTION,
                action_version=KV_HINTS_ACTION_VERSION,
                payload={"lease_id": str(lease_id)[:256], "ttl_s": clamped_ttl_s},
            )
        ],
    )


def build_cpu_release_envelope(
    lease_id: str,
    *,
    message_id: str | None = None,
) -> Any:
    """Construct a vLLM 0.36 `KvHintsEnvelope` with a `cpu.release` action."""
    from vllm.v1.kv_hints.protocol import KvHintAction, KvHintsEnvelope

    msg_id = message_id or f"oasp-release-{uuid.uuid4().hex[:12]}"
    return KvHintsEnvelope(
        protocol_version=KV_HINTS_PROTOCOL_VERSION,
        message_id=msg_id,
        actions=[
            KvHintAction(
                action_id=f"act-{uuid.uuid4().hex[:10]}",
                action_type=CPU_RELEASE_ACTION,
                action_version=KV_HINTS_ACTION_VERSION,
                payload={"lease_id": str(lease_id)[:256]},
            )
        ],
    )


def build_cpu_invalidate_envelope(
    lease_id: str,
    *,
    message_id: str | None = None,
) -> Any:
    """Construct a vLLM 0.36 `KvHintsEnvelope` with a `cpu.invalidate` action."""
    from vllm.v1.kv_hints.protocol import KvHintAction, KvHintsEnvelope

    msg_id = message_id or f"oasp-invalidate-{uuid.uuid4().hex[:12]}"
    return KvHintsEnvelope(
        protocol_version=KV_HINTS_PROTOCOL_VERSION,
        message_id=msg_id,
        actions=[
            KvHintAction(
                action_id=f"act-{uuid.uuid4().hex[:10]}",
                action_type=CPU_INVALIDATE_ACTION,
                action_version=KV_HINTS_ACTION_VERSION,
                payload={"lease_id": str(lease_id)[:256]},
            )
        ],
    )


def _discover_offload_manager(scheduler: Any) -> Any:
    """Locate vLLM 0.36 `CPUOffloadingManager` (with `_retention`) from `scheduler.connector`."""
    if scheduler is None:
        return None
    connector = getattr(scheduler, "connector", None)
    if connector is None:
        return None
    # Standard OffloadingConnector -> connector_scheduler -> manager
    conn_sched = getattr(connector, "connector_scheduler", None)
    if conn_sched is not None:
        mgr = getattr(conn_sched, "manager", None)
        if mgr is not None:
            return mgr
    # Direct manager fallback for custom or test connectors
    for attr in ("manager", "_manager", "offloading_manager"):
        mgr = getattr(connector, attr, None)
        if mgr is not None:
            return mgr
    return None


def _discover_retention_leases(offload_manager: Any) -> Any:
    """Extract `RetentionLeases` from `CPUOffloadingManager` (or direct test handle)."""
    if offload_manager is None:
        return None
    if hasattr(offload_manager, "on_new_request") and hasattr(offload_manager, "resident_retained"):
        return offload_manager
    return getattr(offload_manager, "_retention", None)


# ---------------------------------------------------------------------------
# EngineCore-side Two-Tier Hard-Pin Lease Manager (L1 VRAM + L1.5 DDR5)
# ---------------------------------------------------------------------------


@dataclass
class OaspPinLease:
    """Active physical KV block pin lease bound to an OASP context ID."""

    ctx_id: str
    parent_ctx_id: str | None
    tier: str
    requested_tier: str
    blocks: list[Any]  # list[vllm.v1.core.kv_cache_utils.KVCacheBlock]
    block_ids: list[int]
    block_hashes_hex: list[str]
    pinned_tokens: int
    requested_tokens: int
    block_size: int
    prefix_hash: str
    cache_salt: str
    created_at_ms: int
    expires_at_ms: int
    expires_mono: float
    group_block_ids: list[list[int]] = field(default_factory=list)
    l15_leased: bool = False
    l15_keys_applied: int = 0
    l15_offload_keys: list[Any] = field(default_factory=list)


class OaspKvPinManager:
    """Native two-tier KV manager attached to a vLLM 0.36 EngineCore.

    - **L1 VRAM (`BlockPool`)**: Holds extra `ref_cnt` references on cached
      `KVCacheBlock` instances via `BlockPool.touch()` and releases them
      deterministically via `BlockPool.free_blocks()` on `unpin()`,
      `hint(state="tool_wait")`, or monotonic TTL expiration.
    - **L1.5 DDR5 (`CPUOffloadingManager.RetentionLeases`)**: Issues real
      `KvHintsEnvelope` (`cpu.retain`, `cpu.release`, `cpu.invalidate`) leases
      so prefixes survive VRAM release during `tool_wait` or preemption and
      can be cleanly invalidated on `ctx.drop(cascade=True)`.
    """

    def __init__(
        self,
        kv_cache_manager: Any,
        *,
        hash_block_size: int | None = None,
        caching_hash_fn: Callable[[Any], bytes] | None = None,
        num_hash_lookahead_tokens: int = 0,
        l2_offload_enabled: bool = False,
        max_pin_fraction: float | None = None,
        offload_manager: Any = None,
        scheduler: Any = None,
    ) -> None:
        self.kv_cache_manager = kv_cache_manager
        self.block_pool = kv_cache_manager.block_pool
        self.coordinator = kv_cache_manager.coordinator
        self.scheduler = scheduler
        self.offload_manager = (
            offload_manager
            if offload_manager is not None
            else _discover_offload_manager(scheduler)
        )
        self.retention_leases = _discover_retention_leases(self.offload_manager)

        self.hash_block_size = int(
            hash_block_size
            or getattr(self.block_pool, "hash_block_size", 0)
            or getattr(kv_cache_manager, "block_size", 16)
        )
        self._caching_hash_fn = caching_hash_fn
        self.num_hash_lookahead_tokens = int(
            num_hash_lookahead_tokens
            or getattr(self.block_pool, "num_hash_lookahead_tokens", 0)
        )
        self.l15_offload_enabled = self.retention_leases is not None
        self.l2_offload_enabled = bool(l2_offload_enabled or self.l15_offload_enabled)
        self.max_pin_fraction = (
            float(max_pin_fraction)
            if max_pin_fraction is not None
            else _max_pin_fraction()
        )

        self._lock = threading.RLock()
        self._leases: dict[str, OaspPinLease] = {}
        self._children: dict[str, set[str]] = {}
        self._prefix_hash_to_ctx: dict[str, str] = {}
        self._last_reap_mono: float = 0.0

        # Lifetime counters
        self.pins_created_total: int = 0
        self.pins_renewed_total: int = 0
        self.pins_released_total: int = 0
        self.pins_expired_total: int = 0
        self.l15_hints_applied_total: int = 0
        self.l15_invalidations_total: int = 0

    @classmethod
    def from_engine_core(cls, engine_core: Any) -> "OaspKvPinManager":
        """Build manager from a real vLLM 0.36 `EngineCore` instance."""
        scheduler = engine_core.scheduler
        kcm = scheduler.kv_cache_manager
        prefix_cfg = getattr(engine_core, "prefix_hash_config", None)
        vllm_cfg = getattr(engine_core, "vllm_config", None)

        hash_block_size = (
            getattr(prefix_cfg, "hash_block_size", None)
            or getattr(kcm.block_pool, "hash_block_size", None)
            or getattr(scheduler, "hash_block_size", None)
            or getattr(scheduler, "block_size", 16)
        )
        num_lookahead = (
            getattr(prefix_cfg, "num_lookahead_tokens", None)
            if prefix_cfg is not None
            else getattr(kcm.block_pool, "num_hash_lookahead_tokens", 0)
        )

        caching_hash_fn = None
        try:
            from vllm.utils.hashing import get_hash_fn_by_name
            from vllm.v1.core import kv_cache_utils as kcu

            hash_algo = None
            if prefix_cfg is not None:
                hash_algo = getattr(prefix_cfg, "hash_algo", None)
            if hash_algo is None and vllm_cfg is not None:
                hash_algo = getattr(
                    vllm_cfg.cache_config, "prefix_caching_hash_algo", "sha256"
                )
            caching_hash_fn = get_hash_fn_by_name(hash_algo or "sha256")
            if getattr(kcu, "NONE_HASH", None) is None:
                kcu.init_none_hash(caching_hash_fn)
        except Exception:
            caching_hash_fn = None

        connector = getattr(scheduler, "connector", None)
        kv_transfer_cfg = (
            getattr(vllm_cfg, "kv_transfer_config", None) if vllm_cfg is not None else None
        )
        offload_mgr = _discover_offload_manager(scheduler)
        l2_enabled = connector is not None or kv_transfer_cfg is not None

        return cls(
            kcm,
            hash_block_size=int(hash_block_size),
            caching_hash_fn=caching_hash_fn,
            num_hash_lookahead_tokens=int(num_lookahead or 0),
            l2_offload_enabled=l2_enabled,
            offload_manager=offload_mgr,
            scheduler=scheduler,
        )

    # ------------------------------------------------------------------
    # Exact vLLM 0.36 prefix block hash & OffloadKey helpers
    # ------------------------------------------------------------------

    def compute_block_hashes(
        self, token_ids: Sequence[int], cache_salt: str = ""
    ) -> list[Any]:
        """Compute chained `BlockHash` list matching vLLM 0.36 `get_request_block_hasher`."""
        from vllm.utils.hashing import get_hash_fn_by_name
        from vllm.v1.core import kv_cache_utils as kcu

        hash_fn = self._caching_hash_fn
        if hash_fn is None:
            hash_fn = get_hash_fn_by_name("sha256")
            self._caching_hash_fn = hash_fn
        if getattr(kcu, "NONE_HASH", None) is None:
            kcu.init_none_hash(hash_fn)

        block_size = self.hash_block_size
        lookahead = self.num_hash_lookahead_tokens
        num_tokens = len(token_ids) - lookahead
        if num_tokens < block_size:
            return []

        hashes: list[Any] = []
        parent_hash = None
        start = 0
        while start + block_size <= num_tokens:
            end = start + block_size
            base_extra: tuple[Any, ...] | None = (
                (("cache_salt", cache_salt),)
                if (start == 0 and cache_salt)
                else None
            )
            if lookahead > 0:
                la_tokens = token_ids[end : end + lookahead]
                extra_keys: tuple[Any, ...] | None = (base_extra, *la_tokens)
            else:
                extra_keys = base_extra

            blk_hash = kcu.hash_block_tokens(
                hash_fn,
                parent_hash,
                token_ids[start:end],
                extra_keys,
            )
            hashes.append(blk_hash)
            parent_hash = blk_hash
            start = end

        return hashes

    @staticmethod
    def _hash_to_hex(block_hash: Any) -> str:
        if isinstance(block_hash, (bytes, bytearray)):
            return bytes(block_hash).hex()
        return str(block_hash)

    @staticmethod
    def _hex_to_block_hash(raw_hex: str) -> Any:
        from vllm.v1.core.kv_cache_utils import BlockHash

        return BlockHash(bytes.fromhex(raw_hex))

    def _hashes_to_offload_keys(self, block_hashes: Sequence[Any]) -> list[Any]:
        """Convert prefix `BlockHash` sequence into vLLM 0.36 `OffloadKey`s."""
        if not block_hashes:
            return []
        try:
            from vllm.v1.kv_offload.base import make_offload_key
        except Exception:
            return []
        num_groups = max(1, int(getattr(self.kv_cache_manager, "num_kv_cache_groups", 1)))
        keys: list[Any] = []
        for bh in block_hashes:
            raw = bytes(bh) if isinstance(bh, (bytes, bytearray)) else bytes.fromhex(str(bh))
            for g in range(num_groups):
                keys.append(make_offload_key(raw, g))
        return keys

    # ------------------------------------------------------------------
    # L1.5 DDR5 RetentionLeases via native KvHintsEnvelope
    # ------------------------------------------------------------------

    def _apply_l15_retain_locked(
        self,
        lease_id: str,
        offload_keys: Sequence[Any],
        ttl_ms: int,
    ) -> tuple[bool, int]:
        """Apply `cpu.retain` `KvHintsEnvelope` onto `RetentionLeases`."""
        retention = self.retention_leases
        if retention is None:
            return False, 0
        try:
            from vllm.v1.kv_offload.base import ReqContext

            ttl_s = max(0.001, min(float(ttl_ms) / 1000.0, 3600.0))
            env = build_cpu_retain_envelope(lease_id, ttl_s)
            req_ctx = ReqContext(
                req_id=f"oasp-retain-{lease_id}-{uuid.uuid4().hex[:8]}",
                kv_hints=env,
                session_id=lease_id,
            )
            retention.on_new_request(req_ctx)
            outcomes = retention.on_request_finished(req_ctx, offload_keys)
            self.l15_hints_applied_total += 1
            return True, int(getattr(outcomes, "applied", 0))
        except Exception as exc:
            logger.debug("L1.5 cpu.retain failed for %s: %s", lease_id, exc)
            return False, 0

    def _apply_l15_release_locked(
        self,
        lease_id: str,
        *,
        invalidate: bool = False,
    ) -> tuple[bool, int]:
        """Apply `cpu.release` or `cpu.invalidate` `KvHintsEnvelope` onto L1.5 DDR5."""
        retention = self.retention_leases
        if retention is None:
            return False, 0
        try:
            from vllm.v1.kv_offload.base import ReqContext

            env = (
                build_cpu_invalidate_envelope(lease_id)
                if invalidate
                else build_cpu_release_envelope(lease_id)
            )
            req_ctx = ReqContext(
                req_id=f"oasp-{'inv' if invalidate else 'rel'}-{lease_id}-{uuid.uuid4().hex[:8]}",
                kv_hints=env,
                session_id=lease_id,
            )
            # Prefer full CPUOffloadingManager.on_new_request when invalidating so
            # the manager actually drops invalidated keys from its cache policy!
            if (
                invalidate
                and self.offload_manager is not None
                and self.offload_manager is not retention
                and hasattr(self.offload_manager, "on_new_request")
            ):
                self.offload_manager.on_new_request(req_ctx)
                self.l15_invalidations_total += 1
                self.l15_hints_applied_total += 1
                return True, 1

            inv = retention.on_new_request(req_ctx)
            dropped = len(getattr(inv, "lease_keys", ()))
            if invalidate:
                self.l15_invalidations_total += 1
            self.l15_hints_applied_total += 1
            return True, dropped
        except Exception as exc:
            logger.debug("L1.5 %s failed for %s: %s", "invalidate" if invalidate else "release", lease_id, exc)
            return False, 0

    def get_l15_metrics(self) -> dict[str, int]:
        """Query live L1.5 DDR5 cache & retention counts."""
        retention = self.retention_leases
        if retention is None:
            l15_tracked = sum(1 for l in self._leases.values() if l.tier == "l1.5")
            return {
                "l15_entries": l15_tracked,
                "l15_retained_entries": l15_tracked,
                "l15_active_leases": sum(1 for l in self._leases.values() if l.l15_leased),
            }
        try:
            retention.sweep_expired()
            retained = int(getattr(retention, "resident_retained", 0))
            leases_map = getattr(retention, "_leases", {})
            policy = getattr(self.offload_manager, "_policy", None)
            if policy is None:
                policy = getattr(retention, "_policy", None)
            total_entries = len(policy) if (policy is not None and hasattr(policy, "__len__")) else retained
            return {
                "l15_entries": int(total_entries),
                "l15_retained_entries": retained,
                "l15_active_leases": len(leases_map),
            }
        except Exception:
            return {"l15_entries": 0, "l15_retained_entries": 0, "l15_active_leases": 0}

    # ------------------------------------------------------------------
    # TTL reaping (O(1) fast-path when idle)
    # ------------------------------------------------------------------

    def maybe_reap_expired(self, *, force: bool = False) -> int:
        """Reap expired TTL leases and release their L1/L1.5 references."""
        if not self._leases:
            if self.retention_leases is not None:
                try:
                    self.retention_leases.sweep_expired()
                except Exception:
                    pass
            return 0
        now_mono = time.monotonic()
        if not force and (now_mono - self._last_reap_mono) < _REAP_MIN_INTERVAL_S:
            return 0
        with self._lock:
            self._last_reap_mono = now_mono
            if self.retention_leases is not None:
                try:
                    self.retention_leases.sweep_expired(now_mono)
                except Exception:
                    pass
            expired_ids = [
                cid
                for cid, lease in self._leases.items()
                if lease.expires_mono <= now_mono
            ]
            for cid in expired_ids:
                self._release_single_locked(cid, expired=True, invalidate=False)
            return len(expired_ids)

    def _release_single_locked(
        self,
        ctx_id: str,
        *,
        expired: bool = False,
        invalidate: bool = False,
    ) -> tuple[int, int]:
        lease = self._leases.pop(ctx_id, None)
        if lease is None:
            if invalidate and self.retention_leases is not None:
                self._apply_l15_release_locked(ctx_id, invalidate=True)
            return 0, 0
        released_blocks = len(lease.blocks)
        if lease.blocks:
            self.block_pool.free_blocks(lease.blocks)
            lease.blocks = []
            lease.block_ids = []
        if lease.l15_leased or invalidate:
            self._apply_l15_release_locked(ctx_id, invalidate=invalidate)
            lease.l15_leased = False
        if lease.parent_ctx_id and lease.parent_ctx_id in self._children:
            self._children[lease.parent_ctx_id].discard(ctx_id)
            if not self._children[lease.parent_ctx_id]:
                self._children.pop(lease.parent_ctx_id, None)
        if self._prefix_hash_to_ctx.get(lease.prefix_hash) == ctx_id:
            self._prefix_hash_to_ctx.pop(lease.prefix_hash, None)
        if expired:
            self.pins_expired_total += 1
        else:
            self.pins_released_total += 1
        return released_blocks, lease.pinned_tokens

    # ------------------------------------------------------------------
    # Core Two-Tier Pin / Unpin / Hint / Stats API
    # ------------------------------------------------------------------

    def _collect_pinned_block_ids_locked(self, exclude_ctx_id: str | None = None) -> set[int]:
        ids: set[int] = set()
        for cid, lease in self._leases.items():
            if cid == exclude_ctx_id:
                continue
            ids.update(lease.block_ids)
        return ids

    def _resolve_blocks_for_hashes(
        self,
        block_hashes: list[Any],
        num_request_tokens: int,
    ) -> tuple[list[Any], list[list[int]], int]:
        """Resolve cached physical blocks via `KVCacheCoordinator.find_longest_cache_hit`."""
        if not block_hashes:
            return [], [], 0

        max_len = len(block_hashes) * self.hash_block_size
        hit_blocks_per_group, hit_tokens, _ = self.coordinator.find_longest_cache_hit(
            block_hashes,
            max_len,
            num_request_tokens,
        )

        seen_ids: set[int] = set()
        unique_blocks: list[Any] = []
        group_block_ids: list[list[int]] = []
        for grp_blocks in hit_blocks_per_group:
            g_ids: list[int] = []
            for blk in grp_blocks:
                if blk is None or getattr(blk, "is_null", False):
                    continue
                g_ids.append(int(blk.block_id))
                if blk.block_id not in seen_ids:
                    seen_ids.add(blk.block_id)
                    unique_blocks.append(blk)
            group_block_ids.append(g_ids)
        return unique_blocks, group_block_ids, int(hit_tokens)

    def pin_kv(
        self,
        ctx_id: str,
        *,
        token_ids: Sequence[int] | None = None,
        block_hashes_hex: Sequence[str] | None = None,
        prefix_hash: str | None = None,
        cache_salt: str = "",
        ttl_ms: int | None = None,
        tier: str = "l1",
        parent_ctx_id: str | None = None,
        keep_l1_on_l15: bool = False,
    ) -> dict[str, Any]:
        """Pin KV prefix for `ctx_id` in L1 (`BlockPool`) and/or L1.5 (`RetentionLeases`)."""
        if not ctx_id:
            return {"ok": False, "error": "ctx_id is required", "pin_mode": "native_l1"}

        eff_ttl_ms = _clamp_ttl_ms(ttl_ms)
        req_tier = (tier or "l1").strip().lower()
        if req_tier not in ("l1", "l1.5", "l2"):
            req_tier = "l1"

        use_l15_only = req_tier == "l1.5" and self.l15_offload_enabled and not keep_l1_on_l15
        if req_tier == "l1.5":
            effective_tier = "l1.5" if self.l15_offload_enabled else "l1"
        elif req_tier == "l2":
            if self.l2_offload_enabled and not self.l15_offload_enabled:
                effective_tier = "l2"
            elif self.l15_offload_enabled:
                effective_tier = "l1.5"
            else:
                effective_tier = "l1"
        else:
            effective_tier = "l1"

        with self._lock:
            self.maybe_reap_expired(force=True)

            requested_tokens = len(token_ids) if token_ids is not None else 0
            resolved_hashes: list[Any] = []
            resolved_blocks: list[Any] = []
            group_block_ids: list[list[int]] = []
            pinned_tokens = 0
            offload_keys: list[Any] = []

            # Path A: Pin by token_ids (standard OASP warm/pin path)
            if token_ids is not None and len(token_ids) > 0:
                resolved_hashes = self.compute_block_hashes(token_ids, cache_salt=cache_salt)
                offload_keys = self._hashes_to_offload_keys(resolved_hashes)
                if not use_l15_only:
                    resolved_blocks, group_block_ids, pinned_tokens = (
                        self._resolve_blocks_for_hashes(resolved_hashes, len(token_ids))
                    )
                else:
                    pinned_tokens = len(resolved_hashes) * self.hash_block_size

            # Path B: Pin by explicit hex block_hashes
            elif block_hashes_hex:
                resolved_hashes = [self._hex_to_block_hash(h) for h in block_hashes_hex]
                requested_tokens = len(resolved_hashes) * self.hash_block_size
                offload_keys = self._hashes_to_offload_keys(resolved_hashes)
                if not use_l15_only:
                    resolved_blocks, group_block_ids, pinned_tokens = (
                        self._resolve_blocks_for_hashes(resolved_hashes, requested_tokens)
                    )
                else:
                    pinned_tokens = requested_tokens

            # Path C: Pin / renew by prefix_hash
            elif prefix_hash:
                donor_ctx = self._prefix_hash_to_ctx.get(prefix_hash)
                if donor_ctx is None and ctx_id in self._leases:
                    donor_ctx = ctx_id
                if donor_ctx is not None and donor_ctx in self._leases:
                    donor = self._leases[donor_ctx]
                    block_hashes_hex = list(donor.block_hashes_hex)
                    offload_keys = list(donor.l15_offload_keys)
                    if not use_l15_only:
                        resolved_blocks = list(donor.blocks)
                        group_block_ids = [list(g) for g in donor.group_block_ids]
                    pinned_tokens = donor.pinned_tokens
                    requested_tokens = donor.requested_tokens
                else:
                    try:
                        bh = self._hex_to_block_hash(prefix_hash)
                        offload_keys = self._hashes_to_offload_keys([bh])
                        num_groups = max(
                            1, int(getattr(self.kv_cache_manager, "num_kv_cache_groups", 1))
                        )
                        if not use_l15_only:
                            cached = self.block_pool.get_cached_block(bh, list(range(num_groups)))
                            if cached:
                                seen: set[int] = set()
                                for blk in cached:
                                    if blk is not None and not getattr(blk, "is_null", False):
                                        if blk.block_id not in seen:
                                            seen.add(blk.block_id)
                                            resolved_blocks.append(blk)
                                pinned_tokens = self.hash_block_size
                                requested_tokens = self.hash_block_size
                    except Exception:
                        pass

            # Path D: Renew existing lease TTL by ctx_id only
            elif ctx_id in self._leases:
                existing = self._leases[ctx_id]
                block_hashes_hex = list(existing.block_hashes_hex)
                offload_keys = list(existing.l15_offload_keys)
                if not use_l15_only:
                    resolved_blocks = list(existing.blocks)
                    group_block_ids = [list(g) for g in existing.group_block_ids]
                pinned_tokens = existing.pinned_tokens
                requested_tokens = existing.requested_tokens
                prefix_hash = existing.prefix_hash

            # Enforce hard safety cap on L1 VRAM pins so pinned blocks cannot starve decode slots
            total_usable = max(0, int(self.block_pool.num_gpu_blocks) - 1)
            max_pin_blocks = (
                max(1, int(total_usable * self.max_pin_fraction)) if total_usable > 0 else 0
            )
            other_pinned_ids = self._collect_pinned_block_ids_locked(exclude_ctx_id=ctx_id)

            capped = False
            if resolved_blocks and max_pin_blocks > 0:
                kept_blocks: list[Any] = []
                union_ids = set(other_pinned_ids)
                for blk in resolved_blocks:
                    if blk.block_id in union_ids or len(union_ids) < max_pin_blocks:
                        kept_blocks.append(blk)
                        union_ids.add(blk.block_id)
                    else:
                        capped = True
                        break
                if capped:
                    ratio = len(kept_blocks) / max(1, len(resolved_blocks))
                    pinned_tokens = int(pinned_tokens * ratio)
                    resolved_blocks = kept_blocks

            # Atomic renewal: touch NEW L1 blocks first so ref_cnt never dips to 0!
            if resolved_blocks:
                self.block_pool.touch(resolved_blocks)

            # L1.5 DDR5 RetentionLeases via KvHintsEnvelope (`cpu.retain`)
            l15_leased = False
            l15_applied = 0
            if req_tier in ("l1.5", "l2") and self.l15_offload_enabled:
                l15_leased, l15_applied = self._apply_l15_retain_locked(
                    ctx_id, offload_keys, eff_ttl_ms
                )
                if l15_applied > 0 and pinned_tokens == 0:
                    pinned_tokens = l15_applied * self.hash_block_size

            is_renewal = ctx_id in self._leases
            if is_renewal:
                # Release prior L1 blocks cleanly without releasing a newly granted L1.5 lease!
                old = self._leases.pop(ctx_id)
                if old.blocks:
                    self.block_pool.free_blocks(old.blocks)
                if old.l15_leased and not l15_leased:
                    self._apply_l15_release_locked(ctx_id, invalidate=False)
                if old.parent_ctx_id and old.parent_ctx_id in self._children:
                    self._children[old.parent_ctx_id].discard(ctx_id)
                self.pins_renewed_total += 1
            else:
                self.pins_created_total += 1

            hashes_hex = (
                [self._hash_to_hex(h) for h in resolved_hashes]
                if resolved_hashes
                else list(block_hashes_hex or [])
            )
            if hashes_hex:
                computed_prefix_hash = hashes_hex[-1]
            elif prefix_hash:
                computed_prefix_hash = prefix_hash
            elif token_ids is not None:
                computed_prefix_hash = hashlib.sha256(
                    bytes(str(list(token_ids[:256])).encode("utf-8"))
                ).hexdigest()
            else:
                computed_prefix_hash = hashlib.sha256(ctx_id.encode("utf-8")).hexdigest()

            now_ms = _now_ms()
            expires_at_ms = now_ms + eff_ttl_ms
            expires_mono = time.monotonic() + (eff_ttl_ms / 1000.0)

            lease = OaspPinLease(
                ctx_id=ctx_id,
                parent_ctx_id=parent_ctx_id,
                tier=effective_tier,
                requested_tier=req_tier,
                blocks=resolved_blocks,
                block_ids=[int(b.block_id) for b in resolved_blocks],
                block_hashes_hex=hashes_hex,
                pinned_tokens=pinned_tokens,
                requested_tokens=requested_tokens,
                block_size=self.hash_block_size,
                prefix_hash=computed_prefix_hash,
                cache_salt=cache_salt,
                created_at_ms=now_ms,
                expires_at_ms=expires_at_ms,
                expires_mono=expires_mono,
                group_block_ids=group_block_ids,
                l15_leased=l15_leased,
                l15_keys_applied=l15_applied,
                l15_offload_keys=offload_keys,
            )
            self._leases[ctx_id] = lease
            self._prefix_hash_to_ctx[computed_prefix_hash] = ctx_id
            if parent_ctx_id:
                self._children.setdefault(parent_ctx_id, set()).add(ctx_id)

            pin_mode = (
                "native_l1_l15"
                if (effective_tier == "l1.5" and l15_leased)
                else "native_l1"
            )
            is_pinned = (len(resolved_blocks) > 0) or (l15_leased and l15_applied > 0)
            return {
                "ok": True,
                "ctx_id": ctx_id,
                "parent_ctx_id": parent_ctx_id,
                "pin_mode": pin_mode,
                "tier": effective_tier,
                "requested_tier": req_tier,
                "pinned": is_pinned,
                "pinned_blocks": len(resolved_blocks),
                "pinned_tokens": pinned_tokens,
                "requested_tokens": requested_tokens,
                "block_size": self.hash_block_size,
                "prefix_hash": computed_prefix_hash,
                "pinned_until_ms": expires_at_ms,
                "ttl_ms": eff_ttl_ms,
                "capped": capped,
                "renewed": is_renewal,
                "l15_leased": l15_leased,
                "l15_keys_applied": l15_applied,
                "l15_offload_enabled": self.l15_offload_enabled,
                "l2_offload_enabled": self.l2_offload_enabled,
            }

    def unpin_kv(
        self,
        ctx_id: str,
        *,
        cascade: bool = False,
        invalidate: bool = False,
    ) -> dict[str, Any]:
        """Release L1/L1.5 KV pin lease for `ctx_id` (and descendants if `cascade`)."""
        with self._lock:
            self.maybe_reap_expired(force=True)
            targets: list[str] = []
            visited: set[str] = set()
            queue: deque[str] = deque([ctx_id])
            while queue:
                cur = queue.popleft()
                if cur in visited:
                    continue
                visited.add(cur)
                targets.append(cur)
                if cascade:
                    for child in sorted(self._children.get(cur, ())):
                        if child not in visited:
                            queue.append(child)

            released_ids: list[str] = []
            total_blocks = 0
            total_tokens = 0
            for cid in targets:
                if cid in self._leases:
                    nb, nt = self._release_single_locked(
                        cid, expired=False, invalidate=invalidate
                    )
                    released_ids.append(cid)
                    total_blocks += nb
                    total_tokens += nt
                elif invalidate and self.l15_offload_enabled:
                    self._apply_l15_release_locked(cid, invalidate=True)

            return {
                "ok": True,
                "ctx_id": ctx_id,
                "cascade": bool(cascade),
                "invalidate": bool(invalidate),
                "released": len(released_ids) > 0,
                "released_ctx_ids": released_ids,
                "released_blocks": total_blocks,
                "released_tokens": total_tokens,
                "pin_mode": "native_l1",
            }

    def hint_kv(
        self,
        ctx_id: str,
        state: str,
        *,
        eta_ms: int | None = None,
        target_tier: str | None = None,
        ttl_ms: int | None = None,
        token_ids: Sequence[int] | None = None,
        cache_salt: str = "",
    ) -> dict[str, Any]:
        """Apply cooperative OASP `ctx.hint` residency transitions (`tool_wait` / `prefetch` / `active` / `cold`).

        - `tool_wait`: Releases L1 VRAM `BlockPool` reference while securing an L1.5 DDR5
          `cpu.retain` lease via `KvHintsEnvelope`, freeing HBM during external tool calls.
        - `prefetch` / `active`: Re-pins cached blocks into L1 VRAM (`BlockPool.touch`),
          signaling `needs_warm_promote=True` if L1 blocks were evicted and need reload from L1.5.
        - `cold`: Releases L1 VRAM ref and releases/invalidates L1.5 lease.
        """
        st = (state or "").strip().lower()
        if st not in ("active", "tool_wait", "prefetch", "cold"):
            return {"ok": False, "ctx_id": ctx_id, "error": f"invalid hint state: {state!r}"}

        with self._lock:
            self.maybe_reap_expired(force=True)
            lease = self._leases.get(ctx_id)
            prev_tier = lease.tier if lease is not None else "cold"
            kv_hints_action: str | None = None
            l15_keys_applied = lease.l15_keys_applied if lease is not None else 0
            needs_warm_promote = False
            eff_ttl_ms = _clamp_ttl_ms(
                ttl_ms
                if ttl_ms is not None
                else (
                    max(1000, lease.expires_at_ms - _now_ms())
                    if lease is not None
                    else None
                )
            )

            # Resolve offload keys if we have hashes or token_ids
            offload_keys: list[Any] = list(lease.l15_offload_keys) if lease is not None else []
            resolved_hashes: list[Any] = []
            if not offload_keys and lease is not None and lease.block_hashes_hex:
                resolved_hashes = [self._hex_to_block_hash(h) for h in lease.block_hashes_hex]
                offload_keys = self._hashes_to_offload_keys(resolved_hashes)
            elif not offload_keys and token_ids:
                resolved_hashes = self.compute_block_hashes(token_ids, cache_salt=cache_salt)
                offload_keys = self._hashes_to_offload_keys(resolved_hashes)

            if st == "tool_wait":
                # 1. Ensure L1.5 DDR5 retention lease is active BEFORE freeing L1 VRAM!
                if self.l15_offload_enabled:
                    l15_ok, applied = self._apply_l15_retain_locked(
                        ctx_id, offload_keys, eff_ttl_ms
                    )
                    kv_hints_action = CPU_RETAIN_ACTION
                    l15_keys_applied = applied
                    if lease is not None:
                        lease.l15_leased = l15_ok
                        lease.l15_keys_applied = applied
                        lease.l15_offload_keys = offload_keys

                # 2. Release L1 VRAM BlockPool reference while keeping lease record alive
                if lease is not None and lease.blocks:
                    self.block_pool.free_blocks(lease.blocks)
                    lease.blocks = []
                    lease.block_ids = []

                new_tier = (
                    target_tier
                    if target_tier in ("l1.5", "l2")
                    else ("l1.5" if self.l15_offload_enabled else "l1.5")
                )
                if lease is not None:
                    lease.tier = new_tier
                return {
                    "ok": True,
                    "ctx_id": ctx_id,
                    "state": st,
                    "prev_tier": prev_tier,
                    "tier": new_tier,
                    "l1_blocks": 0,
                    "l15_leased": bool(lease.l15_leased) if lease else self.l15_offload_enabled,
                    "l15_keys_applied": l15_keys_applied,
                    "kv_hints_action": kv_hints_action,
                    "needs_warm_promote": False,
                    "eta_ms": eta_ms,
                }

            if st in ("prefetch", "active"):
                # Re-acquire L1 VRAM BlockPool ref if blocks are resident in BlockPool
                hashes_to_check = resolved_hashes
                if not hashes_to_check and lease is not None and lease.block_hashes_hex:
                    hashes_to_check = [self._hex_to_block_hash(h) for h in lease.block_hashes_hex]
                elif not hashes_to_check and token_ids:
                    hashes_to_check = self.compute_block_hashes(token_ids, cache_salt=cache_salt)

                l1_blocks: list[Any] = []
                if lease is not None and lease.blocks:
                    l1_blocks = lease.blocks
                elif hashes_to_check:
                    req_toks = (
                        len(token_ids)
                        if token_ids
                        else (lease.requested_tokens if lease else len(hashes_to_check) * self.hash_block_size)
                    )
                    l1_blocks, grp_ids, hit_toks = self._resolve_blocks_for_hashes(
                        hashes_to_check, req_toks
                    )
                    if l1_blocks:
                        self.block_pool.touch(l1_blocks)
                        if lease is not None:
                            lease.blocks = l1_blocks
                            lease.block_ids = [int(b.block_id) for b in l1_blocks]
                            lease.group_block_ids = grp_ids
                            lease.pinned_tokens = hit_toks
                    else:
                        # Blocks evicted from L1 (still in L1.5 DDR5): router can trigger 1-tok warm promote!
                        needs_warm_promote = True

                new_tier = "l1" if (l1_blocks or not self.l15_offload_enabled) else prev_tier
                if lease is not None and l1_blocks:
                    lease.tier = "l1"
                return {
                    "ok": True,
                    "ctx_id": ctx_id,
                    "state": st,
                    "prev_tier": prev_tier,
                    "tier": new_tier,
                    "l1_blocks": len(l1_blocks),
                    "l15_leased": bool(lease.l15_leased) if lease else False,
                    "l15_keys_applied": l15_keys_applied,
                    "kv_hints_action": kv_hints_action,
                    "needs_warm_promote": needs_warm_promote,
                    "eta_ms": eta_ms,
                }

            # state == "cold"
            invalidate = target_tier == "evicted"
            if lease is not None and lease.blocks:
                self.block_pool.free_blocks(lease.blocks)
                lease.blocks = []
                lease.block_ids = []
            if self.l15_offload_enabled and (invalidate or (lease is not None and lease.l15_leased)):
                self._apply_l15_release_locked(ctx_id, invalidate=invalidate)
                kv_hints_action = CPU_INVALIDATE_ACTION if invalidate else CPU_RELEASE_ACTION
                if lease is not None:
                    lease.l15_leased = False
            new_tier = target_tier if target_tier in ("l2", "evicted") else ("evicted" if invalidate else "l2")
            if lease is not None:
                lease.tier = new_tier
            return {
                "ok": True,
                "ctx_id": ctx_id,
                "state": st,
                "prev_tier": prev_tier,
                "tier": new_tier,
                "l1_blocks": 0,
                "l15_leased": False,
                "l15_keys_applied": 0,
                "kv_hints_action": kv_hints_action,
                "needs_warm_promote": False,
                "eta_ms": eta_ms,
            }

    def pin_stats(self, *, detail: bool = False) -> dict[str, Any]:
        """Return live physical L1 + L1.5 residency statistics."""
        with self._lock:
            self.maybe_reap_expired(force=True)
            unique_block_ids: set[int] = set()
            total_pinned_tokens = 0
            for lease in self._leases.values():
                unique_block_ids.update(lease.block_ids)
                if lease.blocks or lease.l15_leased:
                    total_pinned_tokens += lease.pinned_tokens

            total_gpu_blocks = max(0, int(self.block_pool.num_gpu_blocks) - 1)
            free_gpu_blocks = int(self.block_pool.get_num_free_blocks())
            usage_perc = round(float(self.block_pool.get_usage()) * 100.0, 4)
            l15 = self.get_l15_metrics()

            res: dict[str, Any] = {
                "ok": True,
                "pin_mode": "native_l1",
                "active_pins": len(self._leases),
                "pinned_blocks": len(unique_block_ids),
                "pinned_tokens": total_pinned_tokens,
                "total_gpu_blocks": total_gpu_blocks,
                "free_gpu_blocks": free_gpu_blocks,
                "kv_cache_usage_perc": usage_perc,
                "l15_offload_enabled": self.l15_offload_enabled,
                "l15_entries": l15["l15_entries"],
                "l15_retained_entries": l15["l15_retained_entries"],
                "l15_active_leases": l15["l15_active_leases"],
                "l15_hints_applied_total": self.l15_hints_applied_total,
                "l15_invalidations_total": self.l15_invalidations_total,
                "l2_offload_enabled": self.l2_offload_enabled,
                "hash_block_size": self.hash_block_size,
                "pins_created_total": self.pins_created_total,
                "pins_renewed_total": self.pins_renewed_total,
                "pins_released_total": self.pins_released_total,
                "pins_expired_total": self.pins_expired_total,
            }
            if detail:
                res["pins"] = [
                    {
                        "ctx_id": l.ctx_id,
                        "parent_ctx_id": l.parent_ctx_id,
                        "tier": l.tier,
                        "pinned_blocks": len(l.block_ids),
                        "pinned_tokens": l.pinned_tokens,
                        "l15_leased": l.l15_leased,
                        "l15_keys_applied": l.l15_keys_applied,
                        "prefix_hash": l.prefix_hash,
                        "pinned_until_ms": l.expires_at_ms,
                    }
                    for l in self._leases.values()
                ]
            return res

    def get_pin_groups(self) -> dict[str, Any]:
        """Expose parent->children shared prefix physical block tables."""
        with self._lock:
            self.maybe_reap_expired(force=True)
            groups: dict[str, Any] = {}
            for cid, lease in self._leases.items():
                children = sorted(self._children.get(cid, ()))
                if children or lease.parent_ctx_id is None:
                    groups[cid] = {
                        "block_ids": list(lease.block_ids),
                        "tier": lease.tier,
                        "l15_leased": lease.l15_leased,
                        "pinned_tokens": lease.pinned_tokens,
                        "prefix_hash": lease.prefix_hash,
                        "children": children,
                    }
            return {"ok": True, "groups": groups}


# ---------------------------------------------------------------------------
# EngineCore-side Native Scheduler Controller (reprioritize / pause / resume / state)
# ---------------------------------------------------------------------------


@dataclass
class _PausedRequestEntry:
    request: Any
    keep_kv: str
    paused_at_ms: int
    prev_vllm_priority: int
    was_running: bool


class OaspSchedulerController:
    """Native vLLM 0.36 scheduler control plane for OASP 1.0-draft.

    Operates directly on `scheduler.requests`, `scheduler.running`,
    `scheduler.waiting` (`PriorityRequestQueue` / `TalliedRequestQueue`),
    and `scheduler._preempt_request(...)`.
    """

    def __init__(self, scheduler: Any, pin_manager: OaspKvPinManager) -> None:
        self.scheduler = scheduler
        self.pin_manager = pin_manager
        self._lock = threading.RLock()
        self._paused: dict[str, _PausedRequestEntry] = {}
        self.oasp_preemptions_total: int = 0
        self.oasp_reprioritizations_total: int = 0

    @staticmethod
    def oasp_to_vllm_priority(oasp_priority: int) -> int:
        """Map OASP priority (`0..=255`, higher=more urgent) to vLLM (`255 - p`, smaller=more urgent)."""
        clamped = max(0, min(255, int(oasp_priority)))
        return 255 - clamped

    @staticmethod
    def _reheapify_waiting(waiting_queue: Any) -> bool:
        """Re-heapify vLLM 0.36 `PriorityRequestQueue` (unwrapping `TalliedRequestQueue`)."""
        inner = getattr(waiting_queue, "_queue", waiting_queue)
        heap_list = getattr(inner, "_heap", None)
        if isinstance(heap_list, list):
            heapq.heapify(heap_list)
            return True
        return False

    def reprioritize(self, request_id: str, oasp_priority: int) -> dict[str, Any]:
        """Update `req.priority = 255 - oasp_priority` and re-heapify `waiting` if queued."""
        vllm_prio = self.oasp_to_vllm_priority(oasp_priority)
        with self._lock:
            req = self.scheduler.requests.get(request_id)
            in_paused = False
            if req is None and request_id in self._paused:
                req = self._paused[request_id].request
                in_paused = True
            if req is None:
                return {
                    "ok": False,
                    "found": False,
                    "request_id": request_id,
                    "error": f"request not found: {request_id}",
                }

            prev_vllm = int(getattr(req, "priority", 0))
            req.priority = vllm_prio
            reheapified = False
            if not in_paused:
                reheapified = self._reheapify_waiting(self.scheduler.waiting)
            self.oasp_reprioritizations_total += 1
            return {
                "ok": True,
                "found": True,
                "request_id": request_id,
                "oasp_priority": max(0, min(255, int(oasp_priority))),
                "vllm_priority": vllm_prio,
                "prev_vllm_priority": prev_vllm,
                "reheapified": reheapified,
                "paused": in_paused,
                "status": str(getattr(req, "status", "unknown")),
            }

    def pause(
        self,
        request_id: str,
        *,
        keep_kv: str = "l1.5",
        ttl_ms: int = DEFAULT_PIN_TTL_MS,
    ) -> dict[str, Any]:
        """Pause a running or waiting request via `scheduler._preempt_request` and hold until resumed."""
        keep = (keep_kv or "l1.5").strip().lower()
        if keep not in ("l1.5", "drop"):
            keep = "l1.5"

        with self._lock:
            if request_id in self._paused:
                entry = self._paused[request_id]
                return {
                    "ok": True,
                    "request_id": request_id,
                    "state": "paused",
                    "already_paused": True,
                    "keep_kv": entry.keep_kv,
                    "paused_count": len(self._paused),
                }

            req = self.scheduler.requests.get(request_id)
            if req is None:
                return {
                    "ok": False,
                    "found": False,
                    "request_id": request_id,
                    "error": f"request not found: {request_id}",
                }

            prev_prio = int(getattr(req, "priority", 0))
            was_running = req in self.scheduler.running
            l15_retained = False

            if was_running:
                # If keeping KV in DDR5 L1.5, attach a `cpu.retain` hint before preemption
                if keep == "l1.5" and self.pin_manager.l15_offload_enabled:
                    try:
                        req_hashes = getattr(req, "block_hashes", None) or []
                        keys = self.pin_manager._hashes_to_offload_keys(req_hashes)
                        l15_retained, _ = self.pin_manager._apply_l15_retain_locked(
                            request_id, keys, _clamp_ttl_ms(ttl_ms)
                        )
                    except Exception:
                        l15_retained = False

                # Per vLLM 0.36 `_preempt_request` contract: pop from `running` BEFORE calling!
                self.scheduler.running.remove(req)
                self.scheduler._preempt_request(req, time.monotonic())
                # `_preempt_request` prepends `req` back onto `scheduler.waiting`; remove so it stays paused!
                try:
                    self.scheduler.waiting.remove_request(req)
                except ValueError:
                    pass
                self.oasp_preemptions_total += 1
            else:
                try:
                    self.scheduler.waiting.remove_request(req)
                except ValueError:
                    pass

            self._paused[request_id] = _PausedRequestEntry(
                request=req,
                keep_kv=keep,
                paused_at_ms=_now_ms(),
                prev_vllm_priority=prev_prio,
                was_running=was_running,
            )
            return {
                "ok": True,
                "found": True,
                "request_id": request_id,
                "state": "paused",
                "was_running": was_running,
                "keep_kv": keep,
                "l15_retained": l15_retained,
                "num_preemptions": int(getattr(req, "num_preemptions", 0)),
                "paused_count": len(self._paused),
                "active_slots": len(self.scheduler.running),
                "waiting_count": len(self.scheduler.waiting),
            }

    def resume(
        self,
        request_id: str,
        *,
        oasp_priority: int | None = None,
    ) -> dict[str, Any]:
        """Re-enqueue a previously paused request back into `scheduler.waiting`."""
        with self._lock:
            entry = self._paused.pop(request_id, None)
            if entry is None:
                return {
                    "ok": False,
                    "found": False,
                    "request_id": request_id,
                    "error": f"request not paused: {request_id}",
                }

            req = entry.request
            if oasp_priority is not None:
                req.priority = self.oasp_to_vllm_priority(oasp_priority)
            if request_id not in self.scheduler.requests:
                self.scheduler.requests[request_id] = req
            self.scheduler.waiting.add_request(req)
            return {
                "ok": True,
                "found": True,
                "request_id": request_id,
                "state": "queued",
                "vllm_priority": int(getattr(req, "priority", 0)),
                "waiting_count": len(self.scheduler.waiting),
                "paused_count": len(self._paused),
            }

    def engine_state(self) -> dict[str, Any]:
        """Return real live vLLM 0.36 scheduler + L1/L1.5 KV residency telemetry."""
        with self._lock:
            sched = self.scheduler
            running = list(getattr(sched, "running", ()))
            waiting = list(getattr(sched, "waiting", ()))
            active_slots = len(running)
            max_slots = int(
                getattr(sched, "max_num_running_reqs", None)
                or getattr(getattr(sched, "scheduler_config", None), "max_num_seqs", 256)
                or 256
            )

            prefill_queue_tokens = 0
            for req in waiting:
                num_toks = int(getattr(req, "num_tokens", 0) or getattr(req, "num_prompt_tokens", 0))
                comp_toks = int(getattr(req, "num_computed_tokens", 0))
                prefill_queue_tokens += max(0, num_toks - comp_toks)
            for req in running:
                num_prompt = int(getattr(req, "num_prompt_tokens", 0))
                comp_toks = int(getattr(req, "num_computed_tokens", 0))
                if comp_toks < num_prompt:
                    prefill_queue_tokens += num_prompt - comp_toks

            pin_st = self.pin_manager.pin_stats(detail=False)
            total_gpu_blocks = int(pin_st.get("total_gpu_blocks", 0))
            free_gpu_blocks = int(pin_st.get("free_gpu_blocks", 0))
            used_blocks = max(0, total_gpu_blocks - free_gpu_blocks)
            l1_tokens = used_blocks * self.pin_manager.hash_block_size
            l1_pct = float(pin_st.get("kv_cache_usage_perc", 0.0))

            sched_preempts = int(getattr(sched, "_num_preempted_reqs", 0))
            # Avoid double-counting when `_preempt_request` also increments `_num_preempted_reqs`
            preemptions_total = max(sched_preempts, self.oasp_preemptions_total)

            return {
                "ok": True,
                "ts_ms": _now_ms(),
                "active_slots": active_slots,
                "max_slots": max_slots,
                "waiting_count": len(waiting),
                "paused_count": len(self._paused),
                "prefill_queue_tokens": prefill_queue_tokens,
                "l1_pct": l1_pct,
                "l1_tokens": l1_tokens,
                "total_gpu_blocks": total_gpu_blocks,
                "free_gpu_blocks": free_gpu_blocks,
                "l15_entries": int(pin_st.get("l15_entries", 0)),
                "l15_retained_entries": int(pin_st.get("l15_retained_entries", 0)),
                "l15_offload_enabled": bool(pin_st.get("l15_offload_enabled", False)),
                "l2_offload_enabled": bool(pin_st.get("l2_offload_enabled", False)),
                "preemptions_total": preemptions_total,
                "reprioritizations_total": self.oasp_reprioritizations_total,
                "pinned_blocks": int(pin_st.get("pinned_blocks", 0)),
                "pinned_tokens": int(pin_st.get("pinned_tokens", 0)),
                "active_pins": int(pin_st.get("active_pins", 0)),
                "overload": (active_slots >= max_slots and len(waiting) > 0) or (l1_pct >= 95.0),
            }


# ---------------------------------------------------------------------------
# EngineCore attachment helpers (called by patch OR runtime hook)
# ---------------------------------------------------------------------------


def get_or_create_pin_manager(engine_core: Any) -> OaspKvPinManager:
    """Lazily attach and return the `OaspKvPinManager` on an `EngineCore`."""
    mgr = getattr(engine_core, "_oasp_kv_pin_manager", None)
    if mgr is None:
        mgr = OaspKvPinManager.from_engine_core(engine_core)
        engine_core._oasp_kv_pin_manager = mgr
    return mgr


def get_or_create_scheduler_controller(engine_core: Any) -> OaspSchedulerController:
    """Lazily attach and return the `OaspSchedulerController` on an `EngineCore`."""
    ctrl = getattr(engine_core, "_oasp_scheduler_controller", None)
    if ctrl is None:
        mgr = get_or_create_pin_manager(engine_core)
        ctrl = OaspSchedulerController(engine_core.scheduler, mgr)
        engine_core._oasp_scheduler_controller = ctrl
    return ctrl


def engine_core_step_reap_hook(engine_core: Any) -> None:
    """Zero-cost per-step lazy TTL expiry check invoked from `EngineCore.step()`."""
    mgr = getattr(engine_core, "_oasp_kv_pin_manager", None)
    if mgr is not None and (mgr._leases or mgr.l15_offload_enabled):
        mgr.maybe_reap_expired(force=False)


def engine_core_oasp_pin_kv(engine_core: Any, req: dict[str, Any]) -> dict[str, Any]:
    mgr = get_or_create_pin_manager(engine_core)
    return mgr.pin_kv(
        ctx_id=str(req.get("ctx_id", "")),
        token_ids=req.get("token_ids"),
        block_hashes_hex=req.get("block_hashes"),
        prefix_hash=req.get("prefix_hash"),
        cache_salt=str(req.get("cache_salt") or ""),
        ttl_ms=req.get("pin_ttl_ms") or req.get("ttl_ms"),
        tier=str(req.get("tier") or "l1"),
        parent_ctx_id=req.get("parent_ctx_id"),
        keep_l1_on_l15=bool(req.get("keep_l1_on_l15", False)),
    )


def engine_core_oasp_unpin_kv(engine_core: Any, req: dict[str, Any]) -> dict[str, Any]:
    mgr = get_or_create_pin_manager(engine_core)
    return mgr.unpin_kv(
        ctx_id=str(req.get("ctx_id", "")),
        cascade=bool(req.get("cascade", False)),
        invalidate=bool(req.get("invalidate", False)),
    )


def engine_core_oasp_hint_kv(engine_core: Any, req: dict[str, Any]) -> dict[str, Any]:
    mgr = get_or_create_pin_manager(engine_core)
    return mgr.hint_kv(
        ctx_id=str(req.get("ctx_id", "")),
        state=str(req.get("state", "")),
        eta_ms=req.get("eta_ms"),
        target_tier=req.get("target_tier"),
        ttl_ms=req.get("ttl_ms") or req.get("pin_ttl_ms"),
        token_ids=req.get("token_ids"),
        cache_salt=str(req.get("cache_salt") or ""),
    )


def engine_core_oasp_pin_stats(engine_core: Any, detail: bool = False) -> dict[str, Any]:
    mgr = get_or_create_pin_manager(engine_core)
    return mgr.pin_stats(detail=bool(detail))


def engine_core_oasp_get_pin_groups(engine_core: Any) -> dict[str, Any]:
    mgr = get_or_create_pin_manager(engine_core)
    return mgr.get_pin_groups()


def engine_core_oasp_reprioritize(engine_core: Any, req: dict[str, Any]) -> dict[str, Any]:
    ctrl = get_or_create_scheduler_controller(engine_core)
    return ctrl.reprioritize(
        request_id=str(req.get("request_id", "")),
        oasp_priority=int(req.get("oasp_priority", req.get("priority", 140))),
    )


def engine_core_oasp_pause(engine_core: Any, req: dict[str, Any]) -> dict[str, Any]:
    ctrl = get_or_create_scheduler_controller(engine_core)
    return ctrl.pause(
        request_id=str(req.get("request_id", "")),
        keep_kv=str(req.get("keep_kv", "l1.5")),
        ttl_ms=int(req.get("ttl_ms") or DEFAULT_PIN_TTL_MS),
    )


def engine_core_oasp_resume(engine_core: Any, req: dict[str, Any]) -> dict[str, Any]:
    ctrl = get_or_create_scheduler_controller(engine_core)
    oasp_prio = req.get("oasp_priority")
    return ctrl.resume(
        request_id=str(req.get("request_id", "")),
        oasp_priority=int(oasp_prio) if oasp_prio is not None else None,
    )


def engine_core_oasp_engine_state(engine_core: Any) -> dict[str, Any]:
    ctrl = get_or_create_scheduler_controller(engine_core)
    return ctrl.engine_state()


# ---------------------------------------------------------------------------
# Cross-process EngineCore utility dispatcher (AsyncMPClient / InprocClient)
# ---------------------------------------------------------------------------


async def _call_engine_utility(
    engine_client: Any, method_name: str, *args: Any
) -> list[dict[str, Any]]:
    """Invoke an `EngineCore` utility method across MP ZMQ or Inproc clients."""
    core_client = getattr(engine_client, "engine_core", None)

    if core_client is not None and hasattr(core_client, "call_utility_all_async"):
        results = await core_client.call_utility_all_async(method_name, *args)
        return list(results) if isinstance(results, list) else [results]

    if core_client is not None and hasattr(core_client, "call_utility_async"):
        res = await core_client.call_utility_async(method_name, *args)
        return [res]

    inner_core = getattr(core_client, "engine_core", None) if core_client is not None else None
    if inner_core is not None and hasattr(inner_core, method_name):
        return [getattr(inner_core, method_name)(*args)]

    if hasattr(engine_client, method_name):
        fn = getattr(engine_client, method_name)
        res = fn(*args)
        if hasattr(res, "__await__"):
            res = await res
        return [res]

    raise RuntimeError(
        f"Engine client {type(engine_client).__name__} does not support "
        f"OASP utility method {method_name!r}; ensure patch_vllm_oasp_native_kv is applied."
    )


def _merge_pin_stats(per_engine: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge `/internal/kv/pin_stats` across 1 or more DP engines."""
    if not per_engine:
        return {
            "ok": False,
            "pin_mode": "native_l1",
            "active_pins": 0,
            "pinned_blocks": 0,
            "pinned_tokens": 0,
            "total_gpu_blocks": 0,
            "free_gpu_blocks": 0,
            "kv_cache_usage_perc": 0.0,
            "l15_offload_enabled": False,
            "l15_entries": 0,
            "l2_offload_enabled": False,
        }
    if len(per_engine) == 1:
        return dict(per_engine[0])

    total_blocks = sum(int(r.get("total_gpu_blocks", 0)) for r in per_engine)
    free_blocks = sum(int(r.get("free_gpu_blocks", 0)) for r in per_engine)
    usage = (
        round((1.0 - (free_blocks / total_blocks)) * 100.0, 4)
        if total_blocks > 0
        else 0.0
    )
    merged: dict[str, Any] = {
        "ok": all(bool(r.get("ok")) for r in per_engine),
        "pin_mode": "native_l1",
        "active_pins": max(int(r.get("active_pins", 0)) for r in per_engine),
        "pinned_blocks": sum(int(r.get("pinned_blocks", 0)) for r in per_engine),
        "pinned_tokens": max(int(r.get("pinned_tokens", 0)) for r in per_engine),
        "total_gpu_blocks": total_blocks,
        "free_gpu_blocks": free_blocks,
        "kv_cache_usage_perc": usage,
        "l15_offload_enabled": any(bool(r.get("l15_offload_enabled")) for r in per_engine),
        "l15_entries": sum(int(r.get("l15_entries", 0)) for r in per_engine),
        "l15_retained_entries": sum(int(r.get("l15_retained_entries", 0)) for r in per_engine),
        "l2_offload_enabled": any(bool(r.get("l2_offload_enabled")) for r in per_engine),
        "dp_engines": len(per_engine),
    }
    if any("pins" in r for r in per_engine):
        merged["pins"] = per_engine[0].get("pins", [])
    return merged


def _merge_engine_states(per_engine: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge `/internal/oasp/engine_state` across 1 or more DP engines."""
    if not per_engine:
        return {
            "ok": False,
            "active_slots": 0,
            "max_slots": 0,
            "waiting_count": 0,
            "paused_count": 0,
            "prefill_queue_tokens": 0,
            "l1_pct": 0.0,
            "l1_tokens": 0,
            "l15_entries": 0,
            "preemptions_total": 0,
            "pinned_blocks": 0,
            "pinned_tokens": 0,
        }
    if len(per_engine) == 1:
        return dict(per_engine[0])

    tot_blocks = sum(int(r.get("total_gpu_blocks", 0)) for r in per_engine)
    free_blocks = sum(int(r.get("free_gpu_blocks", 0)) for r in per_engine)
    l1_pct = round((1.0 - (free_blocks / tot_blocks)) * 100.0, 4) if tot_blocks > 0 else 0.0
    return {
        "ok": all(bool(r.get("ok")) for r in per_engine),
        "ts_ms": _now_ms(),
        "active_slots": sum(int(r.get("active_slots", 0)) for r in per_engine),
        "max_slots": sum(int(r.get("max_slots", 0)) for r in per_engine),
        "waiting_count": sum(int(r.get("waiting_count", 0)) for r in per_engine),
        "paused_count": sum(int(r.get("paused_count", 0)) for r in per_engine),
        "prefill_queue_tokens": sum(int(r.get("prefill_queue_tokens", 0)) for r in per_engine),
        "l1_pct": l1_pct,
        "l1_tokens": sum(int(r.get("l1_tokens", 0)) for r in per_engine),
        "total_gpu_blocks": tot_blocks,
        "free_gpu_blocks": free_blocks,
        "l15_entries": sum(int(r.get("l15_entries", 0)) for r in per_engine),
        "l15_retained_entries": sum(int(r.get("l15_retained_entries", 0)) for r in per_engine),
        "l15_offload_enabled": any(bool(r.get("l15_offload_enabled")) for r in per_engine),
        "l2_offload_enabled": any(bool(r.get("l2_offload_enabled")) for r in per_engine),
        "preemptions_total": sum(int(r.get("preemptions_total", 0)) for r in per_engine),
        "pinned_blocks": sum(int(r.get("pinned_blocks", 0)) for r in per_engine),
        "pinned_tokens": max(int(r.get("pinned_tokens", 0)) for r in per_engine),
        "active_pins": max(int(r.get("active_pins", 0)) for r in per_engine),
        "overload": any(bool(r.get("overload")) for r in per_engine),
        "dp_engines": len(per_engine),
    }


# ---------------------------------------------------------------------------
# Tokenization helper matching `/v1/chat/completions` & `/tokenize`
# ---------------------------------------------------------------------------


def bpe_safe_trim_token_ids(token_ids: list[int], tokenizer: Any = None) -> tuple[list[int], int]:
    """OASP §7.1 BPE-safe boundary trim for eager warm-up.

    Excludes the final token if its byte sequence could merge with a following
    child-fork token under BPE (i.e. non-special trailing token), preventing
    boundary tokenization mismatches on subsequent child forks.
    """
    if len(token_ids) <= 1:
        return list(token_ids), 0
    last_id = int(token_ids[-1])
    if tokenizer is not None:
        special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
        if last_id in special_ids:
            return list(token_ids), 0
    return list(token_ids[:-1]), 1


async def _resolve_token_ids(
    raw_request: Any,
    payload: dict[str, Any],
) -> list[int]:
    """Resolve `token_ids` directly or render `messages` via vLLM's own ServingTokenization."""
    direct = payload.get("token_ids")
    if isinstance(direct, list) and direct:
        return [int(t) for t in direct]

    messages = payload.get("messages")
    if not messages:
        return []

    app_state = getattr(getattr(raw_request, "app", None), "state", None)
    serving_tok = getattr(app_state, "serving_tokenization", None)
    if serving_tok is not None:
        from vllm.entrypoints.serve.engine.protocol import ErrorResponse
        from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest

        tok_kwargs: dict[str, Any] = {
            "messages": messages,
            "add_generation_prompt": bool(payload.get("add_generation_prompt", True)),
        }
        if payload.get("model"):
            tok_kwargs["model"] = payload["model"]
        if payload.get("tools"):
            tok_kwargs["tools"] = payload["tools"]
        if payload.get("chat_template_kwargs"):
            tok_kwargs["chat_template_kwargs"] = payload["chat_template_kwargs"]
        if payload.get("reasoning_effort") is not None:
            tok_kwargs["reasoning_effort"] = payload["reasoning_effort"]

        tok_req = TokenizeChatRequest(**tok_kwargs)
        tok_resp = await serving_tok.create_tokenize(tok_req, raw_request)
        if isinstance(tok_resp, ErrorResponse):
            raise ValueError(f"vLLM tokenization error: {tok_resp.error.message}")
        return [int(t) for t in tok_resp.tokens]

    engine_client = getattr(app_state, "engine_client", None)
    if engine_client is not None and hasattr(engine_client, "get_tokenizer"):
        tokenizer = engine_client.get_tokenizer()
        if hasattr(tokenizer, "apply_chat_template"):
            extra = dict(payload.get("chat_template_kwargs") or {})
            if payload.get("tools"):
                extra["tools"] = payload["tools"]
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=bool(payload.get("add_generation_prompt", True)),
                **extra,
            )
            return [int(t) for t in ids]
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        return [int(t) for t in tokenizer.encode(joined)]

    raise RuntimeError("No vLLM tokenizer available on app.state to tokenize messages")


class _OaspZeroCopyPrompt:
    """Lightweight sequence wrapper over a C-contiguous int32 ndarray.

    Allows vLLM's `OutputProcessor` / `FastIncrementalDetokenizer` to inspect
    `len()` and the tiny prompt tail (via native `int` / `list[int]` slices)
    without ever allocating a 795K-element Python `list[int]`, while letting
    `_with_packed_prompt` forward `_oasp_int32_arr` out-of-band over ZMQ in 1us.
    """

    __slots__ = ("_oasp_int32_arr",)

    def __init__(self, arr: Any) -> None:
        self._oasp_int32_arr = arr

    def __len__(self) -> int:
        return int(self._oasp_int32_arr.shape[0])

    def __bool__(self) -> bool:
        return bool(self._oasp_int32_arr.shape[0] > 0)

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            return self._oasp_int32_arr[idx].tolist()
        return int(self._oasp_int32_arr[idx])

    def __iter__(self):
        return iter(self._oasp_int32_arr.tolist())


class _OaspPrehashProxy:
    """Minimal Request-like proxy for `vllm.v1.core.kv_cache_utils.get_request_block_hasher`."""

    __slots__ = (
        "prompt_token_ids",
        "all_token_ids",
        "_all_token_ids",
        "num_tokens",
        "cache_salt",
        "lora_request",
        "mm_features",
        "block_hashes",
        "prompt_embeds",
        "num_hash_lookahead_tokens",
    )

    def __init__(
        self,
        tokens: Any,
        salt: str | None,
        existing_hashes: list[Any] | None = None,
    ) -> None:
        self.prompt_token_ids = tokens
        self.all_token_ids = tokens
        self._all_token_ids = tokens
        self.num_tokens = int(len(tokens))
        self.cache_salt = salt
        self.lora_request = None
        self.mm_features = []
        self.block_hashes = list(existing_hashes) if existing_hashes else []
        self.prompt_embeds = None
        self.num_hash_lookahead_tokens = 0


def _install_zero_copy_prompt_hook() -> None:
    """Wrap `vllm.v1.engine.core_client._with_packed_prompt` so `_OaspZeroCopyPrompt`
    bypasses the O(N) Python-list -> array('i') copy loop on every forked Swarm request."""
    try:
        import msgspec
        from vllm.v1.engine import core_client as _cc

        orig = getattr(_cc, "_with_packed_prompt", None)
        if orig is None or getattr(orig, "_oasp_zero_copy_wrapped", False):
            return

        def _oasp_with_packed_prompt(request: Any) -> Any:
            pids = getattr(request, "prompt_token_ids", None)
            if pids is not None and hasattr(pids, "_oasp_int32_arr"):
                return msgspec.structs.replace(
                    request, prompt_token_ids=pids._oasp_int32_arr
                )
            return orig(request)

        _oasp_with_packed_prompt._oasp_zero_copy_wrapped = True  # type: ignore[attr-defined]
        _cc._with_packed_prompt = _oasp_with_packed_prompt  # type: ignore[assignment]
        logger.info("Installed OASP zero-copy `_with_packed_prompt` int32 ndarray hook")
    except Exception as exc:
        logger.debug("Zero-copy `_with_packed_prompt` hook skipped: %s", exc)


# ---------------------------------------------------------------------------
# FastAPI Router: `/internal/kv/*` + `/internal/oasp/*`
# ---------------------------------------------------------------------------


def build_oasp_kv_router() -> Any:
    """Create the FastAPI `APIRouter` for `/internal/kv/*` and `/internal/oasp/*`."""
    from fastapi import APIRouter, Query, Request
    from fastapi.responses import JSONResponse

    router = APIRouter(tags=["oasp-native-kv"])

    @router.post("/internal/kv/warm")
    async def internal_kv_warm(raw_request: Request):
        t0 = time.monotonic()
        try:
            payload = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": f"invalid json: {exc}"},
            )

        ctx_id = str(payload.get("ctx_id") or f"ctx_{uuid.uuid4().hex[:12]}")
        cache_salt = str(payload.get("cache_salt") or "")
        pin_ttl_ms = payload.get("pin_ttl_ms") or payload.get("ttl_ms")
        tier = str(payload.get("tier") or "l1")
        parent_ctx_id = payload.get("parent_ctx_id")
        bpe_trim = bool(payload.get("bpe_boundary_trim", False))
        engine_client = raw_request.app.state.engine_client

        try:
            token_ids = await _resolve_token_ids(raw_request, payload)
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "ctx_id": ctx_id, "error": str(exc)},
            )

        if not token_ids:
            return JSONResponse(
                status_code=400,
                content={
                    "ok": False,
                    "ctx_id": ctx_id,
                    "error": "warm requires non-empty messages or token_ids",
                },
            )

        # Cache un-trimmed prefix as C-contiguous int32 ndarray + precomputed parent block_hashes
        # so `/internal/oasp/ctx_generate` skips 795K BPE tokenization, Python-list Msgpack,
        # TokenBuffer(list) copy, AND 12,417x sha256 block hashing per forked child!
        import numpy as _np
        ctx_cache = getattr(raw_request.app.state, "_oasp_ctx_token_cache", None)
        if ctx_cache is None:
            ctx_cache = {}
            raw_request.app.state._oasp_ctx_token_cache = ctx_cache
        if len(ctx_cache) >= 256 and ctx_id not in ctx_cache:
            try:
                ctx_cache.pop(next(iter(ctx_cache)))
            except StopIteration:
                pass
        base_arr = _np.ascontiguousarray(token_ids, dtype=_np.int32)
        parent_block_hashes: list[Any] | None = None
        req_hasher: Any = None
        try:
            from vllm.utils.hashing import get_hash_fn_by_name
            from vllm.v1.core.kv_cache_utils import (
                get_request_block_hasher,
                init_none_hash,
                resolve_kv_cache_block_sizes,
            )

            vcfg = getattr(engine_client, "vllm_config", None)
            ccfg = getattr(vcfg, "cache_config", None)
            bsz = int(getattr(ccfg, "block_size", 64) or 64)
            try:
                if vcfg is not None:
                    _, bsz = resolve_kv_cache_block_sizes(vcfg)
            except Exception:
                pass
            halgo = str(getattr(ccfg, "prefix_caching_hash_algo", "sha256") or "sha256")
            num_lookahead = int(getattr(vcfg, "num_hash_lookahead_tokens", 0) or 0)
            hfn = get_hash_fn_by_name(halgo)
            init_none_hash(hfn)
            req_hasher = get_request_block_hasher(bsz, hfn, num_lookahead)
            # CRITICAL: hash native Python `int` tokens (via `_OaspZeroCopyPrompt` /
            # `TokenBuffer`), NEVER raw `np.int32` scalars whose sha256 tuple encoding differs!
            parent_block_hashes = list(
                req_hasher(_OaspPrehashProxy(_OaspZeroCopyPrompt(base_arr), cache_salt or None))
            )
            logger.info(
                "OASP warm prehashed %d blocks (bsz=%d, lookahead=%d, algo=%s) for ctx=%s",
                len(parent_block_hashes),
                bsz,
                num_lookahead,
                halgo,
                ctx_id,
            )
        except Exception as _he:
            logger.warning("Precomputing parent block_hashes skipped: %s", _he)
            parent_block_hashes = None
            req_hasher = None
        ctx_cache[ctx_id] = (base_arr, parent_block_hashes, req_hasher, cache_salt or None)

        trimmed_count = 0
        if bpe_trim:
            tok_obj = (
                engine_client.get_tokenizer()
                if hasattr(engine_client, "get_tokenizer")
                else None
            )
            token_ids, trimmed_count = bpe_safe_trim_token_ids(token_ids, tok_obj)

        pin_req: dict[str, Any] = {
            "ctx_id": ctx_id,
            "token_ids": token_ids,
            "cache_salt": cache_salt,
            "pin_ttl_ms": pin_ttl_ms,
            "tier": tier,
            "parent_ctx_id": parent_ctx_id,
        }
        pre_results = await _call_engine_utility(engine_client, "oasp_pin_kv", pin_req)
        pre_res = pre_results[0] if pre_results else {}
        block_size = max(1, int(pre_res.get("block_size") or 16))
        expected_full_tokens = (len(token_ids) // block_size) * block_size

        warm_fast_path = (
            bool(pre_res.get("ok"))
            and expected_full_tokens > 0
            and int(pre_res.get("pinned_tokens", 0)) >= expected_full_tokens
        )

        if warm_fast_path:
            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
            return JSONResponse(
                content={
                    **pre_res,
                    "warm_fast_path": True,
                    "prompt_tokens": len(token_ids) + trimmed_count,
                    "bpe_trimmed_tokens": trimmed_count,
                    "cached_tokens": int(pre_res.get("pinned_tokens", 0)),
                    "warm_elapsed_ms": elapsed_ms,
                }
            )

        # Trigger real 1-token prefill into vLLM Automatic Prefix Cache (with native KvHintsEnvelope if L1.5!)
        try:
            from vllm.inputs.llm import TokensPrompt
            from vllm.sampling_params import SamplingParams

            prompt_dict: dict[str, Any] = {"prompt_token_ids": token_ids}
            if cache_salt:
                prompt_dict["cache_salt"] = cache_salt
            prompt = TokensPrompt(**prompt_dict)
            sampling_params = SamplingParams(max_tokens=1, temperature=0.0)
            req_id = f"oasp-warm-{ctx_id}-{uuid.uuid4().hex[:8]}"

            gen_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "sampling_params": sampling_params,
                "request_id": req_id,
            }
            if tier.lower() in ("l1.5", "l2"):
                gen_kwargs["session_id"] = ctx_id
                gen_kwargs["kv_hints"] = build_cpu_retain_envelope(
                    ctx_id, _clamp_ttl_ms(pin_ttl_ms) / 1000.0
                )

            cached_before = 0
            async for out in engine_client.generate(**gen_kwargs):
                if getattr(out, "num_cached_tokens", None) is not None:
                    cached_before = int(out.num_cached_tokens)
        except Exception as exc:
            return JSONResponse(
                status_code=500,
                content={
                    "ok": False,
                    "ctx_id": ctx_id,
                    "error": f"warm 1-token prefill failed: {exc}",
                },
            )

        post_results = await _call_engine_utility(engine_client, "oasp_pin_kv", pin_req)
        post_res = post_results[0] if post_results else {"ok": False}
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        return JSONResponse(
            content={
                **post_res,
                "warm_fast_path": False,
                "prompt_tokens": len(token_ids) + trimmed_count,
                "bpe_trimmed_tokens": trimmed_count,
                "cached_tokens": max(cached_before, int(post_res.get("pinned_tokens", 0))),
                "warm_elapsed_ms": elapsed_ms,
            }
        )

    @router.post("/internal/kv/pin")
    async def internal_kv_pin(raw_request: Request):
        try:
            payload = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": f"invalid json: {exc}"},
            )

        ctx_id = str(payload.get("ctx_id") or "")
        if not ctx_id:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": "ctx_id is required"},
            )

        token_ids: list[int] | None = None
        if payload.get("token_ids") or payload.get("messages"):
            try:
                token_ids = await _resolve_token_ids(raw_request, payload)
            except Exception as exc:
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "ctx_id": ctx_id, "error": str(exc)},
                )

        pin_req = {
            "ctx_id": ctx_id,
            "token_ids": token_ids,
            "block_hashes": payload.get("block_hashes"),
            "prefix_hash": payload.get("prefix_hash"),
            "cache_salt": str(payload.get("cache_salt") or ""),
            "pin_ttl_ms": payload.get("pin_ttl_ms") or payload.get("ttl_ms"),
            "tier": str(payload.get("tier") or "l1"),
            "parent_ctx_id": payload.get("parent_ctx_id"),
            "keep_l1_on_l15": bool(payload.get("keep_l1_on_l15", False)),
        }
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(engine_client, "oasp_pin_kv", pin_req)
        res = results[0] if results else {"ok": False, "ctx_id": ctx_id}
        return JSONResponse(content=res, status_code=200 if res.get("ok") else 400)

    @router.post("/internal/kv/unpin")
    async def internal_kv_unpin(raw_request: Request):
        try:
            payload = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": f"invalid json: {exc}"},
            )

        ctx_id = str(payload.get("ctx_id") or "")
        if not ctx_id:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": "ctx_id is required"},
            )

        unpin_req = {
            "ctx_id": ctx_id,
            "cascade": bool(payload.get("cascade", False)),
            "invalidate": bool(payload.get("invalidate", False)),
        }
        ctx_cache = getattr(raw_request.app.state, "_oasp_ctx_token_cache", None)
        if isinstance(ctx_cache, dict):
            ctx_cache.pop(ctx_id, None)
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(engine_client, "oasp_unpin_kv", unpin_req)
        res = results[0] if results else {"ok": True, "ctx_id": ctx_id, "released": False}
        return JSONResponse(content=res)

    @router.post("/internal/kv/hint")
    async def internal_kv_hint(raw_request: Request):
        try:
            payload = await raw_request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": f"invalid json: {exc}"},
            )

        ctx_id = str(payload.get("ctx_id") or "")
        state = str(payload.get("state") or "")
        if not ctx_id or not state:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": "ctx_id and state are required"},
            )

        token_ids: list[int] | None = None
        if payload.get("token_ids") or payload.get("messages"):
            try:
                token_ids = await _resolve_token_ids(raw_request, payload)
            except Exception:
                token_ids = None

        hint_req = {
            "ctx_id": ctx_id,
            "state": state,
            "eta_ms": payload.get("eta_ms"),
            "target_tier": payload.get("target_tier"),
            "ttl_ms": payload.get("ttl_ms") or payload.get("pin_ttl_ms"),
            "token_ids": token_ids,
            "cache_salt": str(payload.get("cache_salt") or ""),
        }
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(engine_client, "oasp_hint_kv", hint_req)
        res = results[0] if results else {"ok": False, "ctx_id": ctx_id}

        # If prefetch requested L1 promotion and blocks were evicted to L1.5, trigger 1-tok warm!
        if res.get("ok") and res.get("needs_warm_promote") and token_ids:
            try:
                from vllm.inputs.llm import TokensPrompt
                from vllm.sampling_params import SamplingParams

                prompt = TokensPrompt(prompt_token_ids=token_ids)
                sp = SamplingParams(max_tokens=1, temperature=0.0)
                req_id = f"oasp-prefetch-{ctx_id}-{uuid.uuid4().hex[:8]}"
                async for _ in engine_client.generate(
                    prompt=prompt,
                    sampling_params=sp,
                    request_id=req_id,
                    session_id=ctx_id,
                ):
                    pass
                pin_res = await _call_engine_utility(
                    engine_client,
                    "oasp_pin_kv",
                    {
                        "ctx_id": ctx_id,
                        "token_ids": token_ids,
                        "ttl_ms": payload.get("ttl_ms"),
                        "tier": "l1",
                    },
                )
                if pin_res and pin_res[0].get("ok"):
                    res["tier"] = "l1"
                    res["l1_blocks"] = pin_res[0].get("pinned_blocks", 0)
                    res["promoted_from_l15"] = True
            except Exception as exc:
                res["promote_warning"] = str(exc)

        return JSONResponse(content=res, status_code=200 if res.get("ok") else 400)

    @router.get("/internal/kv/pin_stats")
    async def internal_kv_pin_stats(
        raw_request: Request,
        detail: bool = Query(default=False),
    ):
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(
            engine_client, "oasp_pin_stats", bool(detail)
        )
        return JSONResponse(content=_merge_pin_stats(results))

    @router.get("/internal/kv/pin_groups")
    async def internal_kv_pin_groups(raw_request: Request):
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(engine_client, "oasp_get_pin_groups")
        return JSONResponse(content=results[0] if results else {"ok": True, "groups": {}})

    # --- Native OASP Scheduler Control Plane Endpoints ---

    @router.post("/internal/oasp/reprioritize")
    async def internal_oasp_reprioritize(raw_request: Request):
        try:
            payload = await raw_request.json()
        except Exception as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"invalid json: {exc}"})
        req_id = str(payload.get("request_id") or "")
        if not req_id:
            return JSONResponse(status_code=400, content={"ok": False, "error": "request_id is required"})
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(engine_client, "oasp_reprioritize", payload)
        for r in results:
            if r.get("found"):
                return JSONResponse(content=r, status_code=200)
        return JSONResponse(content=results[0] if results else {"ok": False, "found": False}, status_code=404)

    @router.post("/internal/oasp/pause")
    async def internal_oasp_pause(raw_request: Request):
        try:
            payload = await raw_request.json()
        except Exception as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"invalid json: {exc}"})
        req_id = str(payload.get("request_id") or "")
        if not req_id:
            return JSONResponse(status_code=400, content={"ok": False, "error": "request_id is required"})
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(engine_client, "oasp_pause", payload)
        for r in results:
            if r.get("ok"):
                return JSONResponse(content=r, status_code=200)
        return JSONResponse(content=results[0] if results else {"ok": False, "found": False}, status_code=404)

    @router.post("/internal/oasp/resume")
    async def internal_oasp_resume(raw_request: Request):
        try:
            payload = await raw_request.json()
        except Exception as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"invalid json: {exc}"})
        req_id = str(payload.get("request_id") or "")
        if not req_id:
            return JSONResponse(status_code=400, content={"ok": False, "error": "request_id is required"})
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(engine_client, "oasp_resume", payload)
        for r in results:
            if r.get("ok"):
                return JSONResponse(content=r, status_code=200)
        return JSONResponse(content=results[0] if results else {"ok": False, "found": False}, status_code=404)

    @router.get("/internal/oasp/engine_state")
    async def internal_oasp_engine_state(raw_request: Request):
        engine_client = raw_request.app.state.engine_client
        results = await _call_engine_utility(engine_client, "oasp_engine_state")
        merged = _merge_engine_states(results)
        merged["supports_ctx_generate"] = True
        return JSONResponse(content=merged)

    @router.post("/internal/oasp/ctx_generate")
    async def internal_oasp_ctx_generate(raw_request: Request):
        """Engine-native zero-retokenization OASP execution over cached prefix token_ids."""
        import json as _json
        from fastapi.responses import StreamingResponse

        try:
            payload = await raw_request.json()
        except Exception as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"invalid json: {exc}"})

        prefix_ctx_id = str(payload.get("prefix_ctx_id") or payload.get("ctx_id") or "")
        suffix_messages = payload.get("suffix_messages") or []
        ctx_cache = getattr(raw_request.app.state, "_oasp_ctx_token_cache", None)
        if not prefix_ctx_id or not isinstance(ctx_cache, dict) or prefix_ctx_id not in ctx_cache:
            return JSONResponse(
                status_code=404,
                content={"ok": False, "code": "CTX_NOT_CACHED", "prefix_ctx_id": prefix_ctx_id},
            )

        import numpy as _np

        cached_entry = ctx_cache[prefix_ctx_id]
        if isinstance(cached_entry, tuple) and len(cached_entry) == 4:
            base_arr, parent_block_hashes, req_hasher, cached_salt = cached_entry
        elif isinstance(cached_entry, tuple) and len(cached_entry) == 3:
            base_raw, parent_block_hashes, cached_salt = cached_entry
            base_arr = _np.ascontiguousarray(base_raw, dtype=_np.int32)
            req_hasher = None
        else:
            base_arr = _np.ascontiguousarray(cached_entry, dtype=_np.int32)
            parent_block_hashes, req_hasher, cached_salt = None, None, None
        ct_kwargs = payload.get("chat_template_kwargs")
        cache_salt = str(payload.get("cache_salt") or "")
        max_tokens = max(1, int(payload.get("max_tokens") or 128))
        temperature = float(payload.get("temperature", 0.0))
        top_p = float(payload.get("top_p", 1.0))
        vllm_prio = int(payload.get("priority", 0))
        stream_mode = bool(payload.get("stream", True))

        # Fast bit-exact anchor-diff tokenization on tiny suffix (~0.25 ms vs ~800 ms for 716K prefix!)
        anchor_msgs = [
            {"role": "system", "content": "A"},
            {"role": "user", "content": "B"},
        ]
        anchor_key = _json.dumps(ct_kwargs or {}, sort_keys=True)
        anchor_cache = getattr(raw_request.app.state, "_oasp_anchor_cache", None)
        if anchor_cache is None:
            anchor_cache = {}
            raw_request.app.state._oasp_anchor_cache = anchor_cache

        try:
            anc_base = anchor_cache.get(anchor_key)
            if anc_base is None:
                anc_req: dict[str, Any] = {
                    "messages": anchor_msgs,
                    "add_generation_prompt": False,
                }
                if ct_kwargs:
                    anc_req["chat_template_kwargs"] = ct_kwargs
                anc_base = await _resolve_token_ids(raw_request, anc_req)
                anchor_cache[anchor_key] = anc_base

            full_anc_req: dict[str, Any] = {
                "messages": anchor_msgs + list(suffix_messages),
                "add_generation_prompt": True,
            }
            if ct_kwargs:
                full_anc_req["chat_template_kwargs"] = ct_kwargs
            anc_full = await _resolve_token_ids(raw_request, full_anc_req)
        except Exception as exc:
            return JSONResponse(status_code=404, content={"ok": False, "code": "TOKENIZE_FALLBACK", "error": str(exc)})

        if len(anc_full) < len(anc_base) or anc_full[: len(anc_base)] != anc_base:
            return JSONResponse(status_code=404, content={"ok": False, "code": "TEMPLATE_NOT_PREFIX_INVARIANT"})

        delta_ids = anc_full[len(anc_base) :]
        delta_arr = _np.asarray(delta_ids, dtype=_np.int32)
        full_arr = _np.concatenate((base_arr, delta_arr))
        full_len = int(full_arr.shape[0])
        zc_prompt = _OaspZeroCopyPrompt(full_arr)

        from vllm.inputs.llm import TokensPrompt
        from vllm.sampling_params import SamplingParams

        sp = SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p)
        req_id = f"oasp-ctxgen-{prefix_ctx_id[:16]}-{uuid.uuid4().hex[:10]}"
        engine_client = raw_request.app.state.engine_client
        eff_salt = cache_salt or None

        # Wave-2 Zero-Copy Prehashed EngineCoreRequest fast path:
        # 1. `_OaspZeroCopyPrompt(full_arr)` skips 795K Python list alloc + array('i') unboxing (~30ms/req)
        # 2. Incremental `child_hashes` extends `parent_block_hashes` across ONLY the 0-2 delta blocks
        #    (~0.01ms/req), skipping 12,417x sha256 in EngineCore (~38.5ms/req)!
        prompt: Any = None
        if parent_block_hashes is not None and req_hasher is not None and eff_salt == cached_salt:
            try:
                from vllm.v1.engine import EngineCoreRequest

                ip = getattr(engine_client, "input_processor", None)
                if ip is not None:
                    gcfg = getattr(ip, "generation_config_fields", None)
                    if gcfg is not None:
                        sp.update_from_generation_config(
                            gcfg, getattr(getattr(ip, "model_config", None), "eos_token_id", None)
                        )
                    tok = getattr(ip, "tokenizer", None)
                    if tok is not None:
                        sp.update_from_tokenizer(tok)
                child_hashes = list(parent_block_hashes)
                delta_hashes = req_hasher(
                    _OaspPrehashProxy(zc_prompt, eff_salt, child_hashes)
                )
                if delta_hashes:
                    child_hashes.extend(delta_hashes)
                prompt = EngineCoreRequest(
                    request_id=req_id,
                    prompt_token_ids=zc_prompt,
                    prompt_embeds=None,
                    prompt_is_token_ids=None,
                    mm_features=None,
                    sampling_params=sp,
                    pooling_params=None,
                    arrival_time=time.time(),
                    lora_request=None,
                    cache_salt=eff_salt,
                    priority=vllm_prio,
                    data_parallel_rank=None,
                    trace_headers=None,
                    resumable=False,
                    session_id=prefix_ctx_id,
                    kv_hints=None,
                    block_hashes=child_hashes,
                )
            except Exception as _ece:
                logger.warning("EngineCoreRequest fast path fallback: %s", _ece)
                prompt = None

        if prompt is None:
            prompt_dict: dict[str, Any] = {"prompt_token_ids": full_arr.tolist()}
            if cache_salt:
                prompt_dict["cache_salt"] = cache_salt
            prompt = TokensPrompt(**prompt_dict)
        thinking_enabled = not (isinstance(ct_kwargs, dict) and ct_kwargs.get("thinking") is False)
        close_tag = "</think>"

        if stream_mode:
            async def _sse_stream():
                prev_len = 0
                in_think = thinking_enabled
                pending = ""
                first_chunk = True
                cached_toks = 0
                comp_toks = 0
                finish_reason = "stop"
                try:
                    async for out in engine_client.generate(
                        prompt=prompt,
                        sampling_params=sp,
                        request_id=req_id,
                        priority=vllm_prio,
                    ):
                        if getattr(out, "num_cached_tokens", None) is not None:
                            cached_toks = int(out.num_cached_tokens)
                        if not out.outputs:
                            continue
                        comp = out.outputs[0]
                        full_text = comp.text or ""
                        comp_toks = len(comp.token_ids) if comp.token_ids is not None else comp_toks
                        if comp.finish_reason:
                            finish_reason = str(comp.finish_reason)
                        new_piece = full_text[prev_len:]
                        prev_len = len(full_text)
                        if new_piece:
                            pending += new_piece
                            if first_chunk and in_think and pending.startswith("<think>"):
                                pending = pending[len("<think>") :]
                            first_chunk = False
                            if in_think:
                                idx = pending.find(close_tag)
                                if idx >= 0:
                                    r_part = pending[:idx]
                                    c_part = pending[idx + len(close_tag) :]
                                    in_think = False
                                    pending = ""
                                    delta_obj: dict[str, Any] = {}
                                    if r_part:
                                        delta_obj["reasoning"] = r_part
                                    if c_part:
                                        delta_obj["content"] = c_part
                                    if delta_obj:
                                        yield f"data: {_json.dumps({'choices': [{'index': 0, 'delta': delta_obj}]}, ensure_ascii=False)}\n\n"
                                elif len(pending) > len(close_tag):
                                    safe_n = len(pending) - (len(close_tag) - 1)
                                    r_emit = pending[:safe_n]
                                    pending = pending[safe_n:]
                                    yield f"data: {_json.dumps({'choices': [{'index': 0, 'delta': {'reasoning': r_emit}}]}, ensure_ascii=False)}\n\n"
                            else:
                                c_emit = pending
                                pending = ""
                                if c_emit:
                                    yield f"data: {_json.dumps({'choices': [{'index': 0, 'delta': {'content': c_emit}}]}, ensure_ascii=False)}\n\n"
                        if out.finished:
                            if pending:
                                key = "reasoning" if in_think else "content"
                                yield f"data: {_json.dumps({'choices': [{'index': 0, 'delta': {key: pending}}]}, ensure_ascii=False)}\n\n"
                                pending = ""
                            final_ev = {
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                "usage": {
                                    "prompt_tokens": full_len,
                                    "completion_tokens": comp_toks,
                                    "total_tokens": full_len + comp_toks,
                                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                                },
                            }
                            yield f"data: {_json.dumps(final_ev, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                except Exception as exc:
                    err_detail = f"{type(exc).__name__}: {exc}"
                    if exc.__cause__ is not None:
                        err_detail += f" (cause={type(exc.__cause__).__name__}: {exc.__cause__})"
                    yield f"data: {_json.dumps({'error': err_detail})}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_stream(), media_type="text/event-stream")

        # Non-streaming path
        full_text = ""
        cached_toks = 0
        comp_toks = 0
        finish_reason = "stop"
        async for out in engine_client.generate(
            prompt=prompt,
            sampling_params=sp,
            request_id=req_id,
            priority=vllm_prio,
        ):
            if getattr(out, "num_cached_tokens", None) is not None:
                cached_toks = int(out.num_cached_tokens)
            if out.outputs:
                comp = out.outputs[0]
                full_text = comp.text or ""
                comp_toks = len(comp.token_ids) if comp.token_ids is not None else comp_toks
                if comp.finish_reason:
                    finish_reason = str(comp.finish_reason)
        reasoning_str = ""
        content_str = full_text
        if thinking_enabled:
            if full_text.startswith("<think>"):
                full_text = full_text[len("<think>") :]
            idx = full_text.find(close_tag)
            if idx >= 0:
                reasoning_str = full_text[:idx]
                content_str = full_text[idx + len(close_tag) :].lstrip("\n")
            else:
                reasoning_str = full_text
                content_str = ""
        msg_obj: dict[str, Any] = {"role": "assistant", "content": content_str}
        if reasoning_str:
            msg_obj["reasoning"] = reasoning_str
        return JSONResponse(
            content={
                "id": req_id,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": full_len,
                    "completion_tokens": comp_toks,
                    "total_tokens": full_len + comp_toks,
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
            }
        )

    return router


def attach_oasp_kv_router(app: Any, *, force: bool = False) -> bool:
    """Attach `/internal/kv/*` and `/internal/oasp/*` routers iff `VLLM_OASP_NATIVE_KV=1`."""
    if not force and not is_oasp_native_kv_enabled():
        return False
    if getattr(app.state, "_oasp_native_kv_attached", False):
        return True
    _install_zero_copy_prompt_hook()
    app.include_router(build_oasp_kv_router())
    app.state._oasp_native_kv_attached = True
    logger.info(
        "Mounted OASP native KV & scheduler endpoints: "
        "/internal/kv/{warm,pin,unpin,hint,pin_stats,pin_groups}, "
        "/internal/oasp/{reprioritize,pause,resume,engine_state}"
    )
    return True


def install_engine_core_methods(engine_core_cls: type | None = None) -> bool:
    """Runtime hook alternative to unified diff: attach all OASP methods onto `EngineCore`."""
    if not is_oasp_native_kv_enabled():
        return False
    if engine_core_cls is None:
        from vllm.v1.engine.core import EngineCore

        engine_core_cls = EngineCore
    if getattr(engine_core_cls, "_oasp_native_kv_patched", False):
        return True

    engine_core_cls.oasp_pin_kv = engine_core_oasp_pin_kv  # type: ignore[attr-defined]
    engine_core_cls.oasp_unpin_kv = engine_core_oasp_unpin_kv  # type: ignore[attr-defined]
    engine_core_cls.oasp_hint_kv = engine_core_oasp_hint_kv  # type: ignore[attr-defined]
    engine_core_cls.oasp_pin_stats = engine_core_oasp_pin_stats  # type: ignore[attr-defined]
    engine_core_cls.oasp_get_pin_groups = engine_core_oasp_get_pin_groups  # type: ignore[attr-defined]
    engine_core_cls.oasp_reprioritize = engine_core_oasp_reprioritize  # type: ignore[attr-defined]
    engine_core_cls.oasp_pause = engine_core_oasp_pause  # type: ignore[attr-defined]
    engine_core_cls.oasp_resume = engine_core_oasp_resume  # type: ignore[attr-defined]
    engine_core_cls.oasp_engine_state = engine_core_oasp_engine_state  # type: ignore[attr-defined]

    orig_step = engine_core_cls.step

    def _wrapped_step(self: Any, *args: Any, **kwargs: Any):
        engine_core_step_reap_hook(self)
        return orig_step(self, *args, **kwargs)

    engine_core_cls.step = _wrapped_step  # type: ignore[method-assign]
    engine_core_cls._oasp_native_kv_patched = True  # type: ignore[attr-defined]
    return True
