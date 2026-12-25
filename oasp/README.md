# OASP (`oasp/1.0-draft`) Stateful Swarm Gateway & Native KV Control Plane

Production implementation of the **Open Agentic Session Protocol (`oasp/1.0-draft`)** stateful gateway, engine-native KV hard-pin / L1.5 retention / priority control plane, low-bandwidth WAN Zstd dictionary compression study, and Swarm prefix-sticky router patch.

---

## What Is an Agentic "Swarm" & Why Stateless HTTP Breaks Down?

In modern multi-agent workflows (deep research, repository-wide code audit, financial document cross-checking), a parent agent builds a large shared working context (e.g., **700K–800K tokens** of codebases or filings) and then **forks** `N = 64–256` parallel child subagents (**a Swarm**) that each append a tiny task-specific delta (~64–256 tokens) on top of that identical parent context.

Under traditional stateless OpenAI HTTP, three compounding bottlenecks appear simultaneously:

1. **Weak-WAN Upload Wall**: Every forked subagent re-uploads the full `700K` (~`2.8 MB`) prompt JSON over the wire. For `128` subagents × `3` turns, raw HTTP pushes **`~1.15 GB`** across the link — taking hours over `128 kbps – 1 Mbps` WAN links.
2. **Prefix-Split & Eviction Wall**: Naive round-robin routers scatter forked children across separate replicas, causing duplicate cold prefills and KV cache thrashing/eviction under concurrent background load.
3. **Proxy-Only Emulation Limit**: Stateless proxy wrappers emulate `ctx.pin` using periodic dummy keepalive requests (`soft_keepalive`), wasting GPU cycles without actual KV block reference protection or priority preemption.

---

## Architecture Overview (4 Clean Layers)

```text
  Agent / Subagent Swarm Clients (128–256 parallel forks)
        │  OASP 1.0-draft (UDS / WebSocket / HTTP + Zstd Dict Delta)
        ▼
  oasp/stage0_oasp_wan/oasp_swarm_gateway.py
   • Full 19+1 OASP RPCs (ctx.create/fork/fork_batch/pin/unpin/hint/inspect/drop,
     task.submit/submit_batch/pause/resume/cancel, group.create/seal/status/cancel)
   • Zstd trained 64 KiB dictionary (oasp_agent_v1.zdict) delta framing
   • True streaming SSE TTFT measurement + /v1/responses (§12.1) compatibility
        │
        ├──▶ oasp/router/patch_dshub_swarm_prefix_router.diff
        │     Cost-aware spillover guard + deep radix prefix stickiness
        │     (pins all 128/128 forked children to the same warm KV island)
        │
        └──▶ oasp/stage0_oasp_wan/vllm_oasp_native_kv.py (+ patch_vllm_oasp_native_kv.diff)
              Engine-native FastAPI routes on upstream vLLM 0.36:
               • /internal/kv/{pin,unpin,warm,pin_stats} -> direct BlockPool ref_cnt protection (0 soft_keepalive)
               • /internal/kv/hint -> KvHintsEnvelope & L1.5 DDR5 RetentionLeases
               • /internal/task/{reprioritize,pause,resume,engine_state} -> native PriorityRequestQueue
```

---

## Verified Empirical Highlights (8× RTX PRO 6000, 128/256-Way 700K–800K Swarm)

| Regime (128-Way × ~795K Context, 3 Turns, 100% Needle Recall) | Real-Silicon Speedup vs Raw Stateless HTTP | Key Mechanism |
| :--- | :---: | :--- |
| **Extreme Weak WAN (`128 kbps / 400 ms RTT`)** | **`2,142×`** (`73,090 s` → `34.1 s`; wire TX `1.15 GB` → `4.0 KB`) | Stateful `ctx.fork_batch` Delta + 64 KiB Zstd Dict |
| **Weak WAN (`0.25 Mbps / 300 ms RTT`)** | **`1,118×`** | Stateful Delta + Zstd + Native CoW Pin |
| **Low-BW WAN (`0.5 Mbps / 300 ms RTT`)** | **`576×`** | Stateful Delta + Zstd + Native CoW Pin |
| **Cross-Region WAN (`1.0 Mbps / 300 ms RTT`)** | **`306×`** | Stateful Delta + Zstd + Native CoW Pin |
| **Control-Plane Proofs** | UDS **`43.8 µs`** · `ctx.pin` **`100%` churn immunity** · Priority **`4.1×`** latency isolation | Engine-native `BlockPool` refcount + `PriorityRequestQueue` |

---

## Directory Layout & Quick Verification

| Path | Description |
| :--- | :--- |
| [`spec/`](spec/) | Official `oasp-1.0-draft.md` specification, JSON Schema, and Milestone 1 conformance vectors (`conformance-phase1.json`). |
| [`stage0_oasp_wan/`](stage0_oasp_wan/) | Full `oasp_swarm_gateway.py`, engine-native KV hard-pin / L1.5 / priority control plane (`vllm_oasp_native_kv.py` + `.diff`), `tc netem` WAN shaper (`wan_shaper.py`, `setup_netem_wan.sh`), 128-way Swarm WAN benchmark (`bench_oasp_swarm_wan.py`), Milestone 1 conformance runner (`run_oasp_conformance_phase1.py`, 10/10 + 8/8 PASS), and offline suite (`test_stage0_offline.py`). |
| [`wan_compression_study/`](wan_compression_study/) | Empirical low-bandwidth compression study (`study_wan_compression.py`), zero-leakage `64 KiB` trained dictionary (`oasp_agent_v1.zdict`), and measured results JSON. |
| [`router/`](router/) | Swarm prefix-sticky router patch (`patch_dshub_swarm_prefix_router.diff`) preventing forked child scattering across islands. |

### Run Offline Conformance & Compression Verification (0-GPU)

```bash
# 1) Run OASP 1.0-draft Milestone 1 conformance checks (offline mock upstream)
python3 oasp/stage0_oasp_wan/run_oasp_conformance_phase1.py

# 2) Run Stage 0 offline gateway + WAN shaper unit tests
python3 oasp/stage0_oasp_wan/test_stage0_offline.py --ssh ""

# 3) Reproduce empirical WAN compression ratios (Raw vs Gzip vs Zstd-Dict vs OASP Delta)
python3 oasp/wan_compression_study/study_wan_compression.py
```
