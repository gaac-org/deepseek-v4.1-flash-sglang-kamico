# DeepSeek-V4.1-Flash · 8× RTX PRO 6000 (SM120) SGLang Production Config (Kamico)

**Author:** Kamico  
**Target Model:** `DeepSeek-V4.1-Flash-1214` (100% lossless native MXFP4/FP8 precision, zero quantization)  
**Target Hardware:** Single-node 8× NVIDIA RTX PRO 6000 Blackwell Max-Q (SM120, 96 GB GDDR7 × 8 = 768 GB, dual-socket PCIe Gen5, no NVLink)  
**Design Principle:** Zero engine source code modifications — clean, reproducible, single-file `start.sh` production deployment (`SGLang DP8+EP8` + ZMQ KV-Events `sgl-router`).

---

## Key Verified Results

| Workload (8× RTX PRO 6000, Lossless Native) | TP8 Baseline | 2×(TP4+EP4) | **DP8+EP8 (Kamico) (`start.sh`)** | Gain vs TP8 |
| :--- | :---: | :---: | :---: | :---: |
| **Cold 1K→1K Peak (`C=512`)** | — (queue limited) | 310.1 *(KV collapse)* | **6,038.6 tok/s** (`15.8 tok/s/u`) | **2.21×** vs TP8 peak |
| **Cold 1K→1K Interactive (`C=64`)** | 2,367.7 tok/s (2.89s) | 3,154.6 tok/s (1.69s) | **3,009.0 tok/s** (`62.8 tok/s/u`, `2.57s`) | **+27%** |
| **32K Long-Context TTFT** | 6.61 s | — | **2.15 s** | **3.07× faster** |
| **18K Multi-Turn Cached (`C=256`, ~88.9% hit)** | — | — | **4,278.6 tok/s** (`33.4 tok/s/u`) | — |
| **18K Multi-Turn Interactive (`C=64–128`)** | — | — | **2,540.8 – 3,450.9 tok/s** (`56.3–72.1 tok/s/u`) | SLA `≥50 tok/s/u` |

![Topology Throughput & SLA Pareto](charts/fig1_topology_throughput.png)

![Cached Prefix Reuse & Negative Ablation](charts/fig2_cached_and_ablation.png)

---

## Core Architecture Highlights

1. **DP8 + EP8 Parallelism (`--tp 8 --attn-dp-size 8 --ep-size 8`)**: Eliminates cross-NUMA PCIe AllReduce during Attention and expands effective MLA KV cache capacity **8×** over TP8 while keeping MoE routed experts sharded 1/8 per GPU.
2. **CPU Single-Copy Engram (`placement: cpu, replication: none`) + `--disable-multimodal` + FP4 Indexer + Bounded SWA Replay**: Preserves maximum GDDR7 VRAM for weights and 262K KV cache without cross-process RAM duplication.
3. **SM120 Backend & Speculative Decoding**: `--fp8-gemm-backend flashinfer_cutlass`, lossless native `--speculative-algorithm DSPARK --speculative-dspark-block-size 5` (~3.4–3.5 avg accepted tokens/step), focused Decode CUDA Graph set (`1..64`) with Prefill CG disabled for fast cold start.
4. **Decoupled Prefix-Aware Router (`sgl-router`)**: ZMQ KV-Events (`tcp://*:5557`) + `--policy cache_aware --dp-aware --dp-rank-policy least_tokens` for multi-turn agentic prefix stickiness (~88.9% cache hit rate).

---

## Quick Start

```bash
export MODELS_DIR=/models
export SERVE_PORT=8000
./start.sh
```

Full technical writeup (architecture tradeoffs, negative ablations such as premature L3 NVMe offload, and SLA operating points):  
📄 [`docs/DeepSeek_V4.1_Flash_SM120_SGLang优化思路_Kamico.pdf`](docs/DeepSeek_V4.1_Flash_SM120_SGLang优化思路_Kamico.pdf)

---

## OASP (`oasp/1.0-draft`) Stateful Swarm Gateway & Native KV Control Plane

For ultra-long-context multi-agent **Swarm** workloads (`64–256` parallel forked subagents sharing `700K–800K` parent context over low-bandwidth WAN links), see the modular OASP protocol, gateway, WAN compression, and prefix-sticky router suite under [`oasp/`](oasp/README.md):

- **Stateful `ctx.fork_batch` + 64 KiB Zstd Dictionary Delta**: Reduces `128`-way × `795K` 3-turn wire traffic from `1.15 GB` to `4.0 KB` (`576×` real wall-clock speedup at `0.5 Mbps / 300 ms`, `2,142×` at `128 kbps / 400 ms`, `100%` needle recall).
- **Engine-Native KV Control Plane**: Direct `BlockPool` refcount hard-pin (`/internal/kv/pin`), L1.5 retention leases, and native priority queue preemption (`0` dummy `soft_keepalive` requests).
- **Swarm Prefix-Sticky Router Patch**: Prevents forked children from scattering across warm KV islands under burst load.
- **Full Milestone 1 Conformance & Offline Test Suite**: `10/10` normative + `8/8` extended conformance tests passing out of the box.
