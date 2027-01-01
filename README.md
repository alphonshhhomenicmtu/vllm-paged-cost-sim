---
license: apache-2.0
language:
  - en
  - zh
tags:
  - aiht2027
  - modelscope
  - vllm
  - paged-attention
  - disaggregated-serving
  - llm-serving
  - cost-optimization
  - simulation
frameworks:
  - Python
---

[![Open in ModelScope](https://img.shields.io/badge/Open_in-ModelScope-624AFF)](https://modelscope.cn/models/JoeyLee2026/vllm-paged-cost-sim)
[![GitHub Repository](https://img.shields.io/badge/GitHub-vllm--paged--cost--sim-181717?logo=github)](https://github.com/alphonshhhomenicmtu/vllm-paged-cost-sim)
[![CI](https://github.com/alphonshhhomenicmtu/vllm-paged-cost-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/alphonshhhomenicmtu/vllm-paged-cost-sim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

> **Dual Open-Source Mirror (AIHT2027 Track 3.5)**:
> - GitHub: `https://github.com/alphonshhhomenicmtu/vllm-paged-cost-sim`
> - ModelScope: `https://modelscope.cn/models/JoeyLee2026/vllm-paged-cost-sim`
> - Contest Portal: `https://modelscope.cn/active/AIHT2027`

# vLLM PagedAttention Simulator, Multi-Model Profiles & Disaggregated PD Optimizer (AIHT2027 Track 3.5)

Deterministic discrete-event vLLM simulator, 2-phase homotopy roofline calibrator, multi-model calibrated hardware profiles (`Qwen3-8B`, `Qwen3-32B`, `Llama-3.1-70B`), Disaggregated Prefill/Decode (PD) scheduling mode, and multi-SKU GPU `$/1M-token` Pareto optimizer for **ModelScope MS-455 AIHT2027 Track 3.5** (*High-Fidelity vLLM Simulator & Serving Cost Optimizer*). Pure Python + NumPy with zero external solver dependencies.

![vLLM Simulator Benchmark Summary](assets/benchmark.svg)

## Architecture

- **Exact PagedAttention KV Block Table (`src/vllm_paged_simulator.py`)**:
  - Logical-to-physical `block_size=16` mapping, copy-on-write (CoW) reference counting, and Automatic Prefix Caching (APC) LRU eviction.
  - Strict zero-leakage block conservation (`free + apc_evictable + active == total_blocks`) verified across normal completions, tight-HBM preemptions, and both Prefill and Decode pools in Disaggregated PD mode.
- **Multi-Model Calibrated Hardware Profiles (`MODEL_ARCHS`, `MODEL_CALIBRATED_ROOFLINE_PROFILES`)**:
  - Exact FP16 weight, GQA KV-byte, and dense + FlashAttention FLOP models across `Llama-3.1-8B-FP16`, **`Qwen3-8B`** (36L, 15.26 GB, 144 KiB/tok KV), `Qwen2.5-14B-FP16`, `Qwen2.5-32B-FP16`, **`Qwen3-32B`** (64L, 61.09 GB, 256 KiB/tok KV), and **`Llama-3.1-70B`** (80L, 131.50 GB, 320 KiB/tok KV) on `L40S-48G`, `A100-80G`, `H100-80G`, and `RTX-PRO-6000-Blackwell-96G`.
- **Disaggregated Prefill / Decode (PD) Simulator (`VllmDisaggregatedPDSimulator`, `compare_colocated_vs_disaggregated_pd`)**:
  - Separates pure-prefill APC-enabled replicas (`P`) from pure-decode interference-free replicas (`D`) linked by a serialized RDMA/NVLink KV-transfer fabric (`kv_link_gbps`, default `400 Gbps`), enforcing `0` KV block leaks on both pools and bit-exact SHA-256 replay.
  - Integrated directly into the `--trace` CLI via `--pd-compare --pd-split P:D --kv-link-gbps <gbps>` for iso-GPU comparison against colocated **Chunked Prefill FCFS** (`colocated_tp*_fcfs_chunked`) and `cost_sla_adaptive`.
- **2-Phase Homotopy Roofline Calibrator (`calibrate_roofline_params`)**:
  - Phase A navigates a smooth decode-TPOT + throughput surrogate (`0.65*TPOT + 0.25*TPS + 0.10*TTFT`) via Latin-grid screening, coordinate search, and 2-stage Nelder-Mead; Phase B polishes directly on exact 3-metric MAPE.
- **External Trace Loader & CLI (`src/trace_loader.py`, `src/vllm_sim_cli.py`)**:
  - Ingests external `.jsonl` / `.csv` serving traces (`--trace <path.jsonl|csv>`) with timestamp rebasing, BurstGPT/OpenAI/vLLM column normalization, strict telemetry isolation outside scheduling policies, `--calibrate` roofline fitting (`<= 2%` MAPE on bundled synthetic external-schema trace `bursty_agent_trace.jsonl` for both `Llama-3.1-8B-FP16` and `Qwen3-8B`), and `--pd-compare`.
- **Multi-SKU GPU Cost Pareto Optimizer (`src/serving_cost_pareto.py`)**:
  - Sweeps 451 `(GPU SKU, TP, policy, max_num_batched_tokens, max_num_seqs, APC)` configurations under strict `P95 TTFT <= 250 ms`, `P95 TPOT <= 35 ms`, and `0` block leaks.

## Verified Benchmark Results (`benchmarks/vllm_sim_benchmark_results.json`)

- **Held-Out & External-Schema Synthetic Trace Roofline Calibration**:
  - Held-Out Unseen SKU (`RTX-PRO-6000-Blackwell-96G`, TP=2, unseen seeds): **`0.639%` Train MAPE**, **`1.108%` Held-Out Validation MAPE** (`TPOT = 0.454%`, `Throughput = 0.149%`, `TTFT = 2.721%`).
  - Bundled Synthetic External-Schema JSONL Trace (`benchmarks/fixtures/bursty_agent_trace.jsonl`, `80` reqs, `0` leaks): **`1.59%` MAPE** (`Llama-3.1-8B-FP16`, `TTFT=1.27%`, `TPOT=0.44%`, `TPS=3.06%`) and **`1.50%` MAPE** (`Qwen3-8B`, `TTFT=2.44%`, `TPOT=0.09%`, `TPS=1.97%`).
- **Multi-Model Iso-GPU Colocated (Chunked Prefill ON) vs Disaggregated PD (`long_context_rag_burst`, `220` reqs, `400 Gbps` KV link, `0` leaks)**:
  - Colocated FCFS baseline **enables Chunked Prefill (`colocated_tp*_fcfs_chunked`)**. Note that `Llama-3.1-70B` runs on **`8x H100-80G`** (`TP=8` colocated / `TP=4` per PD replica), whereas `Qwen3-32B` runs on **`4x A100-80G`** (`TP=4` colocated / `TP=2` per PD replica), which accounts for `Llama-3.1-70B`'s lower absolute latency.

| Model (Weights) | GPU SKU & Topology (Total GPUs) | Colocated `fcfs_chunked` `P95 TPOT / TTFT` | Colocated `cost_sla_adaptive` `P95 TPOT / TTFT` | Disaggregated PD `P95 TPOT / TTFT` | PD `KV-Xfer` (Mean) | PD `TPOT` / `TTFT` vs `fcfs_chunked` |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3-8B`** (`15.26 GB`) | `A100-80G` · `TP=2` coloc / `1P1D (TP=1)` (`2` GPUs) | `39.21 ms / 359.48 ms` | `11.44 ms / 94.89 ms` | **`13.80 ms`** `/ 366.13 ms` | `4.35 ms` | **`-64.8%`** / `+1.8%` |
| **`Qwen3-32B`** (`61.09 GB`) | `A100-80G` · `TP=4` coloc / `1P1D (TP=2)` (`4` GPUs) | `83.94 ms / 4231.36 ms` | `32.94 ms / 267.11 ms` | **`26.02 ms`** `/ 2421.51 ms` | `17.94 ms` | **`-69.0%`** / `-42.8%` |
| **`Llama-3.1-70B`** (`131.50 GB`) | **`H100-80G`** · `TP=8` coloc / `1P1D (TP=4)` (`8` GPUs) | `19.53 ms / 156.57 ms` | `10.93 ms / 70.05 ms` | **`15.78 ms`** `/ 171.32 ms` | `6.86 ms` | **`-19.2%`** / `+9.4%` |

- **3-Regime x 4-Policy Agentic Ablation (`A100-80G TP=1`, 500 reqs/regime, `0` leaks)**:
  - `cost_sla_adaptive` is the only policy meeting both `P95 TTFT <= 250 ms` and `P95 TPOT <= 35 ms` across **`3/3` regimes** (`95.2%` / `95.8%` / `100.0%` SLA; **`cost_sla_adaptive P95 TTFT = 241.2 / 233.5 / 80.5 ms`**; `P95 TPOT = 23.6 / 26.4 / 19.1 ms`).
- **Multi-SKU Pareto Frontier (`451` configs)**: **`-47.8%` `$/1M-token` savings** (`$0.0167/1M` on `RTX-PRO-6000-Blackwell-96G TP=1` vs `$0.0320/1M` naive `H100-80G`), **`+931.9%` Goodput at cheapest SLA** (`24.82` vs `2.41 req/s`, `RTX-PRO-6000-Blackwell-96G TP=1 apc_prefix_aware`), and **`+1020.0%` Goodput at peak-goodput SLA Pareto point** (`26.94` vs `2.41 req/s`, `H100-80G TP=4 fcfs_chunked_prefill`, `$0.1114/1M`).
- **5,000-Request Scale & Determinism**: **`5,000 / 5,000` completed**, **`0` block leaks**, **`SHA-256 Match = True`** (`d7a0f2d9af9a5ce4...`), `99.98%` SLA, `$0.0148/1M`.
- *Scope Note*: Bundled fixtures (`bursty_agent_trace.jsonl`, `skewed_rag_trace.csv`) are synthetic external-schema serving traces (not live production GPU telemetry); the `--trace` loader is ready for live vLLM server logs without code changes.

## Quickstart & Reproducible Verification

```bash
bash verify_all.sh
```

Or run components individually:

```bash
python3 -m pytest -v
python3 benchmarks/run_vllm_sim_benchmark.py
python3 -m src.vllm_sim_cli --trace benchmarks/fixtures/bursty_agent_trace.jsonl --model Qwen3-8B --policy all --calibrate --pd-compare
python3 -m src.vllm_sim_cli --trace benchmarks/fixtures/skewed_rag_trace.csv --gpu A100-80G --model Qwen3-8B --policy cost_sla_adaptive --pd-compare
```

## License

Code is licensed under `Apache-2.0` (see `LICENSE`). Documentation is provided under `CC-BY-4.0`.
