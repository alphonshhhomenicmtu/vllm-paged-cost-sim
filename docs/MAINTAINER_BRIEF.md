# Track 3.5 (`vllm-sim` v0.2.1) — Maintainer Brief & Dual-OS Launch Card

- **Target Maintainer**: Jiangyun Zhu (`vLLM` Core Maintainer)
- **Upstream Alignment**: `vllm-project/vllm` (offline PagedAttention block-table simulator, APC prefix-cache modeling, disaggregated PD sizing, and serving cost Pareto optimization)
- **Suggested Dual-OS Repo Slug**: `vllm-paged-cost-sim`
- **License**: `Apache-2.0` (verbatim `11,357 B` `LICENSE`)
- **Certified Release Artifact**: `domestic/modelscope-aiht2027-vllm-sim/dist/aiht2027-track35-vllm-sim-v0.2.0.tar.gz` (`61,865 B`, `22` members, SHA-256 `dff91cacbe0b7e08014269d63cda3d8c99269b6afcead65f88970a2baf14adf4`)

---

## 1. ModelScope Repo Card YAML Frontmatter (Copy-Paste to ModelScope `README.md`)

```yaml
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
```

## 2. Reciprocal GitHub <-> ModelScope Cross-Link Block

```markdown
[![Open in ModelScope](https://img.shields.io/badge/Open_in-ModelScope-624AFF)](https://modelscope.cn/models/JoeyLee2026/vllm-paged-cost-sim)
[![GitHub Repository](https://img.shields.io/badge/GitHub-vllm--paged--cost--sim-181717?logo=github)](https://github.com/alphonshhhomenicmtu/vllm-paged-cost-sim)
[![CI](https://github.com/alphonshhhomenicmtu/vllm-paged-cost-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/alphonshhhomenicmtu/vllm-paged-cost-sim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

> **Dual Open-Source Mirror (AIHT2027 Track 3.5)**:
> - GitHub: `https://github.com/alphonshhhomenicmtu/vllm-paged-cost-sim`
> - ModelScope: `https://modelscope.cn/models/JoeyLee2026/vllm-paged-cost-sim`
> - Contest Portal: `https://modelscope.cn/active/AIHT2027`
```

---

## 3. Maintainer Pitch & Verified Technical Summary (EN)

`vllm-sim` is a deterministic, pure Python + NumPy offline vLLM PagedAttention simulator with exact CoW/APC block-table accounting, external `--trace` JSONL/CSV ingestion, 2-phase homotopy roofline calibration (`<= 2%` MAPE), iso-GPU Colocated (Chunked Prefill ON: `colocated_tp*_fcfs_chunked`) vs Disaggregated Prefill-Decode (`--pd-compare`) simulation, and 451-config multi-SKU cost Pareto optimization.

- **Multi-Model Iso-GPU Colocated (Chunked Prefill ON) vs Disaggregated PD (`--pd-compare`, `1P1D`, `400 Gbps` KV link, `0` leaks)**:

| Model | GPU SKU / TP / Total GPUs | Colocated `fcfs_chunked` (`P95 TPOT / TTFT`) | Disaggregated PD (`P95 TPOT / TTFT`) | PD `KV-Xfer` | PD `TPOT` / `TTFT` Delta |
|---|---|---:|---:|---:|---:|
| **`Qwen3-8B`** | `A100-80G` · `TP=2` coloc / `1P1D (TP=1)` (`2` GPUs) | `39.21 ms / 359.48 ms` | **`13.80 ms`** `/ 366.13 ms` | `4.35 ms` | **`-64.8%`** / `+1.8%` |
| **`Qwen3-32B`** | `A100-80G` · `TP=4` coloc / `1P1D (TP=2)` (`4` GPUs) | `83.94 ms / 4231.36 ms` | **`26.02 ms`** `/ 2421.51 ms` | `17.94 ms` | **`-69.0%`** / `-42.8%` |
| **`Llama-3.1-70B`** | **`H100-80G`** · `TP=8` coloc / `1P1D (TP=4)` (`8` GPUs) | `19.53 ms / 156.57 ms` | **`15.78 ms`** `/ 171.32 ms` | `6.86 ms` | **`-19.2%`** / `+9.4%` |

  *(Colocated `cost_sla_adaptive` P95 TPOT / TTFT: `Qwen3-8B` `11.44 / 94.89 ms`, `Qwen3-32B` `32.94 / 267.11 ms`, `Llama-3.1-70B` `10.93 / 70.05 ms`. `Llama-3.1-70B` runs on `8x H100-80G` vs `4x A100-80G` for `Qwen3-32B`.)*
- **Synthetic External-Schema Trace Calibration & 3-Regime A100 SLA**:
  - On bundled synthetic external-schema trace `benchmarks/fixtures/bursty_agent_trace.jsonl`, 2-phase homotopy calibration cuts MAPE from `32.95% -> 1.50%` (`Qwen3-8B`) and `33.16% -> 1.59%` (`Llama-3.1-8B-FP16`); held-out unseen SKU MAPE **`1.108%`**.
  - Meets **`3/3` A100 SLA regimes** (**`cost_sla_adaptive P95 TTFT = 241.2 / 233.5 / 80.5 ms`**, `P95 TPOT = 23.6 / 26.4 / 19.1 ms` vs `1/3` baseline) and reduces serving cost by **`-47.8%`** (`$0.0167 / 1M` tokens) across 451 Pareto configurations.
- **Scale & Zero-Leak Determinism**: 5,000-request stress replay finishes with **`0` KV block leaks** on both Prefill and Decode tables and bit-exact replay SHA-256 (`d7a0f2d9...`); **`23/23` pytest PASS** on both macOS ARM64 & Linux ARM64 Docker.

---

## 4. 开源维护者评审要点与验证摘要（中文）

`vllm-sim` 是面向 vLLM 推理经济学与容灾规划的纯 Python + NumPy 确定性离线仿真器，完整建模 PagedAttention `block_size=16` CoW/APC 块表、外部 `--trace` 校准、同 GPU 混布（已启用 **Chunked Prefill**: `colocated_tp*_fcfs_chunked`）vs PD 分离（`--pd-compare`）及多卡成本 Pareto 优化：

- **多模型同卡混布（含 Chunked Prefill）vs PD 分离（`1P1D`, `400 Gbps` KV 互联，双池 `0` 块泄露）**：
  - `Qwen3-8B`（`2x A100-80G`）：`P95 TPOT` `39.21 -> 13.80 ms`（**`-64.8%`**），`P95 TTFT` `359.48 -> 366.13 ms`（`+1.8%`），KV 传输 `4.35 ms`。
  - `Qwen3-32B`（`4x A100-80G`）：`P95 TPOT` `83.94 -> 26.02 ms`（**`-69.0%`**），`P95 TTFT` `4231.36 -> 2421.51 ms`（`-42.8%`），KV 传输 `17.94 ms`。
  - `Llama-3.1-70B`（**`8x H100-80G`**）：`P95 TPOT` `19.53 -> 15.78 ms`（**`-19.2%`**），`P95 TTFT` `156.57 -> 171.32 ms`（`+9.4%`），KV 传输 `6.86 ms`。
- **外部格式合成 Trace 标定与成本 Pareto**：在内置外部格式合成 Trace（`bursty_agent_trace.jsonl`）上，`Qwen3-8B` / `Llama-8B` 误差由 `32.95% / 33.16%` 降至 **`1.50% / 1.59%` MAPE**（未见 SKU `1.108%`）；满足 **`3/3` A100 SLA**（`cost_sla_adaptive P95 TTFT = 241.2 / 233.5 / 80.5 ms`），451 组多卡扫参降本 **`-47.8%`**（`$0.0167/1M tokens`）。
- **大规模零泄露确定性**：5,000 请求压测 `0` 块泄露、SHA-256 逐位可复现（`d7a0f2d9...`）；双平台 **`23/23` pytest** 全绿。

---

## 5. Upstream Integration Roadmap & Honest Scope Caveats

- **Upstream Seams**: CLI `--trace <path.jsonl|csv> --calibrate --pd-compare` ready to ingest live vLLM benchmark logs directly for offline capacity & PD-ratio planning without occupying GPU clusters.
- **Honest Caveats**: Calibrated and verified on bundled **synthetic external-schema** JSONL/CSV trace fixtures (`bursty_agent_trace.jsonl`, `skewed_rag_trace.csv`, not live GPU telemetry); ready for live vLLM server trace calibration upon kickoff trace release.

## 6. One-Command Reproducibility

```bash
tar -xzf aiht2027-track35-vllm-sim-v0.2.0.tar.gz && cd aiht2027-track35-vllm-sim-v0.2.0
bash verify_all.sh
```
