# ModelScope MS-455 AIHT2027 Track 3.5 Specification

## 1. Competition Overview (ModelScope Race #455: AIHT2027)

- **Official Competition**: ModelScope AI Open Competition 2027 (`Race Id = 455`, `https://modelscope.cn/active/AIHT2027`)
- **Track**: **Track 3.5 - High-Fidelity vLLM Simulator & Serving Cost Optimizer** (Direction 3: Inference Economics)
- **Track Mentor**: Jiangyun Zhu (vLLM Core Maintainer)
- **Eligibility & Team Size**: 1 to 3 members (`MemberLimit: 3`, solo participation explicitly allowed); open-source domestic China RMB eligible with 0% overseas KYC barrier.
- **Scale & Prize Pool**: 25 active tracks (24-25 early registrants across the entire competition as of 2026-12-13); domestic RMB cash awards (Best Team per track + Grand Finale) plus compute/token grants and RMB 50,000 Token Grant competition pool.
- **Schedule (UTC+8)**:
  - Rolling registration & screening: `2026-12-11` to `2027-01-10 18:00 CST`
  - Delivery & dual open-source hosting (GitHub + ModelScope, `Apache-2.0` code / `CC BY 4.0` docs): early March 2027
  - Stage 1 Track Judging & Stage 2 Grand Finale: mid to late March 2027

## 2. Track 3.5 Technical Rubric & Engineering Targets

Track 3.5 evaluates offline, deterministic, high-fidelity vLLM inference simulation and serving economics optimization on realistic Agentic LLM workloads:

1. **Exact PagedAttention KV Block-Table & Prefix Caching Fidelity**:
   - Logical-to-physical block mapping (`block_size = 16` tokens) with copy-on-write (CoW) reference counting and Automatic Prefix Caching (APC) LRU eviction.
   - Strict zero-leakage physical block conservation invariant (`free + apc_evictable + active == total_blocks`) verified at every simulation step, across completions and memory-pressure preemptions.
2. **Hardware Roofline & Continuous-Batching Calibration (`<= 1.5%` MAPE)**:
   - Models compute-bound prefill FLOPs (`2N` dense projections + quadratic FlashAttention), memory-bandwidth-bound decode (`model weights + KV cache reads`), Tensor-Parallel AllReduce communication overhead, and kernel scheduling overhead.
   - Supports classic vLLM v0 unchunked FCFS (`fcfs_no_chunk`), vLLM v1 chunked prefill (`fcfs_chunked_prefill`), prefix-aware APC scheduling (`apc_prefix_aware`), and SLA-adaptive scheduling (`cost_sla_adaptive`).
   - Calibrates hardware roofline parameters against reference serving traces to achieve **`< 1.5%` MAPE** across TTFT, TPOT, and token throughput on unseen held-out regimes.
3. **GPU Serving `$/1M-Token` vs Goodput Pareto Optimization**:
   - Sweeps multi-SKU GPU configurations (`L40S-48G`, `A100-80G`, `H100-80G`, `RTX-PRO-6000-Blackwell-96G`), Tensor-Parallelism degrees (`TP = 1, 2, 4`), chunk budgets (`max_num_batched_tokens`), concurrency caps (`max_num_seqs`), and APC settings under strict SLA constraints (`P95 TTFT <= 250 ms`, `P95 TPOT <= 35 ms`).
   - Computes the exact Pareto frontier of `$/1M tokens` vs SLA Goodput (`req/s`), delivering `>= 25%` cost reduction over naive unchunked default serving configurations.
4. **Scale, Determinism & Reproducibility**:
   - Deterministic discrete-event replay verified bit-identically via SHA-256 across repeated 5,000-request runs with zero flaky nondeterminism.
