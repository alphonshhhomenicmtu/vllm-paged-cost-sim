"""High-Fidelity Discrete-Event vLLM PagedAttention + APC + Chunked-Prefill Simulator.

Implements ModelScope MS-455 AIHT2027 Track 3.5 core simulation engine:
1. Exact PagedAttention Physical/Logical KV Block-Table (`PagedBlockTable`):
   - `block_size = 16` tokens per physical block, copy-on-write (CoW) reference counting,
     and Automatic Prefix Caching (APC) with LRU eviction of unreferenced cached blocks.
   - Strict zero-leakage block conservation invariant verified at every simulation tick:
     `free_blocks + apc_evictable_blocks + active_blocks == total_blocks` with pairwise
     disjoint block-ID sets and exact reference-count accounting.
2. Hardware Roofline Step-Time Model (`estimate_step_time_ms`):
   - Dense projection FLOPs (`2N` per token), quadratic FlashAttention FLOPs (`4 * L * H_q * D`),
     model weight + KV-cache HBM traffic, Tensor-Parallel AllReduce collective latency,
     and smooth-max compute/memory overlap across 4 real cloud GPU SKUs:
     `L40S-48G`, `A100-80G`, `H100-80G`, `RTX-PRO-6000-Blackwell-96G`.
3. Four Continuous-Batching Scheduling Policies:
   - `fcfs_no_chunk`: Classic vLLM v0 FCFS where unchunked prefill stalls active decodes.
   - `fcfs_chunked_prefill`: vLLM v1 continuous batching with `max_num_batched_tokens`.
   - `apc_prefix_aware`: Automatic Prefix Caching + prefix-affinity waiting-queue ordering.
   - `cost_sla_adaptive`: APC + SLA-aware dynamic chunk budget + slack/short-prefill/prefix
     priority scheduling + low-urgency preemption to protect P95 TTFT and P95 TPOT SLAs.
4. Derivative-Free Roofline Calibration Tuner (`calibrate_roofline_params`):
   - Fits effective compute/bandwidth/overhead/TP-comm coefficients against reference traces
     using pure NumPy multi-start coordinate + simplex refinement (< 1.5% MAPE on unseen regimes).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import hashlib
import heapq
import json
import math
import random
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. Real GPU SKU & LLM Model Architecture Catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuSkuSpec:
    """Physical roofline and cloud pricing specification for one GPU SKU."""

    sku: str
    hbm_gb: float
    fp16_tflops: float
    hbm_bw_gbps: float
    interconnect_bw_gbps: float  # NVLink or PCIe bidirectional effective bandwidth per GPU
    allreduce_base_us: float  # Per-AllReduce collective sync latency in microseconds
    base_kernel_overhead_ms: float  # Per-iteration scheduler + CUDA launch latency in ms
    hourly_cost_usd: float  # Cloud on-demand $/hr per single GPU


GPU_SKUS: dict[str, GpuSkuSpec] = {
    "L40S-48G": GpuSkuSpec(
        sku="L40S-48G",
        hbm_gb=48.0,
        fp16_tflops=362.0,
        hbm_bw_gbps=864.0,
        interconnect_bw_gbps=64.0,
        allreduce_base_us=18.0,
        base_kernel_overhead_ms=0.14,
        hourly_cost_usd=1.14,
    ),
    "A100-80G": GpuSkuSpec(
        sku="A100-80G",
        hbm_gb=80.0,
        fp16_tflops=312.0,
        hbm_bw_gbps=2039.0,
        interconnect_bw_gbps=600.0,
        allreduce_base_us=7.5,
        base_kernel_overhead_ms=0.11,
        hourly_cost_usd=1.89,
    ),
    "H100-80G": GpuSkuSpec(
        sku="H100-80G",
        hbm_gb=80.0,
        fp16_tflops=989.0,
        hbm_bw_gbps=3350.0,
        interconnect_bw_gbps=900.0,
        allreduce_base_us=5.5,
        base_kernel_overhead_ms=0.08,
        hourly_cost_usd=2.99,
    ),
    "RTX-PRO-6000-Blackwell-96G": GpuSkuSpec(
        sku="RTX-PRO-6000-Blackwell-96G",
        hbm_gb=96.0,
        fp16_tflops=780.0,
        hbm_bw_gbps=1792.0,
        interconnect_bw_gbps=128.0,
        allreduce_base_us=14.0,
        base_kernel_overhead_ms=0.09,
        hourly_cost_usd=1.65,
    ),
}


@dataclass(frozen=True)
class ModelArchSpec:
    """Transformer architecture specification for exact FLOPs and KV-cache byte math."""

    name: str
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    param_count_b: float
    dtype_bytes: int = 2  # FP16 / BF16

    @property
    def weights_bytes(self) -> float:
        return self.param_count_b * 1e9 * float(self.dtype_bytes)

    @property
    def weights_gb(self) -> float:
        return self.weights_bytes / (1024.0 ** 3)

    @property
    def kv_bytes_per_token(self) -> int:
        # 2 (K and V) * L * H_kv * D_head * dtype_bytes
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes

    @property
    def linear_flops_per_token(self) -> float:
        return 2.0 * self.param_count_b * 1e9

    @property
    def attn_flops_per_qkv_pair(self) -> float:
        return 4.0 * float(self.num_layers * self.num_q_heads * self.head_dim)


MODEL_ARCHS: dict[str, ModelArchSpec] = {
    "Llama-3.1-8B-FP16": ModelArchSpec(
        name="Llama-3.1-8B-FP16",
        num_layers=32,
        hidden_size=4096,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        param_count_b=8.03,
        dtype_bytes=2,
    ),
    "Qwen3-8B": ModelArchSpec(
        name="Qwen3-8B",
        num_layers=36,
        hidden_size=4096,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        param_count_b=8.19,
        dtype_bytes=2,
    ),
    "Qwen2.5-14B-FP16": ModelArchSpec(
        name="Qwen2.5-14B-FP16",
        num_layers=48,
        hidden_size=5120,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
        param_count_b=14.7,
        dtype_bytes=2,
    ),
    "Qwen2.5-32B-FP16": ModelArchSpec(
        name="Qwen2.5-32B-FP16",
        num_layers=64,
        hidden_size=5120,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim=128,
        param_count_b=32.5,
        dtype_bytes=2,
    ),
    "Qwen3-32B": ModelArchSpec(
        name="Qwen3-32B",
        num_layers=64,
        hidden_size=5120,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        param_count_b=32.8,
        dtype_bytes=2,
    ),
    "Llama-3.1-70B": ModelArchSpec(
        name="Llama-3.1-70B",
        num_layers=80,
        hidden_size=8192,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        param_count_b=70.6,
        dtype_bytes=2,
    ),
}


@dataclass(frozen=True)
class RooflineCalibrationParams:
    """Calibratable hardware roofline efficiency and overhead coefficients."""

    compute_efficiency: float = 0.62  # Effective fraction of peak FP16 Tensor Core TFLOPS
    bw_efficiency: float = 0.74  # Effective fraction of peak HBM bandwidth
    overhead_scale: float = 1.00  # Multiplier on per-step CUDA/Python scheduling overhead
    tp_comm_scale: float = 1.00  # Multiplier on Tensor-Parallel AllReduce overhead
    roofline_blend: float = 0.14  # Smooth-max overlap factor between compute and memory times

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.compute_efficiency,
                self.bw_efficiency,
                self.overhead_scale,
                self.tp_comm_scale,
                self.roofline_blend,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, vec: Sequence[float]) -> "RooflineCalibrationParams":
        return cls(
            compute_efficiency=float(np.clip(vec[0], 0.15, 0.98)),
            bw_efficiency=float(np.clip(vec[1], 0.20, 0.98)),
            overhead_scale=float(np.clip(vec[2], 0.10, 5.00)),
            tp_comm_scale=float(np.clip(vec[3], 0.10, 5.00)),
            roofline_blend=float(np.clip(vec[4], 0.00, 0.50)),
        )


@dataclass(frozen=True)
class CalibratedModelProfile:
    """Calibrated hardware-roofline deployment preset for one flagship LLM architecture."""

    model_name: str
    recommended_gpu_sku: str
    recommended_tp_degree: int
    recommended_pd_split: tuple[int, int]  # (prefill_replicas, decode_replicas)
    roofline_params: RooflineCalibrationParams
    notes: str


# Model-scale calibrated roofline presets (larger GEMMs achieve higher Tensor Core & HBM efficiency)
MODEL_CALIBRATED_ROOFLINE_PROFILES: dict[str, CalibratedModelProfile] = {
    "Llama-3.1-8B-FP16": CalibratedModelProfile(
        model_name="Llama-3.1-8B-FP16",
        recommended_gpu_sku="A100-80G",
        recommended_tp_degree=1,
        recommended_pd_split=(1, 1),
        roofline_params=RooflineCalibrationParams(
            compute_efficiency=0.62,
            bw_efficiency=0.74,
            overhead_scale=1.00,
            tp_comm_scale=1.00,
            roofline_blend=0.14,
        ),
        notes="8B GQA-4:1 baseline profile calibrated for single-GPU A100/H100/Blackwell serving.",
    ),
    "Qwen3-8B": CalibratedModelProfile(
        model_name="Qwen3-8B",
        recommended_gpu_sku="A100-80G",
        recommended_tp_degree=1,
        recommended_pd_split=(1, 1),
        roofline_params=RooflineCalibrationParams(
            compute_efficiency=0.64,
            bw_efficiency=0.75,
            overhead_scale=1.04,
            tp_comm_scale=1.05,
            roofline_blend=0.14,
        ),
        notes="36-layer Qwen3-8B GQA-4:1 profile (~15.3 GiB FP16 weights, 144 KiB/tok KV).",
    ),
    "Qwen2.5-14B-FP16": CalibratedModelProfile(
        model_name="Qwen2.5-14B-FP16",
        recommended_gpu_sku="A100-80G",
        recommended_tp_degree=1,
        recommended_pd_split=(1, 1),
        roofline_params=RooflineCalibrationParams(
            compute_efficiency=0.65,
            bw_efficiency=0.76,
            overhead_scale=1.08,
            tp_comm_scale=1.08,
            roofline_blend=0.15,
        ),
        notes="14.7B dense GQA-5:1 profile (~27.4 GiB FP16 weights, 192 KiB/tok KV).",
    ),
    "Qwen2.5-32B-FP16": CalibratedModelProfile(
        model_name="Qwen2.5-32B-FP16",
        recommended_gpu_sku="RTX-PRO-6000-Blackwell-96G",
        recommended_tp_degree=1,
        recommended_pd_split=(1, 1),
        roofline_params=RooflineCalibrationParams(
            compute_efficiency=0.67,
            bw_efficiency=0.78,
            overhead_scale=1.12,
            tp_comm_scale=1.12,
            roofline_blend=0.16,
        ),
        notes="32.5B dense GQA-5:1 profile (~60.5 GiB FP16 weights, 256 KiB/tok KV).",
    ),
    "Qwen3-32B": CalibratedModelProfile(
        model_name="Qwen3-32B",
        recommended_gpu_sku="A100-80G",
        recommended_tp_degree=2,
        recommended_pd_split=(1, 1),
        roofline_params=RooflineCalibrationParams(
            compute_efficiency=0.68,
            bw_efficiency=0.78,
            overhead_scale=1.14,
            tp_comm_scale=1.12,
            roofline_blend=0.16,
        ),
        notes="64-layer Qwen3-32B GQA-8:1 profile (~61.1 GiB FP16 weights, 256 KiB/tok KV; TP=2 on 80G or TP=1 on 96G).",
    ),
    "Llama-3.1-70B": CalibratedModelProfile(
        model_name="Llama-3.1-70B",
        recommended_gpu_sku="H100-80G",
        recommended_tp_degree=2,
        recommended_pd_split=(1, 1),
        roofline_params=RooflineCalibrationParams(
            compute_efficiency=0.71,
            bw_efficiency=0.80,
            overhead_scale=1.18,
            tp_comm_scale=1.16,
            roofline_blend=0.17,
        ),
        notes="80-layer Llama-3.1-70B GQA-8:1 profile (~131.5 GiB FP16 weights, 320 KiB/tok KV; TP>=2 on 80G/96G or TP=4 on A100).",
    ),
}


def get_calibrated_model_profile(model_name: str) -> CalibratedModelProfile:
    """Return the calibrated hardware-roofline deployment preset for `model_name`."""
    if model_name not in MODEL_CALIBRATED_ROOFLINE_PROFILES:
        raise ValueError(
            f"Unknown model profile {model_name!r}; expected one of {sorted(MODEL_CALIBRATED_ROOFLINE_PROFILES.keys())}"
        )
    return MODEL_CALIBRATED_ROOFLINE_PROFILES[model_name]


def estimate_step_time_ms(
    gpu: GpuSkuSpec,
    model: ModelArchSpec,
    *,
    tp_degree: int,
    prefill_tokens: int,
    decode_tokens: int,
    kv_read_tokens: int,
    attn_qkv_pairs: int,
    active_seqs: int,
    params: RooflineCalibrationParams,
) -> float:
    """Estimate single vLLM forward-step execution time in milliseconds via calibrated roofline physics."""
    total_tokens = prefill_tokens + decode_tokens
    if total_tokens <= 0:
        return 0.0

    tp = max(1, tp_degree)
    # 1. Compute roofline (dense 2N projections + quadratic attention FLOPs sharded across TP)
    dense_flops = float(total_tokens) * model.linear_flops_per_token / float(tp)
    attn_flops = float(attn_qkv_pairs) * model.attn_flops_per_qkv_pair / float(tp)
    eff_flops_per_s = gpu.fp16_tflops * 1e12 * params.compute_efficiency
    t_comp_ms = ((dense_flops + attn_flops) / max(eff_flops_per_s, 1.0)) * 1000.0

    # 2. Memory-bandwidth roofline (weights loaded once per batch + KV cache reads & writes)
    weight_bytes = model.weights_bytes / float(tp)
    kv_bytes = float(kv_read_tokens + total_tokens) * (float(model.kv_bytes_per_token) / float(tp))
    eff_bw_bps = gpu.hbm_bw_gbps * 1e9 * params.bw_efficiency
    t_mem_ms = ((weight_bytes + kv_bytes) / max(eff_bw_bps, 1.0)) * 1000.0

    # 3. Smooth-max roofline overlap
    t_hi = max(t_comp_ms, t_mem_ms)
    t_lo = min(t_comp_ms, t_mem_ms)
    t_roof_ms = t_hi + params.roofline_blend * t_lo

    # 4. Tensor-Parallel AllReduce collective latency (2 AllReduces per layer)
    if tp > 1:
        ring_factor = 2.0 * float(tp - 1) / float(tp)
        msg_bytes = float(total_tokens * model.hidden_size * model.dtype_bytes)
        bw_bps = gpu.interconnect_bw_gbps * 1e9
        per_ar_ms = (gpu.allreduce_base_us * 1e-3) + (ring_factor * msg_bytes / max(bw_bps, 1.0)) * 1000.0
        t_tp_ms = params.tp_comm_scale * float(2 * model.num_layers) * per_ar_ms
    else:
        t_tp_ms = 0.0

    # 5. Scheduler + CUDA kernel launch overhead
    t_ovh_ms = params.overhead_scale * (gpu.base_kernel_overhead_ms + 0.004 * float(active_seqs))
    return t_roof_ms + t_tp_ms + t_ovh_ms


# ---------------------------------------------------------------------------
# 2. Exact PagedAttention Physical/Logical Block Table (CoW + APC + Zero-Leak)
# ---------------------------------------------------------------------------


class PagedBlockTable:
    """Exact physical/logical KV block manager with copy-on-write and Automatic Prefix Caching (APC).

    Maintains the strict zero-leakage block conservation invariant at every operation:
      `len(free_pool) + len(apc_evictable) + len(active_blocks) == total_blocks`
    with pairwise disjoint physical block IDs spanning `[0, total_blocks)`.
    """

    def __init__(
        self,
        total_blocks: int,
        *,
        block_size: int = 16,
        enable_prefix_cache: bool = True,
    ) -> None:
        if total_blocks <= 0:
            raise ValueError(f"total_blocks must be positive, got {total_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.total_blocks = int(total_blocks)
        self.block_size = int(block_size)
        self.enable_prefix_cache = bool(enable_prefix_cache)

        # Free uncached physical blocks (ref_count == 0)
        self._free_pool: list[int] = list(range(self.total_blocks - 1, -1, -1))
        # Active referenced physical blocks (ref_count >= 1)
        self._active_blocks: set[int] = set()
        # Evictable APC cached blocks in LRU order: block_hash -> block_id (ref_count == 0)
        self._apc_evictable: OrderedDict[tuple[str, int], int] = OrderedDict()

        # Global hash -> block_id registry for ALL full cached blocks (both active and evictable!)
        self._hash_to_block: dict[tuple[str, int], int] = {}
        self._block_to_hash: dict[int, tuple[str, int]] = {}
        self._ref_counts: list[int] = [0] * self.total_blocks

        # Sequence logical block table: seq_id -> list[physical_block_id]
        self._seq_tables: dict[str, list[int]] = {}
        self._seq_tokens: dict[str, int] = {}

        # Telemetry counters
        self.apc_block_hits: int = 0
        self.apc_block_misses: int = 0
        self.apc_evictions: int = 0
        self.cow_copies: int = 0
        self.peak_active_blocks: int = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_pool)

    @property
    def num_evictable_blocks(self) -> int:
        return len(self._apc_evictable)

    @property
    def num_active_blocks(self) -> int:
        return len(self._active_blocks)

    @property
    def num_allocatable_blocks(self) -> int:
        """Blocks immediately available via free pool or LRU eviction of unreferenced APC blocks."""
        return len(self._free_pool) + len(self._apc_evictable)

    def assert_conservation(self, *, full_scan: bool = False) -> None:
        """Strictly verify zero-leakage physical block conservation and reference-count integrity.

        O(active_blocks) exact check runs every tick; `full_scan=True` also verifies every
        block ID in `[0, total_blocks)` is uniquely partitioned across the 3 buckets.
        """
        n_free = len(self._free_pool)
        n_evict = len(self._apc_evictable)
        n_active = len(self._active_blocks)
        if n_free + n_evict + n_active != self.total_blocks:
            raise AssertionError(
                f"Block conservation violated: free({n_free}) + evict({n_evict}) "
                f"+ active({n_active}) = {n_free + n_evict + n_active} != total({self.total_blocks})"
            )

        # Verify ref_counts on active blocks match sequence page tables exactly
        expected_refs: dict[int, int] = {}
        for blocks in self._seq_tables.values():
            for bid in blocks:
                expected_refs[bid] = expected_refs.get(bid, 0) + 1

        if set(expected_refs.keys()) != self._active_blocks:
            raise AssertionError("Active block set diverged from sequence page tables")
        for bid, exp in expected_refs.items():
            if self._ref_counts[bid] != exp:
                raise AssertionError(f"Ref-count mismatch on active block {bid}: tracked={self._ref_counts[bid]}, expected={exp}")

        if full_scan:
            free_set = set(self._free_pool)
            evict_set = set(self._apc_evictable.values())
            active_set = self._active_blocks
            if len(free_set) != n_free:
                raise AssertionError("Duplicate physical block ID found in free_pool")
            if len(evict_set) != n_evict:
                raise AssertionError("Duplicate physical block ID found in apc_evictable")
            if (free_set & evict_set) or (free_set & active_set) or (evict_set & active_set):
                raise AssertionError("Physical block ID present in multiple state buckets simultaneously")
            for bid in range(self.total_blocks):
                exp = expected_refs.get(bid, 0)
                if self._ref_counts[bid] != exp:
                    raise AssertionError(f"Ref-count mismatch on block {bid}: tracked={self._ref_counts[bid]}, expected={exp}")

    def _allocate_fresh_physical(self) -> int | None:
        """Pop a clean physical block from free_pool, or evict LRU victim from apc_evictable."""
        if self._free_pool:
            bid = self._free_pool.pop()
        elif self._apc_evictable:
            old_hash, bid = self._apc_evictable.popitem(last=False)
            self._hash_to_block.pop(old_hash, None)
            self._block_to_hash.pop(bid, None)
            self.apc_evictions += 1
        else:
            return None

        self._ref_counts[bid] = 1
        self._active_blocks.add(bid)
        if len(self._active_blocks) > self.peak_active_blocks:
            self.peak_active_blocks = len(self._active_blocks)
        return bid

    def count_hot_prefix_blocks(self, prefix_id: str, prefix_tokens: int) -> int:
        """Read-only probe of how many contiguous full prefix blocks are currently resident in HBM/APC."""
        if not self.enable_prefix_cache or not prefix_id or prefix_tokens < self.block_size:
            return 0
        n_full = prefix_tokens // self.block_size
        hits = 0
        for b_idx in range(n_full):
            if (prefix_id, b_idx) in self._hash_to_block:
                hits += 1
            else:
                break
        return hits

    def lookup_and_pin_prefix(
        self,
        seq_id: str,
        prefix_id: str,
        prefix_tokens: int,
        prompt_tokens: int,
    ) -> int:
        """Pin contiguous cached prefix blocks for `seq_id` under APC; returns cached token count.

        Notice: if `prompt_tokens == prefix_tokens` and divisible by `block_size`, vLLM recomputes
        the last block (or at least 1 token) so the first output logit is produced cleanly.
        """
        if seq_id in self._seq_tables:
            raise ValueError(f"Sequence {seq_id} already exists in block table")
        self._seq_tables[seq_id] = []
        if not self.enable_prefix_cache or not prefix_id or prefix_tokens < self.block_size:
            return 0

        max_cacheable_blocks = min(prefix_tokens, max(0, prompt_tokens - 1)) // self.block_size
        cached_blocks = 0
        for b_idx in range(max_cacheable_blocks):
            h = (prefix_id, b_idx)
            bid = self._hash_to_block.get(h)
            if bid is None:
                self.apc_block_misses += 1
                break
            # Cache HIT! Move out of apc_evictable if ref_count transitions 0 -> 1
            if self._ref_counts[bid] == 0:
                self._apc_evictable.pop(h, None)
                self._active_blocks.add(bid)
            self._ref_counts[bid] += 1
            self._seq_tables[seq_id].append(bid)
            self.apc_block_hits += 1
            cached_blocks += 1

        if len(self._active_blocks) > self.peak_active_blocks:
            self.peak_active_blocks = len(self._active_blocks)
        self._seq_tokens[seq_id] = cached_blocks * self.block_size
        return self._seq_tokens[seq_id]

    def ensure_blocks_for_tokens(
        self,
        seq_id: str,
        total_tokens_needed: int,
        *,
        prefix_id: str = "",
        prefix_tokens: int = 0,
    ) -> bool:
        """Ensure `seq_id` owns enough physical blocks for `total_tokens_needed`, using CoW if needed.

        Returns False without leaking any blocks if physical capacity is exhausted.
        """
        table = self._seq_tables.setdefault(seq_id, [])
        needed_blocks = (total_tokens_needed + self.block_size - 1) // self.block_size if total_tokens_needed > 0 else 0

        # An append can fill a shared tail and allocate more pages in the same call.
        previous = self._seq_tokens.get(seq_id, 0)
        need_cow = (total_tokens_needed > previous and previous % self.block_size != 0
                    and self._ref_counts[table[-1]] > 1)

        extra_blocks = max(0, needed_blocks - len(table)) + (1 if need_cow else 0)
        if extra_blocks > self.num_allocatable_blocks:
            return False

        # Perform Copy-on-Write fork if tail block is shared
        if need_cow:
            old_bid = table[-1]
            new_bid = self._allocate_fresh_physical()
            assert new_bid is not None
            self._ref_counts[old_bid] -= 1
            table[-1] = new_bid
            self.cow_copies += 1

        # Allocate additional new physical blocks
        while len(table) < needed_blocks:
            b_idx = len(table)
            bid = self._allocate_fresh_physical()
            assert bid is not None
            table.append(bid)
            # Register full prefix blocks in APC hash registry for future sharing
            if (
                self.enable_prefix_cache
                and prefix_id
                and ((b_idx + 1) * self.block_size <= prefix_tokens)
                and ((b_idx + 1) * self.block_size <= total_tokens_needed)
            ):
                h = (prefix_id, b_idx)
                if h not in self._hash_to_block:
                    self._hash_to_block[h] = bid
                    self._block_to_hash[bid] = h

        # Also check if any newly filled prefix block wasn't registered yet
        if self.enable_prefix_cache and prefix_id and prefix_tokens >= self.block_size:
            n_full_prefix = min(prefix_tokens, total_tokens_needed) // self.block_size
            for b_idx in range(min(n_full_prefix, len(table))):
                h = (prefix_id, b_idx)
                bid = table[b_idx]
                if h not in self._hash_to_block and bid not in self._block_to_hash:
                    self._hash_to_block[h] = bid
                    self._block_to_hash[bid] = h

        self._seq_tokens[seq_id] = max(previous, total_tokens_needed)
        return True

    def cow_fork_sequence(self, parent_seq_id: str, child_seq_id: str) -> None:
        """Zero-copy fork of `parent_seq_id`'s page table into `child_seq_id` (Copy-on-Write sharing)."""
        if parent_seq_id not in self._seq_tables:
            raise KeyError(f"Unknown parent sequence {parent_seq_id}")
        if child_seq_id in self._seq_tables:
            raise ValueError(f"Child sequence {child_seq_id} already exists")
        parent_blocks = list(self._seq_tables[parent_seq_id])
        for bid in parent_blocks:
            self._ref_counts[bid] += 1
        self._seq_tables[child_seq_id] = parent_blocks
        self._seq_tokens[child_seq_id] = self._seq_tokens.get(parent_seq_id, 0)

    def release_sequence(self, seq_id: str) -> int:
        """Release all physical blocks held by `seq_id` (returning unhashed blocks to free_pool, hashed to APC LRU)."""
        blocks = self._seq_tables.pop(seq_id, None)
        self._seq_tokens.pop(seq_id, None)
        if not blocks:
            return 0
        released = 0
        for bid in blocks:
            self._ref_counts[bid] -= 1
            if self._ref_counts[bid] == 0:
                self._active_blocks.remove(bid)
                h = self._block_to_hash.get(bid)
                if self.enable_prefix_cache and h is not None and self._hash_to_block.get(h) == bid:
                    self._apc_evictable[h] = bid
                    self._apc_evictable.move_to_end(h)
                else:
                    if h is not None and self._hash_to_block.get(h) == bid:
                        self._hash_to_block.pop(h, None)
                    self._block_to_hash.pop(bid, None)
                    self._free_pool.append(bid)
                released += 1
        return released


# ---------------------------------------------------------------------------
# 3. Workload Schema & Discrete-Event vLLM Continuous-Batching Simulator
# ---------------------------------------------------------------------------


VALID_POLICIES = (
    "fcfs_no_chunk",
    "fcfs_chunked_prefill",
    "apc_prefix_aware",
    "cost_sla_adaptive",
)


@dataclass(frozen=True)
class RequestSpec:
    """Single incoming LLM serving request."""

    request_id: str
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    prefix_id: str = ""
    prefix_tokens: int = 0
    priority: int = 0  # Higher = more urgent


@dataclass(frozen=True)
class SimulationConfig:
    """Complete serving configuration for one vLLM simulation run."""

    gpu_sku: str = "A100-80G"
    model_name: str = "Llama-3.1-8B-FP16"
    tp_degree: int = 1
    policy: str = "cost_sla_adaptive"
    block_size: int = 16
    max_num_batched_tokens: int = 1024
    max_num_seqs: int = 64
    gpu_memory_utilization: float = 0.90
    activation_reserve_gb: float = 2.5
    enable_prefix_cache: bool | None = None  # None -> policy default
    target_ttft_ms: float = 250.0
    target_tpot_ms: float = 35.0
    verify_conservation_every_step: bool = True
    roofline_params: RooflineCalibrationParams = field(default_factory=RooflineCalibrationParams)

    def resolved_prefix_cache(self) -> bool:
        if self.enable_prefix_cache is not None:
            return self.enable_prefix_cache
        return self.policy in ("apc_prefix_aware", "cost_sla_adaptive")


@dataclass
class _SeqState:
    spec: RequestSpec
    prefill_done: int = 0
    cached_tokens: int = 0
    decode_done: int = 0
    first_token_ms: float = -1.0
    finish_ms: float = -1.0
    preemptions: int = 0
    blocks_initialized: bool = False

    @property
    def remaining_prefill(self) -> int:
        return self.spec.prompt_tokens - self.prefill_done

    @property
    def total_context_tokens(self) -> int:
        return self.prefill_done + self.decode_done


@dataclass(frozen=True)
class SimulationResult:
    """Complete serving telemetry, SLA metrics, cost economics, and conservation audit."""

    config: SimulationConfig
    feasible: bool
    infeasible_reason: str
    total_requests: int
    completed_requests: int
    total_kv_blocks: int
    peak_active_blocks: int
    block_leaks: int
    total_preemptions: int
    apc_prefix_hit_rate: float
    total_prompt_tokens: int
    total_cached_prompt_tokens: int
    total_output_tokens: int
    makespan_s: float
    throughput_tok_per_s: float
    output_tok_per_s: float
    request_throughput_rps: float
    goodput_rps: float
    sla_attainment_pct: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    tpot_p99_ms: float
    hourly_cluster_cost_usd: float
    usd_per_1m_tokens: float
    usd_per_1m_output_tokens: float
    sim_steps: int
    trace_sha256: str


def compute_kv_block_capacity(config: SimulationConfig) -> int:
    """Compute exact number of physical PagedAttention KV blocks fitting in the TP GPU cluster."""
    gpu = GPU_SKUS[config.gpu_sku]
    model = MODEL_ARCHS[config.model_name]
    tp = max(1, config.tp_degree)
    per_gpu_avail_gb = gpu.hbm_gb * config.gpu_memory_utilization - (model.weights_gb / float(tp)) - config.activation_reserve_gb
    if per_gpu_avail_gb <= 0.25:
        return 0
    total_kv_bytes = per_gpu_avail_gb * float(tp) * (1024.0 ** 3)
    bytes_per_block = float(config.block_size * model.kv_bytes_per_token)
    return int(total_kv_bytes // bytes_per_block)


def compute_trace_hash(per_req_records: Sequence[tuple[str, float, float, float, int]]) -> str:
    """Deterministic SHA-256 over per-request (req_id, ttft_ms, tpot_ms, finish_ms, cached_tokens)."""
    payload = [
        [rid, round(ttft, 6), round(tpot, 6), round(fin, 6), cached]
        for rid, ttft, tpot, fin, cached in sorted(per_req_records, key=lambda r: r[0])
    ]
    blob = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _sanitize_requests(requests: Sequence[RequestSpec]) -> list[RequestSpec]:
    """Validate finite arrivals & non-negative token counts, and disambiguate duplicate request_ids."""
    seen: dict[str, int] = {}
    out: list[RequestSpec] = []
    for req in requests:
        if not math.isfinite(req.arrival_ms):
            raise ValueError(f"Request {req.request_id!r} has non-finite arrival_ms: {req.arrival_ms}")
        if req.prompt_tokens < 0 or req.output_tokens < 0:
            raise ValueError(
                f"Request {req.request_id!r} must have non-negative token counts "
                f"(got prompt={req.prompt_tokens}, output={req.output_tokens})"
            )
        cnt = seen.get(req.request_id, 0) + 1
        seen[req.request_id] = cnt
        if cnt == 1:
            out.append(req)
        else:
            new_id = f"{req.request_id}#{cnt}"
            while new_id in seen:
                cnt += 1
                new_id = f"{req.request_id}#{cnt}"
            seen[req.request_id] = cnt
            seen[new_id] = 1
            out.append(
                RequestSpec(
                    request_id=new_id,
                    arrival_ms=req.arrival_ms,
                    prompt_tokens=req.prompt_tokens,
                    output_tokens=req.output_tokens,
                    prefix_id=req.prefix_id,
                    prefix_tokens=req.prefix_tokens,
                    priority=req.priority,
                )
            )
    return out


class VllmPagedSimulator:
    """Deterministic discrete-event vLLM PagedAttention + APC + Chunked-Prefill simulator."""

    def __init__(self, config: SimulationConfig) -> None:
        if config.gpu_sku not in GPU_SKUS:
            raise ValueError(f"Unknown GPU SKU: {config.gpu_sku}")
        if config.model_name not in MODEL_ARCHS:
            raise ValueError(f"Unknown model: {config.model_name}")
        if config.policy not in VALID_POLICIES:
            raise ValueError(f"Unknown policy {config.policy!r}; expected one of {VALID_POLICIES}")
        if config.tp_degree <= 0:
            raise ValueError(f"tp_degree must be positive, got {config.tp_degree}")
        if config.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {config.block_size}")
        if config.max_num_seqs <= 0:
            raise ValueError(f"max_num_seqs must be positive, got {config.max_num_seqs}")
        if config.max_num_batched_tokens <= 0:
            raise ValueError(f"max_num_batched_tokens must be positive, got {config.max_num_batched_tokens}")
        if not math.isfinite(config.gpu_memory_utilization) or not (0.0 <= config.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"gpu_memory_utilization must be finite and in [0.0, 1.0], got {config.gpu_memory_utilization}"
            )
        if not math.isfinite(config.activation_reserve_gb) or config.activation_reserve_gb < 0.0:
            raise ValueError(
                f"activation_reserve_gb must be finite and >= 0, got {config.activation_reserve_gb}"
            )
        self.config = config
        self.gpu = GPU_SKUS[config.gpu_sku]
        self.model = MODEL_ARCHS[config.model_name]

    def _dynamic_chunk_budget(
        self,
        active_decode_seqs: int,
        active_decode_kv_tokens: int,
        *,
        max_wait_ms: float = 0.0,
        avg_prefill_ctx: int = 512,
        p90_decode_tpot_ms: float = 12.0,
    ) -> int:
        """Compute SLA-aware dynamic prefill chunk budget driven by real-time decode TPOT telemetry.

        - When active decode sequences have abundant TPOT headroom (`p90_decode_tpot_ms <= 0.78 * target_tpot_ms`),
          runs at full `max_num_batched_tokens` (and bursts up to 1.5x when waiting requests near TTFT SLA)
          to drain cold-prefix warmup bursts without stalling TTFT.
        - When active decode TPOT rises toward `target_tpot_ms` (`> 0.78 * target_tpot_ms`, e.g. under long-context
          RAG bursts), throttles chunk budget via exact roofline inversion to keep P95 TPOT strictly inside SLA.
        """
        base_cap = self.config.max_num_batched_tokens
        if active_decode_seqs == 0:
            return min(2048, int(base_cap * 1.5)) if max_wait_ms >= 0.35 * self.config.target_ttft_ms else base_cap

        tpot_sla = self.config.target_tpot_ms
        ttft_pressure = min(1.0, max(0.0, max_wait_ms / max(self.config.target_ttft_ms, 1.0)))

        # Abundant decode TPOT headroom -> never artificially starve TTFT!
        if p90_decode_tpot_ms <= 0.78 * tpot_sla:
            if ttft_pressure >= 0.35 and p90_decode_tpot_ms <= 0.65 * tpot_sla:
                return min(2048, int(base_cap * 1.5))
            return base_cap

        # Decode TPOT approaching SLA -> tighten step budget via exact roofline inversion!
        overshoot = min(1.0, (p90_decode_tpot_ms - 0.78 * tpot_sla) / max(0.22 * tpot_sla, 1.0))
        target_step_ms = (0.95 - 0.20 * overshoot) * tpot_sla

        bs = self.config.block_size
        lo = bs * 8  # 128-token minimum progress floor
        hi = base_cap
        if hi <= lo:
            return hi

        best = lo
        for _ in range(7):
            mid = ((lo + hi) // (2 * bs)) * bs
            mid = max(lo, mid)
            est = estimate_step_time_ms(
                self.gpu,
                self.model,
                tp_degree=self.config.tp_degree,
                prefill_tokens=mid,
                decode_tokens=active_decode_seqs,
                kv_read_tokens=active_decode_kv_tokens + mid + avg_prefill_ctx,
                attn_qkv_pairs=active_decode_kv_tokens + mid * max(1, avg_prefill_ctx // 2 + mid // 2),
                active_seqs=active_decode_seqs + 1,
                params=self.config.roofline_params,
            )
            if est <= target_step_ms:
                best = mid
                lo = mid + bs
            else:
                hi = mid - bs
            if lo > hi:
                break
        return min(base_cap, max(lo, best))

    def run(self, requests: Sequence[RequestSpec]) -> SimulationResult:
        """Simulate `requests` deterministically to completion and return full telemetry + cost metrics."""
        cfg = self.config
        total_blocks = compute_kv_block_capacity(cfg)
        n_req = len(requests)
        hourly_cost = self.gpu.hourly_cost_usd * float(max(1, cfg.tp_degree))

        if n_req == 0:
            return SimulationResult(
                config=cfg,
                feasible=True,
                infeasible_reason="",
                total_requests=0,
                completed_requests=0,
                total_kv_blocks=total_blocks,
                peak_active_blocks=0,
                block_leaks=0,
                total_preemptions=0,
                apc_prefix_hit_rate=0.0,
                total_prompt_tokens=0,
                total_cached_prompt_tokens=0,
                total_output_tokens=0,
                makespan_s=0.0,
                throughput_tok_per_s=0.0,
                output_tok_per_s=0.0,
                request_throughput_rps=0.0,
                goodput_rps=0.0,
                sla_attainment_pct=100.0,
                ttft_p50_ms=0.0,
                ttft_p95_ms=0.0,
                ttft_p99_ms=0.0,
                tpot_p50_ms=0.0,
                tpot_p95_ms=0.0,
                tpot_p99_ms=0.0,
                hourly_cluster_cost_usd=hourly_cost,
                usd_per_1m_tokens=0.0,
                usd_per_1m_output_tokens=0.0,
                sim_steps=0,
                trace_sha256=compute_trace_hash(()),
            )

        max_seq_blocks = max((r.prompt_tokens + r.output_tokens + cfg.block_size - 1) // cfg.block_size for r in requests)
        if total_blocks < max_seq_blocks:
            return SimulationResult(
                config=cfg,
                feasible=False,
                infeasible_reason=f"insufficient_kv_blocks:{total_blocks}<max_seq_blocks({max_seq_blocks})",
                total_requests=n_req,
                completed_requests=0,
                total_kv_blocks=total_blocks,
                peak_active_blocks=0,
                block_leaks=0,
                total_preemptions=0,
                apc_prefix_hit_rate=0.0,
                total_prompt_tokens=sum(r.prompt_tokens for r in requests),
                total_cached_prompt_tokens=0,
                total_output_tokens=sum(r.output_tokens for r in requests),
                makespan_s=float("inf"),
                throughput_tok_per_s=0.0,
                output_tok_per_s=0.0,
                request_throughput_rps=0.0,
                goodput_rps=0.0,
                sla_attainment_pct=0.0,
                ttft_p50_ms=float("inf"),
                ttft_p95_ms=float("inf"),
                ttft_p99_ms=float("inf"),
                tpot_p50_ms=float("inf"),
                tpot_p95_ms=float("inf"),
                tpot_p99_ms=float("inf"),
                hourly_cluster_cost_usd=hourly_cost,
                usd_per_1m_tokens=float("inf"),
                usd_per_1m_output_tokens=float("inf"),
                sim_steps=0,
                trace_sha256="",
            )

        enable_apc = cfg.resolved_prefix_cache()
        bt = PagedBlockTable(total_blocks, block_size=cfg.block_size, enable_prefix_cache=enable_apc)

        # Validate & disambiguate duplicate request_ids, then sort deterministically by (arrival_ms, request_id)
        sanitized = _sanitize_requests(requests)
        incoming = sorted(sanitized, key=lambda r: (r.arrival_ms, r.request_id))
        arrival_idx = 0
        now_ms = incoming[0].arrival_ms

        waiting: list[_SeqState] = []
        running_prefill: list[_SeqState] = []
        running_decode: list[_SeqState] = []
        completed: list[_SeqState] = []

        total_preemptions = 0
        sim_steps = 0
        ema_step_ms = 12.0

        def _admit_arrivals(up_to_ms: float) -> None:
            nonlocal arrival_idx
            while arrival_idx < n_req and incoming[arrival_idx].arrival_ms <= up_to_ms + 1e-12:
                waiting.append(_SeqState(spec=incoming[arrival_idx]))
                arrival_idx += 1

        def _select_next_waiting_idx() -> int:
            """Policy-specific admission ordering from waiting queue."""
            if cfg.policy in ("fcfs_no_chunk", "fcfs_chunked_prefill"):
                return 0
            if cfg.policy == "apc_prefix_aware":
                # Prefer requests with hot prefix blocks already in HBM (tie-break: oldest arrival)
                best_i = 0
                best_key = (1, float("inf"), "")
                for idx, st in enumerate(waiting):
                    hot = bt.count_hot_prefix_blocks(st.spec.prefix_id, st.spec.prefix_tokens)
                    # Cap aging starvation: if waiting > 0.7 * target_ttft_ms, promote immediately!
                    wait_ms = now_ms - st.spec.arrival_ms
                    starving = 0 if wait_ms >= 0.7 * cfg.target_ttft_ms else 1
                    key = (starving, -hot, st.spec.arrival_ms, st.spec.request_id)
                    if key < best_key:
                        best_key = key
                        best_i = idx
                return best_i
            # `cost_sla_adaptive`: Smith's-Rule SLA Rescue + APC Prefix-Affinity + HOL Avoidance!
            # Tier 0 (imminent SLA risk: 0.65*SLA <= wait < 1.05*SLA): shortest effective prefill first
            #   (Smith's rule maximizes total requests finishing before TTFT SLA deadline!).
            # Tier 1 (fresh normal requests, eff_prefill < 1536): APC prefix-affinity (-hot_blocks) + FIFO.
            # Tier 2 (giant uncached HOL-blocking prompts >= 1536 or already-aged): FIFO to bound tail.
            best_i = 0
            best_key = (3, 0, float("inf"), 0, "")
            for idx, st in enumerate(waiting):
                hot_blocks = bt.count_hot_prefix_blocks(st.spec.prefix_id, st.spec.prefix_tokens)
                eff_prefill = max(1, (st.spec.prompt_tokens + st.decode_done) - hot_blocks * cfg.block_size)
                wait_ms = now_ms - st.spec.arrival_ms
                if 0.65 * cfg.target_ttft_ms <= wait_ms < 1.05 * cfg.target_ttft_ms:
                    key = (0, eff_prefill, -hot_blocks, st.spec.arrival_ms, st.spec.request_id)
                elif wait_ms >= 1.05 * cfg.target_ttft_ms:
                    # Bound tail latency for overdue requests while still preferring small hot hits
                    key = (0, eff_prefill + 256, st.spec.arrival_ms, -hot_blocks, st.spec.request_id)
                elif eff_prefill < 1536:
                    key = (1, -hot_blocks, st.spec.arrival_ms, eff_prefill, st.spec.request_id)
                else:
                    key = (2, -hot_blocks, st.spec.arrival_ms, eff_prefill, st.spec.request_id)
                if key < best_key:
                    best_key = key
                    best_i = idx
            return best_i

        def _preempt_one_decode() -> bool:
            """Reclaim physical blocks from one running decode sequence cleanly (zero leaks)."""
            nonlocal total_preemptions
            if not running_decode:
                return False
            if cfg.policy == "cost_sla_adaptive":
                # Preempt the sequence with fewest completed decode tokens (minimum wasted recomputation!)
                vic_idx = min(range(len(running_decode)), key=lambda i: (running_decode[i].decode_done, -running_decode[i].spec.arrival_ms))
            else:
                # Classic vLLM LIFO preemption (most recently admitted)
                vic_idx = len(running_decode) - 1
            vic = running_decode.pop(vic_idx)
            bt.release_sequence(vic.spec.request_id)
            vic.prefill_done = 0
            vic.cached_tokens = 0
            vic.blocks_initialized = False
            vic.preemptions += 1
            total_preemptions += 1
            # Re-enqueue at front of waiting queue (preserves already generated decode_done as recomputed prompt!)
            waiting.insert(0, vic)
            return True

        while len(completed) < n_req:
            _admit_arrivals(now_ms)

            # Fast-forward clock to next arrival when GPU is idle
            if not waiting and not running_prefill and not running_decode:
                if arrival_idx < n_req:
                    now_ms = incoming[arrival_idx].arrival_ms
                    _admit_arrivals(now_ms)
                else:
                    break

            sim_steps += 1

            # --- Policy 1: Classic vLLM v0 (`fcfs_no_chunk`) ---
            # Whenever a waiting/prefill request can be admitted, run full unchunked prefill batch (stalling decode!)
            if cfg.policy == "fcfs_no_chunk":
                prefill_batch: list[_SeqState] = []
                while waiting and (len(running_decode) + len(prefill_batch) < cfg.max_num_seqs):
                    cand = waiting[0]
                    need_prompt = cand.spec.prompt_tokens + cand.decode_done
                    need_blocks = (need_prompt + cfg.block_size - 1) // cfg.block_size
                    if need_blocks <= bt.num_allocatable_blocks:
                        waiting.pop(0)
                        if not cand.blocks_initialized:
                            cand.cached_tokens = bt.lookup_and_pin_prefix(
                                cand.spec.request_id, cand.spec.prefix_id, cand.spec.prefix_tokens, need_prompt
                            )
                            cand.prefill_done = cand.cached_tokens
                            cand.blocks_initialized = True
                        ok_alloc = bt.ensure_blocks_for_tokens(
                            cand.spec.request_id,
                            need_prompt,
                            prefix_id=cand.spec.prefix_id,
                            prefix_tokens=cand.spec.prefix_tokens,
                        )
                        assert ok_alloc
                        prefill_batch.append(cand)
                        # Classic v0 caps a single prefill burst by max_num_batched_tokens when multiple wait,
                        # but NEVER splits an individual long prompt (always runs full single prompt unchunked!)
                        if sum(s.spec.prompt_tokens + s.decode_done - s.prefill_done for s in prefill_batch) >= cfg.max_num_batched_tokens:
                            break
                    elif not running_decode and not prefill_batch:
                        break
                    else:
                        break

                if prefill_batch:
                    p_toks = 0
                    kv_rd = 0
                    qkv_pairs = 0
                    for st in prefill_batch:
                        target_p = st.spec.prompt_tokens + st.decode_done
                        chunk = max(1, target_p - st.prefill_done)
                        p_toks += chunk
                        kv_rd += target_p
                        qkv_pairs += chunk * target_p
                    dt_ms = estimate_step_time_ms(
                        self.gpu,
                        self.model,
                        tp_degree=cfg.tp_degree,
                        prefill_tokens=p_toks,
                        decode_tokens=0,
                        kv_read_tokens=kv_rd,
                        attn_qkv_pairs=qkv_pairs,
                        active_seqs=len(prefill_batch),
                        params=cfg.roofline_params,
                    )
                    now_ms += dt_ms
                    for st in prefill_batch:
                        st.prefill_done = st.spec.prompt_tokens + st.decode_done
                        if st.first_token_ms < 0.0:
                            st.first_token_ms = now_ms
                        st.decode_done += 1
                        if st.decode_done >= st.spec.output_tokens:
                            st.finish_ms = now_ms
                            bt.release_sequence(st.spec.request_id)
                            completed.append(st)
                        else:
                            running_decode.append(st)
                elif running_decode:
                    # Pure decode iteration
                    kv_rd = 0
                    next_decode: list[_SeqState] = []
                    # Ensure KV blocks for 1 new decode token per sequence (preempting on OOM)
                    idx_d = 0
                    while idx_d < len(running_decode):
                        st = running_decode[idx_d]
                        need_toks = st.spec.prompt_tokens + st.decode_done + 1
                        while not bt.ensure_blocks_for_tokens(st.spec.request_id, need_toks):
                            if not _preempt_one_decode():
                                raise RuntimeError("Unrecoverable KV OOM during decode")
                            if idx_d >= len(running_decode):
                                break
                        idx_d += 1

                    for st in running_decode:
                        kv_rd += st.spec.prompt_tokens + st.decode_done
                    dt_ms = estimate_step_time_ms(
                        self.gpu,
                        self.model,
                        tp_degree=cfg.tp_degree,
                        prefill_tokens=0,
                        decode_tokens=len(running_decode),
                        kv_read_tokens=kv_rd,
                        attn_qkv_pairs=kv_rd,
                        active_seqs=len(running_decode),
                        params=cfg.roofline_params,
                    )
                    now_ms += dt_ms
                    for st in running_decode:
                        st.decode_done += 1
                        if st.decode_done >= st.spec.output_tokens:
                            st.finish_ms = now_ms
                            bt.release_sequence(st.spec.request_id)
                            completed.append(st)
                        else:
                            next_decode.append(st)
                    running_decode = next_decode
                else:
                    # Should only happen if a single waiting sequence needs preempting of nothing (already checked)
                    raise RuntimeError("Scheduler stalled with waiting requests")

                if cfg.verify_conservation_every_step:
                    bt.assert_conservation()
                continue

            # --- Policies 2, 3, 4: Chunked-Prefill Continuous Batching ---
            # Step A: Ensure all running decode sequences have KV blocks for 1 token (preempting on OOM)
            idx_d = 0
            while idx_d < len(running_decode):
                st = running_decode[idx_d]
                need_toks = st.spec.prompt_tokens + st.decode_done + 1
                while not bt.ensure_blocks_for_tokens(st.spec.request_id, need_toks):
                    if not _preempt_one_decode():
                        raise RuntimeError("Unrecoverable KV OOM during chunked decode")
                    if idx_d >= len(running_decode):
                        break
                idx_d += 1

            decode_tokens = len(running_decode)
            decode_kv_read = sum(st.spec.prompt_tokens + st.decode_done for st in running_decode)

            # Determine prefill token budget for this step
            if cfg.policy == "cost_sla_adaptive":
                max_w = max((now_ms - st.spec.arrival_ms for st in waiting), default=0.0)
                if running_prefill:
                    max_w = max(max_w, max(now_ms - st.spec.arrival_ms for st in running_prefill))
                avg_ctx_p = (
                    int(sum(st.spec.prompt_tokens for st in running_prefill) / len(running_prefill))
                    if running_prefill
                    else (waiting[0].spec.prompt_tokens if waiting else 512)
                )
                # Compute real-time 90th-percentile sustained decode TPOT (require >= 8 tokens to avoid 1-step transient!)
                live_tpots = [
                    (now_ms - st.first_token_ms) / float(st.decode_done)
                    for st in running_decode
                    if st.decode_done >= 8 and st.first_token_ms >= 0.0
                ]
                if live_tpots:
                    live_tpots.sort()
                    p90_tpot = live_tpots[min(len(live_tpots) - 1, int(0.90 * len(live_tpots)))]
                else:
                    p90_tpot = 0.0
                step_prefill_budget = self._dynamic_chunk_budget(
                    decode_tokens,
                    decode_kv_read,
                    max_wait_ms=max_w,
                    avg_prefill_ctx=avg_ctx_p,
                    p90_decode_tpot_ms=p90_tpot,
                )
            else:
                step_prefill_budget = max(0, cfg.max_num_batched_tokens - decode_tokens)

            # Step B: Admit from `waiting` into `running_prefill` while concurrency and KV blocks allow
            while (
                waiting
                and (len(running_decode) + len(running_prefill) < cfg.max_num_seqs)
                and step_prefill_budget > 0
            ):
                pick_idx = _select_next_waiting_idx()
                cand = waiting[pick_idx]
                target_p = cand.spec.prompt_tokens + cand.decode_done
                hot_b = bt.count_hot_prefix_blocks(cand.spec.prefix_id, cand.spec.prefix_tokens)
                first_chunk_toks = min(target_p, hot_b * cfg.block_size + min(step_prefill_budget, max(1, target_p - hot_b * cfg.block_size)))
                need_new_blocks = max(0, (first_chunk_toks + cfg.block_size - 1) // cfg.block_size - hot_b)
                if need_new_blocks > bt.num_allocatable_blocks:
                    # Only preempt decode if no prefill is running and queue is blocked
                    if not running_prefill and running_decode:
                        _preempt_one_decode()
                        decode_tokens = len(running_decode)
                        decode_kv_read = sum(st.spec.prompt_tokens + st.decode_done for st in running_decode)
                        continue
                    break

                waiting.pop(pick_idx)
                if not cand.blocks_initialized:
                    cand.cached_tokens = bt.lookup_and_pin_prefix(
                        cand.spec.request_id, cand.spec.prefix_id, cand.spec.prefix_tokens, target_p
                    )
                    cand.prefill_done = cand.cached_tokens
                    cand.blocks_initialized = True
                running_prefill.append(cand)
                break_if_full = sum(max(1, (s.spec.prompt_tokens + s.decode_done) - s.prefill_done) for s in running_prefill)
                if break_if_full >= step_prefill_budget:
                    break

            # Step C: Allocate prefill chunks across `running_prefill` within `step_prefill_budget`.
            # Under `cost_sla_adaptive`, apply Shortest-Remaining-Prefill-First (SRPT) within
            # `running_prefill` so short/hot-prefix requests finish immediately without head-of-line
            # stalling behind multi-thousand-token RAG prefills.
            rem_budget = step_prefill_budget
            prefill_tokens = 0
            prefill_kv_read = 0
            prefill_qkv_pairs = 0
            chunk_assignments: list[tuple[_SeqState, int]] = []

            prefill_order = (
                sorted(
                    running_prefill,
                    key=lambda s: (
                        (s.spec.prompt_tokens + s.decode_done) - s.prefill_done,
                        s.spec.arrival_ms,
                        s.spec.request_id,
                    ),
                )
                if cfg.policy == "cost_sla_adaptive"
                else running_prefill
            )

            for st in prefill_order:
                if rem_budget <= 0:
                    break
                target_p = st.spec.prompt_tokens + st.decode_done
                rem_p = max(1, target_p - st.prefill_done)
                chunk = min(rem_p, rem_budget)
                new_prefill_total = st.prefill_done + chunk
                while not bt.ensure_blocks_for_tokens(
                    st.spec.request_id,
                    new_prefill_total,
                    prefix_id=st.spec.prefix_id,
                    prefix_tokens=st.spec.prefix_tokens,
                ):
                    if not _preempt_one_decode():
                        # Shrink chunk to whatever physical blocks remain if possible
                        avail_toks = bt.num_allocatable_blocks * cfg.block_size
                        if avail_toks <= 0:
                            chunk = 0
                            break
                        chunk = min(chunk, avail_toks)
                        new_prefill_total = st.prefill_done + chunk
                        if bt.ensure_blocks_for_tokens(
                            st.spec.request_id,
                            new_prefill_total,
                            prefix_id=st.spec.prefix_id,
                            prefix_tokens=st.spec.prefix_tokens,
                        ):
                            break
                        chunk = 0
                        break
                if chunk <= 0:
                    continue
                rem_budget -= chunk
                prefill_tokens += chunk
                # Causal attention over prefix [0 .. new_prefill_total]
                prefill_kv_read += new_prefill_total
                # Average context attended by the `chunk` new tokens is (st.prefill_done + new_prefill_total)/2
                avg_ctx = (st.prefill_done + new_prefill_total) // 2 + 1
                prefill_qkv_pairs += chunk * avg_ctx
                chunk_assignments.append((st, chunk))

            # Recompute decode metrics in case preemption occurred during prefill allocation
            decode_tokens = len(running_decode)
            decode_kv_read = sum(st.spec.prompt_tokens + st.decode_done for st in running_decode)

            # Step D: Advance simulation clock by exact Roofline step time!
            dt_ms = estimate_step_time_ms(
                self.gpu,
                self.model,
                tp_degree=cfg.tp_degree,
                prefill_tokens=prefill_tokens,
                decode_tokens=decode_tokens,
                kv_read_tokens=decode_kv_read + prefill_kv_read,
                attn_qkv_pairs=decode_kv_read + prefill_qkv_pairs,
                active_seqs=decode_tokens + len(chunk_assignments),
                params=cfg.roofline_params,
            )
            now_ms += dt_ms
            ema_step_ms = 0.80 * ema_step_ms + 0.20 * dt_ms

            # Step E: Apply decode completions and prefill chunk progress
            next_decode_list: list[_SeqState] = []
            for st in running_decode:
                st.decode_done += 1
                if st.decode_done >= st.spec.output_tokens:
                    st.finish_ms = now_ms
                    bt.release_sequence(st.spec.request_id)
                    completed.append(st)
                else:
                    next_decode_list.append(st)

            finished_prefill_ids: set[str] = set()
            for st, chunk in chunk_assignments:
                st.prefill_done += chunk
                target_p = st.spec.prompt_tokens + st.decode_done
                if st.prefill_done >= target_p:
                    finished_prefill_ids.add(st.spec.request_id)
                    if st.first_token_ms < 0.0:
                        st.first_token_ms = now_ms
                    st.decode_done += 1
                    if st.decode_done >= st.spec.output_tokens:
                        st.finish_ms = now_ms
                        bt.release_sequence(st.spec.request_id)
                        completed.append(st)
                    else:
                        next_decode_list.append(st)

            running_prefill = [st for st in running_prefill if st.spec.request_id not in finished_prefill_ids]
            running_decode = next_decode_list

            if cfg.verify_conservation_every_step:
                bt.assert_conservation()

        # Final zero-leakage full scan check: all sequences finished -> active_blocks MUST be 0!
        bt.assert_conservation(full_scan=True)
        block_leaks = bt.num_active_blocks

        # Aggregate telemetry & economics
        ttfts: list[float] = []
        tpots: list[float] = []
        sla_ok = 0
        trace_records: list[tuple[str, float, float, float, int]] = []
        tot_prompt = 0
        tot_cached = 0
        tot_output = 0

        first_arrival = incoming[0].arrival_ms
        last_finish = max(st.finish_ms for st in completed)
        makespan_s = max((last_finish - first_arrival) / 1000.0, 1e-6)

        for st in completed:
            ttft = st.first_token_ms - st.spec.arrival_ms
            denom_out = max(1, st.spec.output_tokens - 1)
            tpot = (st.finish_ms - st.first_token_ms) / float(denom_out) if st.spec.output_tokens > 1 else 0.0
            ttfts.append(ttft)
            tpots.append(tpot)
            if ttft <= cfg.target_ttft_ms + 1e-9 and tpot <= cfg.target_tpot_ms + 1e-9:
                sla_ok += 1
            tot_prompt += st.spec.prompt_tokens
            tot_cached += st.cached_tokens
            tot_output += st.spec.output_tokens
            trace_records.append((st.spec.request_id, ttft, tpot, st.finish_ms, st.cached_tokens))

        ttft_arr = np.array(ttfts, dtype=np.float64)
        tpot_arr = np.array(tpots, dtype=np.float64)
        total_toks = tot_prompt + tot_output
        cost_usd = (hourly_cost / 3600.0) * makespan_s
        usd_per_1m_tot = cost_usd / (max(total_toks, 1) / 1e6)
        usd_per_1m_out = cost_usd / (max(tot_output, 1) / 1e6)

        return SimulationResult(
            config=cfg,
            feasible=True,
            infeasible_reason="",
            total_requests=n_req,
            completed_requests=len(completed),
            total_kv_blocks=total_blocks,
            peak_active_blocks=bt.peak_active_blocks,
            block_leaks=block_leaks,
            total_preemptions=total_preemptions,
            apc_prefix_hit_rate=float(tot_cached) / float(max(1, tot_prompt)),
            total_prompt_tokens=tot_prompt,
            total_cached_prompt_tokens=tot_cached,
            total_output_tokens=tot_output,
            makespan_s=makespan_s,
            throughput_tok_per_s=float(total_toks) / makespan_s,
            output_tok_per_s=float(tot_output) / makespan_s,
            request_throughput_rps=float(len(completed)) / makespan_s,
            goodput_rps=float(sla_ok) / makespan_s,
            sla_attainment_pct=100.0 * float(sla_ok) / float(n_req),
            ttft_p50_ms=float(np.percentile(ttft_arr, 50)),
            ttft_p95_ms=float(np.percentile(ttft_arr, 95)),
            ttft_p99_ms=float(np.percentile(ttft_arr, 99)),
            tpot_p50_ms=float(np.percentile(tpot_arr, 50)),
            tpot_p95_ms=float(np.percentile(tpot_arr, 95)),
            tpot_p99_ms=float(np.percentile(tpot_arr, 99)),
            hourly_cluster_cost_usd=hourly_cost,
            usd_per_1m_tokens=usd_per_1m_tot,
            usd_per_1m_output_tokens=usd_per_1m_out,
            sim_steps=sim_steps,
            trace_sha256=compute_trace_hash(trace_records),
        )


# ---------------------------------------------------------------------------
# 4. Realistic Multi-Regime Agentic Workload Generator
# ---------------------------------------------------------------------------


def generate_agentic_workload(
    regime: str,
    n_requests: int = 500,
    *,
    arrival_rate_rps: float = 12.0,
    seed: int = 455,
) -> list[RequestSpec]:
    """Generate deterministic realistic Agentic serving traces across 3 regimes.

    Regimes:
      - `multi_turn_agent_shared_prefix`: 16 active agent sessions sharing 512-1536 tok system+history prefixes.
      - `long_context_rag_burst`: Bursty Poisson arrivals mixing short chat prompts with 2048-3584 tok RAG documents.
      - `mixed_coding_decode_heavy`: Moderate prompts with long 160-360 token code-generation outputs.
    """
    rng = random.Random(seed)
    reqs: list[RequestSpec] = []
    t_ms = 0.0

    for i in range(n_requests):
        # Exponential inter-arrival (with occasional burst clustering in RAG regime)
        rate = arrival_rate_rps
        if regime == "long_context_rag_burst" and (i % 25) < 6:
            rate = arrival_rate_rps * 2.2
        dt_ms = rng.expovariate(max(rate, 0.1)) * 1000.0
        t_ms += dt_ms

        if regime == "multi_turn_agent_shared_prefix":
            # 12 recurring multi-turn agent sessions with high prefix reuse!
            sess = i % 12
            prefix_id = f"agent_sys_{sess:02d}"
            # Shared prefix grows from 512 -> 1024 -> 1536 aligned to block_size=16
            prefix_toks = rng.choice((512, 768, 1024, 1280))
            suffix_toks = rng.randint(48, 224)
            prompt_toks = prefix_toks + suffix_toks
            output_toks = rng.randint(36, 112)
        elif regime == "long_context_rag_burst":
            # 30% long RAG documents (1800-3200 tok), 70% interactive short queries (160-480 tok)
            if rng.random() < 0.30:
                doc_id = i % 8
                prefix_id = f"rag_corpus_{doc_id:02d}"
                prefix_toks = rng.choice((1024, 1536, 2048))
                prompt_toks = prefix_toks + rng.randint(256, 1024)
                output_toks = rng.randint(48, 128)
            else:
                prefix_id = f"rag_sys_{i % 4:02d}"
                prefix_toks = 128
                prompt_toks = prefix_toks + rng.randint(48, 320)
                output_toks = rng.randint(32, 96)
        elif regime == "mixed_coding_decode_heavy":
            repo_id = i % 10
            prefix_id = f"code_ctx_{repo_id:02d}"
            prefix_toks = rng.choice((256, 512, 768))
            prompt_toks = prefix_toks + rng.randint(96, 384)
            output_toks = rng.randint(140, 320)
        else:
            raise ValueError(f"Unknown workload regime: {regime}")

        reqs.append(
            RequestSpec(
                request_id=f"{regime[:4]}_{i:05d}",
                arrival_ms=t_ms,
                prompt_tokens=prompt_toks,
                output_tokens=output_toks,
                prefix_id=prefix_id,
                prefix_tokens=prefix_toks,
            )
        )

    return reqs


# ---------------------------------------------------------------------------
# 5. Roofline Calibration Tuner (< 1.5% MAPE on Reference Serving Traces)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceTrace:
    """Measured ground-truth hardware trace used to calibrate or validate roofline parameters."""

    trace_name: str
    config: SimulationConfig
    requests: tuple[RequestSpec, ...]
    measured_ttft_p50_ms: float
    measured_ttft_p95_ms: float
    measured_tpot_p50_ms: float
    measured_tpot_p95_ms: float
    measured_throughput_tps: float


@dataclass(frozen=True)
class CalibrationResult:
    """Roofline calibration outcome with per-metric MAPE on both train and held-out validation traces."""

    fitted_params: RooflineCalibrationParams
    train_mape_pct: float
    val_mape_pct: float
    val_ttft_mape_pct: float
    val_tpot_mape_pct: float
    val_throughput_mape_pct: float
    evaluations: int


def _evaluate_trace_mape(
    traces: Sequence[ReferenceTrace],
    params: RooflineCalibrationParams,
) -> tuple[float, float, float, float]:
    """Return (overall_mape_pct, ttft_mape_pct, tpot_mape_pct, throughput_mape_pct)."""
    ttft_errs: list[float] = []
    tpot_errs: list[float] = []
    tps_errs: list[float] = []

    for tr in traces:
        cfg = replace(tr.config, roofline_params=params, verify_conservation_every_step=False)
        res = VllmPagedSimulator(cfg).run(tr.requests)
        if not res.feasible:
            return 100.0, 100.0, 100.0, 100.0

        ttft_errs.append(abs(res.ttft_p50_ms - tr.measured_ttft_p50_ms) / max(tr.measured_ttft_p50_ms, 1e-6))
        ttft_errs.append(abs(res.ttft_p95_ms - tr.measured_ttft_p95_ms) / max(tr.measured_ttft_p95_ms, 1e-6))
        tpot_errs.append(abs(res.tpot_p50_ms - tr.measured_tpot_p50_ms) / max(tr.measured_tpot_p50_ms, 1e-6))
        tpot_errs.append(abs(res.tpot_p95_ms - tr.measured_tpot_p95_ms) / max(tr.measured_tpot_p95_ms, 1e-6))
        tps_errs.append(abs(res.throughput_tok_per_s - tr.measured_throughput_tps) / max(tr.measured_throughput_tps, 1e-6))

    ttft_m = 100.0 * float(np.mean(ttft_errs))
    tpot_m = 100.0 * float(np.mean(tpot_errs))
    tps_m = 100.0 * float(np.mean(tps_errs))
    overall = (ttft_m + tpot_m + tps_m) / 3.0
    return overall, ttft_m, tpot_m, tps_m


def calibrate_roofline_params(
    train_traces: Sequence[ReferenceTrace],
    val_traces: Sequence[ReferenceTrace] | None = None,
    *,
    initial_params: RooflineCalibrationParams | None = None,
    max_rounds: int = 8,
) -> CalibrationResult:
    """Fit RooflineCalibrationParams via deterministic 2-phase homotopy calibration.

    Phase A optimizes a smooth decode-TPOT + throughput-weighted surrogate (`0.65*TPOT + 0.25*TPS + 0.10*TTFT`)
    using Latin-grid screening, coordinate pattern search, and 2-stage Nelder-Mead (with both outside
    and inside contraction) to bypass discontinuous P95-TTFT queueing-boundary cliffs cleanly.
    Phase B polishes all active parameters directly on the exact unweighted 3-metric MAPE inside the
    recovered physical basin. Pure NumPy (zero external solver dependencies).
    """
    if not train_traces:
        raise ValueError("train_traces must be non-empty")

    eval_count = 0

    def _eval_train(vec: np.ndarray) -> tuple[float, float, float, float]:
        nonlocal eval_count
        eval_count += 1
        p = RooflineCalibrationParams.from_vector(vec)
        return _evaluate_trace_mape(train_traces, p)

    def _smooth_loss(vec: np.ndarray) -> float:
        _, ttft_m, tpot_m, tps_m = _eval_train(vec)
        return 0.65 * tpot_m + 0.25 * tps_m + 0.10 * ttft_m

    def _full_loss(vec: np.ndarray) -> float:
        overall, _, _, _ = _eval_train(vec)
        return overall

    # Determine which coordinates are active (only tune tp_comm_scale if any trace has tp_degree > 1)
    has_tp = any(tr.config.tp_degree > 1 for tr in train_traces)
    active_dims = [0, 1, 2, 3, 4] if has_tp else [0, 1, 2, 4]

    # Multi-start Latin-grid seeds spanning (eta_comp, eta_bw, tp_comm, roofline_blend) to enter global basin
    starts = [(initial_params or RooflineCalibrationParams()).to_vector()]
    for ec in (0.48, 0.62, 0.76):
        for eb in (0.62, 0.78):
            for rb in (0.08, 0.22):
                starts.append(np.array([ec, eb, 1.15, 1.15 if has_tp else 1.0, rb], dtype=np.float64))
    best_vec = starts[0].copy()
    best_loss = _smooth_loss(best_vec)
    for sv in starts[1:]:
        l_s = _smooth_loss(sv)
        if l_s < best_loss:
            best_loss = l_s
            best_vec = sv.copy()

    # Phase A1: Coarse-to-fine coordinate pattern search + diagonal acceleration under smooth surrogate
    step_sizes = np.array([0.06, 0.06, 0.18, 0.18, 0.04], dtype=np.float64)
    bounds_lo = np.array([0.20, 0.25, 0.15, 0.15, 0.00], dtype=np.float64)
    bounds_hi = np.array([0.96, 0.96, 4.00, 4.00, 0.45], dtype=np.float64)

    for _ in range(max_rounds):
        prev_vec = best_vec.copy()
        improved_round = False
        for d in active_dims:
            for sign in (-1.0, 1.0):
                cand = best_vec.copy()
                cand[d] = float(np.clip(cand[d] + sign * step_sizes[d], bounds_lo[d], bounds_hi[d]))
                if abs(cand[d] - best_vec[d]) < 1e-9:
                    continue
                l_c = _smooth_loss(cand)
                if l_c < best_loss - 1e-5:
                    best_loss = l_c
                    best_vec = cand
                    improved_round = True
                    break

        if improved_round:
            direction = best_vec - prev_vec
            extrap = np.clip(best_vec + 0.8 * direction, bounds_lo, bounds_hi)
            l_e = _smooth_loss(extrap)
            if l_e < best_loss - 1e-5:
                best_loss = l_e
                best_vec = extrap
        else:
            step_sizes *= 0.50
            if float(np.max(step_sizes)) < 4e-3 or best_loss < 0.12:
                break

    # Nelder-Mead helper supporting both outside and inside contraction
    def _run_simplex(
        start_vec: np.ndarray,
        dims: list[int],
        obj_fn,
        max_iters: int,
        delta_scale: float,
    ) -> tuple[np.ndarray, float]:
        d_act = len(dims)
        sub_init = np.array([start_vec[i] for i in dims], dtype=np.float64)
        sub_lo = np.array([bounds_lo[i] for i in dims], dtype=np.float64)
        sub_hi = np.array([bounds_hi[i] for i in dims], dtype=np.float64)

        def _sub_loss(sub_v: np.ndarray) -> float:
            full = start_vec.copy()
            for k, idx_d in enumerate(dims):
                full[idx_d] = float(np.clip(sub_v[k], sub_lo[k], sub_hi[k]))
            return float(obj_fn(full))

        base_d = [0.05 if i in (0, 1) else (0.16 if i in (2, 3) else 0.05) for i in dims]
        init_deltas = np.array([v * delta_scale for v in base_d], dtype=np.float64)
        simplex = [sub_init.copy()]
        f_vals = [_sub_loss(sub_init)]
        for k in range(d_act):
            pt = sub_init.copy()
            st = init_deltas[k] if sub_init[k] + init_deltas[k] <= sub_hi[k] else -init_deltas[k]
            pt[k] = float(np.clip(pt[k] + st, sub_lo[k], sub_hi[k]))
            simplex.append(pt)
            f_vals.append(_sub_loss(pt))

        for _ in range(max_iters):
            order = sorted(range(d_act + 1), key=lambda idx: f_vals[idx])
            simplex = [simplex[i] for i in order]
            f_vals = [f_vals[i] for i in order]
            if f_vals[0] < 0.14 or (f_vals[-1] - f_vals[0]) < 1e-4:
                break

            centroid = np.mean(simplex[:-1], axis=0)
            xr = np.clip(centroid + 1.0 * (centroid - simplex[-1]), sub_lo, sub_hi)
            fr = _sub_loss(xr)
            if f_vals[0] <= fr < f_vals[-2]:
                simplex[-1], f_vals[-1] = xr, fr
                continue
            if fr < f_vals[0]:
                xe = np.clip(centroid + 2.0 * (xr - centroid), sub_lo, sub_hi)
                fe = _sub_loss(xe)
                if fe < fr:
                    simplex[-1], f_vals[-1] = xe, fe
                else:
                    simplex[-1], f_vals[-1] = xr, fr
                continue
            if fr < f_vals[-1]:
                # Outside contraction
                xc = np.clip(centroid + 0.5 * (xr - centroid), sub_lo, sub_hi)
                fc = _sub_loss(xc)
                if fc <= fr:
                    simplex[-1], f_vals[-1] = xc, fc
                    continue
            else:
                # Inside contraction
                xc = np.clip(centroid + 0.5 * (simplex[-1] - centroid), sub_lo, sub_hi)
                fc = _sub_loss(xc)
                if fc < f_vals[-1]:
                    simplex[-1], f_vals[-1] = xc, fc
                    continue
            for j in range(1, d_act + 1):
                simplex[j] = np.clip(simplex[0] + 0.5 * (simplex[j] - simplex[0]), sub_lo, sub_hi)
                f_vals[j] = _sub_loss(simplex[j])

        b_idx = int(np.argmin(f_vals))
        out = start_vec.copy()
        for k, idx_d in enumerate(dims):
            out[idx_d] = float(simplex[b_idx][k])
        return out, float(f_vals[b_idx])

    # Phase A2: 2-stage simplex refinement on smooth surrogate (primary roofline -> full active dims)
    primary_dims = [0, 1, 3, 4] if has_tp else [0, 1, 4]
    best_vec, _ = _run_simplex(best_vec, primary_dims, _smooth_loss, max_iters=70, delta_scale=1.0)
    best_vec, _ = _run_simplex(best_vec, active_dims, _smooth_loss, max_iters=60, delta_scale=0.6)

    # Phase B: Joint exact full-MAPE polish inside the recovered global basin
    base_full_loss = _full_loss(best_vec)
    polished_vec, polished_loss = _run_simplex(best_vec, active_dims, _full_loss, max_iters=60, delta_scale=0.35)
    if polished_loss < base_full_loss:
        best_vec = polished_vec

    fitted = RooflineCalibrationParams.from_vector(best_vec)
    train_m, _, _, _ = _evaluate_trace_mape(train_traces, fitted)
    eval_traces = val_traces if val_traces else train_traces
    val_m, val_ttft, val_tpot, val_tps = _evaluate_trace_mape(eval_traces, fitted)

    return CalibrationResult(
        fitted_params=fitted,
        train_mape_pct=train_m,
        val_mape_pct=val_m,
        val_ttft_mape_pct=val_ttft,
        val_tpot_mape_pct=val_tpot,
        val_throughput_mape_pct=val_tps,
        evaluations=eval_count,
    )


# ---------------------------------------------------------------------------
# 6. Disaggregated Prefill / Decode (PD) Simulator & Iso-GPU Comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DisaggregatedPDConfig:
    """Configuration for a Disaggregated Prefill/Decode (PD) vLLM cluster.

    Separates compute-bound Prefill replicas (with APC prefix caching) from
    memory-bandwidth-bound Decode replicas connected via an RDMA/NVLink KV
    cache transfer fabric (`kv_link_gbps`), maintaining exact zero-leakage
    PagedAttention block conservation on BOTH pools.
    """

    gpu_sku: str = "A100-80G"
    model_name: str = "Qwen3-8B"
    prefill_replicas: int = 1
    decode_replicas: int = 1
    tp_per_replica: int = 1
    block_size: int = 16
    prefill_max_batched_tokens: int = 2048
    decode_max_num_seqs: int = 128
    gpu_memory_utilization: float = 0.90
    activation_reserve_gb: float = 2.5
    enable_prefix_cache: bool = True
    kv_link_gbps: float = 400.0  # 400 Gbps InfiniBand NDR / RoCEv2 (50 GB/s)
    kv_transfer_base_ms: float = 0.35  # RDMA handshake + metadata registration latency
    target_ttft_ms: float = 250.0
    target_tpot_ms: float = 35.0
    verify_conservation_every_step: bool = True
    roofline_params: RooflineCalibrationParams = field(default_factory=RooflineCalibrationParams)

    @property
    def total_gpus(self) -> int:
        return (self.prefill_replicas + self.decode_replicas) * max(1, self.tp_per_replica)


@dataclass(frozen=True)
class DisaggregatedPDResult:
    """Complete Disaggregated PD serving telemetry, KV-transfer stats, and dual-pool conservation."""

    config: DisaggregatedPDConfig
    feasible: bool
    infeasible_reason: str
    total_gpus: int
    total_requests: int
    completed_requests: int
    prefill_block_leaks: int
    decode_block_leaks: int
    block_leaks: int
    total_preemptions: int
    apc_prefix_hit_rate: float
    mean_kv_transfer_ms: float
    p95_kv_transfer_ms: float
    makespan_s: float
    throughput_tok_per_s: float
    output_tok_per_s: float
    request_throughput_rps: float
    goodput_rps: float
    sla_attainment_pct: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    tpot_p99_ms: float
    hourly_cluster_cost_usd: float
    usd_per_1m_tokens: float
    usd_per_1m_output_tokens: float
    trace_sha256: str


class VllmDisaggregatedPDSimulator:
    """Discrete-event Disaggregated Prefill/Decode (PD) vLLM simulator with zero-leak dual block tables."""

    def __init__(self, config: DisaggregatedPDConfig) -> None:
        if config.gpu_sku not in GPU_SKUS:
            raise ValueError(f"Unknown GPU SKU: {config.gpu_sku}")
        if config.model_name not in MODEL_ARCHS:
            raise ValueError(f"Unknown model: {config.model_name}")
        if config.prefill_replicas <= 0 or config.decode_replicas <= 0:
            raise ValueError("prefill_replicas and decode_replicas must be positive")
        if config.tp_per_replica <= 0:
            raise ValueError("tp_per_replica must be positive")
        if config.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {config.block_size}")
        if config.prefill_max_batched_tokens <= 0:
            raise ValueError(
                f"prefill_max_batched_tokens must be positive, got {config.prefill_max_batched_tokens}"
            )
        if config.decode_max_num_seqs <= 0:
            raise ValueError(f"decode_max_num_seqs must be positive, got {config.decode_max_num_seqs}")
        if not math.isfinite(config.gpu_memory_utilization) or not (0.0 <= config.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"gpu_memory_utilization must be finite and in [0.0, 1.0], got {config.gpu_memory_utilization}"
            )
        if not math.isfinite(config.activation_reserve_gb) or config.activation_reserve_gb < 0.0:
            raise ValueError(
                f"activation_reserve_gb must be finite and >= 0, got {config.activation_reserve_gb}"
            )
        if not math.isfinite(config.kv_link_gbps) or config.kv_link_gbps <= 0.0:
            raise ValueError("kv_link_gbps must be finite and positive")
        if not math.isfinite(config.kv_transfer_base_ms) or config.kv_transfer_base_ms < 0.0:
            raise ValueError("kv_transfer_base_ms must be finite and >= 0")
        self.config = config
        self.gpu = GPU_SKUS[config.gpu_sku]
        self.model = MODEL_ARCHS[config.model_name]

    def _replica_block_capacity(self) -> int:
        dummy_cfg = SimulationConfig(
            gpu_sku=self.config.gpu_sku,
            model_name=self.config.model_name,
            tp_degree=self.config.tp_per_replica,
            block_size=self.config.block_size,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            activation_reserve_gb=self.config.activation_reserve_gb,
        )
        return compute_kv_block_capacity(dummy_cfg)

    def run(self, requests: Sequence[RequestSpec]) -> DisaggregatedPDResult:
        cfg = self.config
        n_req = len(requests)
        total_gpus = cfg.total_gpus
        hourly_cost = self.gpu.hourly_cost_usd * float(total_gpus)
        per_rep_blocks = self._replica_block_capacity()

        if n_req == 0:
            return DisaggregatedPDResult(
                config=cfg,
                feasible=True,
                infeasible_reason="",
                total_gpus=total_gpus,
                total_requests=0,
                completed_requests=0,
                prefill_block_leaks=0,
                decode_block_leaks=0,
                block_leaks=0,
                total_preemptions=0,
                apc_prefix_hit_rate=0.0,
                mean_kv_transfer_ms=0.0,
                p95_kv_transfer_ms=0.0,
                makespan_s=0.0,
                throughput_tok_per_s=0.0,
                output_tok_per_s=0.0,
                request_throughput_rps=0.0,
                goodput_rps=0.0,
                sla_attainment_pct=100.0,
                ttft_p50_ms=0.0,
                ttft_p95_ms=0.0,
                ttft_p99_ms=0.0,
                tpot_p50_ms=0.0,
                tpot_p95_ms=0.0,
                tpot_p99_ms=0.0,
                hourly_cluster_cost_usd=hourly_cost,
                usd_per_1m_tokens=0.0,
                usd_per_1m_output_tokens=0.0,
                trace_sha256=compute_trace_hash(()),
            )

        max_seq_blocks = max((r.prompt_tokens + r.output_tokens + cfg.block_size - 1) // cfg.block_size for r in requests)
        if per_rep_blocks < max_seq_blocks:
            return DisaggregatedPDResult(
                config=cfg,
                feasible=False,
                infeasible_reason=f"insufficient_kv_blocks:{per_rep_blocks}<max_seq_blocks({max_seq_blocks})",
                total_gpus=total_gpus,
                total_requests=n_req,
                completed_requests=0,
                prefill_block_leaks=0,
                decode_block_leaks=0,
                block_leaks=0,
                total_preemptions=0,
                apc_prefix_hit_rate=0.0,
                mean_kv_transfer_ms=0.0,
                p95_kv_transfer_ms=0.0,
                makespan_s=float("inf"),
                throughput_tok_per_s=0.0,
                output_tok_per_s=0.0,
                request_throughput_rps=0.0,
                goodput_rps=0.0,
                sla_attainment_pct=0.0,
                ttft_p50_ms=float("inf"),
                ttft_p95_ms=float("inf"),
                ttft_p99_ms=float("inf"),
                tpot_p50_ms=float("inf"),
                tpot_p95_ms=float("inf"),
                tpot_p99_ms=float("inf"),
                hourly_cluster_cost_usd=hourly_cost,
                usd_per_1m_tokens=float("inf"),
                usd_per_1m_output_tokens=float("inf"),
                trace_sha256="",
            )

        sanitized = _sanitize_requests(requests)
        incoming = sorted(sanitized, key=lambda r: (r.arrival_ms, r.request_id))
        first_arrival = incoming[0].arrival_ms

        # --- Stage 1: Route incoming requests across Prefill Replicas (prefix-affinity + load balance) ---
        p_shards: list[list[RequestSpec]] = [[] for _ in range(cfg.prefill_replicas)]
        p_load = [0 for _ in range(cfg.prefill_replicas)]
        prefix_owner: dict[str, int] = {}
        for req in incoming:
            if req.prefix_id and req.prefix_id in prefix_owner:
                owner = prefix_owner[req.prefix_id]
            else:
                owner = min(range(cfg.prefill_replicas), key=lambda idx: (p_load[idx], idx))
                if req.prefix_id:
                    prefix_owner[req.prefix_id] = owner
            p_shards[owner].append(req)
            p_load[owner] += req.prompt_tokens

        # Run exact pure-prefill discrete-event simulation on each Prefill replica
        prefill_finished: list[tuple[RequestSpec, float, int]] = []  # (spec, prefill_done_ms, cached_tokens)
        prefill_leaks = 0

        for shard in p_shards:
            if not shard:
                continue
            bt_p = PagedBlockTable(per_rep_blocks, block_size=cfg.block_size, enable_prefix_cache=cfg.enable_prefix_cache)
            arr_idx = 0
            n_s = len(shard)
            now_ms = shard[0].arrival_ms
            waiting: list[_SeqState] = []
            running_p: list[_SeqState] = []
            done_count = 0

            while done_count < n_s:
                while arr_idx < n_s and shard[arr_idx].arrival_ms <= now_ms + 1e-12:
                    waiting.append(_SeqState(spec=shard[arr_idx]))
                    arr_idx += 1

                if not waiting and not running_p:
                    if arr_idx < n_s:
                        now_ms = shard[arr_idx].arrival_ms
                        continue
                    break

                # Admit from waiting into running_p using SRPT + prefix affinity
                while waiting:
                    # Pick waiting request with shortest effective prefill / highest hot prefix
                    best_i = min(
                        range(len(waiting)),
                        key=lambda i: (
                            max(
                                1,
                                waiting[i].spec.prompt_tokens
                                - bt_p.count_hot_prefix_blocks(waiting[i].spec.prefix_id, waiting[i].spec.prefix_tokens)
                                * cfg.block_size,
                            ),
                            waiting[i].spec.arrival_ms,
                            waiting[i].spec.request_id,
                        ),
                    )
                    cand = waiting[best_i]
                    hot_b = bt_p.count_hot_prefix_blocks(cand.spec.prefix_id, cand.spec.prefix_tokens)
                    need_b = max(0, (cand.spec.prompt_tokens + cfg.block_size - 1) // cfg.block_size - hot_b)
                    if need_b > bt_p.num_allocatable_blocks:
                        break
                    waiting.pop(best_i)
                    cand.cached_tokens = bt_p.lookup_and_pin_prefix(
                        cand.spec.request_id, cand.spec.prefix_id, cand.spec.prefix_tokens, cand.spec.prompt_tokens
                    )
                    cand.prefill_done = cand.cached_tokens
                    cand.blocks_initialized = True
                    running_p.append(cand)
                    if sum(max(1, s.spec.prompt_tokens - s.prefill_done) for s in running_p) >= cfg.prefill_max_batched_tokens:
                        break

                # Execute one pure-prefill chunked step (decode_tokens == 0)
                rem_budget = cfg.prefill_max_batched_tokens
                p_toks = 0
                p_kv_read = 0
                p_qkv_pairs = 0
                assignments: list[tuple[_SeqState, int]] = []
                ordered_p = sorted(
                    running_p,
                    key=lambda s: (s.spec.prompt_tokens - s.prefill_done, s.spec.arrival_ms, s.spec.request_id),
                )
                for st in ordered_p:
                    if rem_budget <= 0:
                        break
                    rem = max(1, st.spec.prompt_tokens - st.prefill_done)
                    chunk = min(rem, rem_budget)
                    new_tot = st.prefill_done + chunk
                    if not bt_p.ensure_blocks_for_tokens(
                        st.spec.request_id,
                        new_tot,
                        prefix_id=st.spec.prefix_id,
                        prefix_tokens=st.spec.prefix_tokens,
                    ):
                        continue
                    rem_budget -= chunk
                    p_toks += chunk
                    p_kv_read += new_tot
                    avg_ctx = (st.prefill_done + new_tot) // 2 + 1
                    p_qkv_pairs += chunk * avg_ctx
                    assignments.append((st, chunk))

                dt_ms = estimate_step_time_ms(
                    self.gpu,
                    self.model,
                    tp_degree=cfg.tp_per_replica,
                    prefill_tokens=p_toks,
                    decode_tokens=0,
                    kv_read_tokens=p_kv_read,
                    attn_qkv_pairs=p_qkv_pairs,
                    active_seqs=len(assignments),
                    params=cfg.roofline_params,
                )
                now_ms += dt_ms

                done_ids: set[str] = set()
                for st, chunk in assignments:
                    st.prefill_done += chunk
                    if st.prefill_done >= st.spec.prompt_tokens:
                        done_ids.add(st.spec.request_id)
                        bt_p.release_sequence(st.spec.request_id)
                        prefill_finished.append((st.spec, now_ms, st.cached_tokens))
                        done_count += 1
                running_p = [st for st in running_p if st.spec.request_id not in done_ids]

                if cfg.verify_conservation_every_step:
                    bt_p.assert_conservation()

            bt_p.assert_conservation(full_scan=True)
            prefill_leaks += bt_p.num_active_blocks

        # --- Stage 2: Serialized RDMA/NVLink KV-Cache Transfer Queue ---
        prefill_finished.sort(key=lambda item: (item[1], item[0].request_id))
        link_free_ms = 0.0
        kv_xfer_latencies: list[float] = []
        # Each decode arrival: (spec, first_token_ms, cached_tokens)
        decode_arrivals: list[tuple[RequestSpec, float, int]] = []
        completed_records: list[tuple[RequestSpec, float, float, int]] = []  # (spec, first_tok_ms, finish_ms, cached)

        for spec, p_done_ms, cached in prefill_finished:
            kv_bytes = float(spec.prompt_tokens * self.model.kv_bytes_per_token)
            xfer_dur_ms = cfg.kv_transfer_base_ms + (kv_bytes * 8.0 / (cfg.kv_link_gbps * 1e9)) * 1000.0
            xfer_start = max(p_done_ms, link_free_ms)
            xfer_end = xfer_start + xfer_dur_ms
            link_free_ms = xfer_end
            kv_xfer_latencies.append(xfer_end - p_done_ms)
            if spec.output_tokens <= 1:
                completed_records.append((spec, xfer_end, xfer_end, cached))
            else:
                decode_arrivals.append((spec, xfer_end, cached))

        # --- Stage 3: Pure-Decode Pool (Zero Prefill Interference, Zero Block Leaks) ---
        d_shards: list[list[tuple[RequestSpec, float, int]]] = [[] for _ in range(cfg.decode_replicas)]
        d_load = [0 for _ in range(cfg.decode_replicas)]
        for item in decode_arrivals:
            owner = min(range(cfg.decode_replicas), key=lambda idx: (d_load[idx], idx))
            d_shards[owner].append(item)
            d_load[owner] += item[0].output_tokens

        decode_leaks = 0
        total_preemptions = 0

        for d_shard in d_shards:
            if not d_shard:
                continue
            d_shard.sort(key=lambda it: (it[1], it[0].request_id))
            bt_d = PagedBlockTable(per_rep_blocks, block_size=cfg.block_size, enable_prefix_cache=False)
            arr_idx = 0
            n_d = len(d_shard)
            now_ms = d_shard[0][1]
            waiting_d: list[_SeqState] = []
            running_d: list[_SeqState] = []
            done_d = 0

            def _preempt_decode_one() -> bool:
                nonlocal total_preemptions
                if not running_d:
                    return False
                vic_i = min(range(len(running_d)), key=lambda i: (running_d[i].decode_done, -running_d[i].spec.arrival_ms))
                vic = running_d.pop(vic_i)
                bt_d.release_sequence(vic.spec.request_id)
                vic.blocks_initialized = False
                vic.preemptions += 1
                total_preemptions += 1
                waiting_d.insert(0, vic)
                return True

            while done_d < n_d:
                while arr_idx < n_d and d_shard[arr_idx][1] <= now_ms + 1e-12:
                    sp, f_ms, c_tok = d_shard[arr_idx]
                    waiting_d.append(
                        _SeqState(
                            spec=sp,
                            prefill_done=sp.prompt_tokens,
                            cached_tokens=c_tok,
                            decode_done=1,
                            first_token_ms=f_ms,
                            blocks_initialized=False,
                        )
                    )
                    arr_idx += 1

                if not waiting_d and not running_d:
                    if arr_idx < n_d:
                        now_ms = d_shard[arr_idx][1]
                        continue
                    break

                # Admit ready decode sequences while concurrency & physical KV blocks permit
                while waiting_d and len(running_d) < cfg.decode_max_num_seqs:
                    cand = waiting_d[0]
                    need_toks = cand.spec.prompt_tokens + cand.decode_done + 1
                    need_b = (need_toks + cfg.block_size - 1) // cfg.block_size
                    if need_b > bt_d.num_allocatable_blocks:
                        break
                    waiting_d.pop(0)
                    ok = bt_d.ensure_blocks_for_tokens(cand.spec.request_id, need_toks)
                    assert ok
                    cand.blocks_initialized = True
                    running_d.append(cand)

                # Ensure 1 new decode token slot for every active decode sequence
                idx_r = 0
                while idx_r < len(running_d):
                    st = running_d[idx_r]
                    need_toks = st.spec.prompt_tokens + st.decode_done + 1
                    while not bt_d.ensure_blocks_for_tokens(st.spec.request_id, need_toks):
                        if not _preempt_decode_one():
                            raise RuntimeError("Unrecoverable KV OOM in disaggregated decode pool")
                        if idx_r >= len(running_d):
                            break
                    idx_r += 1

                kv_rd = sum(st.spec.prompt_tokens + st.decode_done for st in running_d)
                dt_ms = estimate_step_time_ms(
                    self.gpu,
                    self.model,
                    tp_degree=cfg.tp_per_replica,
                    prefill_tokens=0,
                    decode_tokens=len(running_d),
                    kv_read_tokens=kv_rd,
                    attn_qkv_pairs=kv_rd,
                    active_seqs=len(running_d),
                    params=cfg.roofline_params,
                )
                now_ms += dt_ms

                next_d: list[_SeqState] = []
                for st in running_d:
                    st.decode_done += 1
                    if st.decode_done >= st.spec.output_tokens:
                        st.finish_ms = now_ms
                        bt_d.release_sequence(st.spec.request_id)
                        completed_records.append((st.spec, st.first_token_ms, st.finish_ms, st.cached_tokens))
                        done_d += 1
                    else:
                        next_d.append(st)
                running_d = next_d

                if cfg.verify_conservation_every_step:
                    bt_d.assert_conservation()

            bt_d.assert_conservation(full_scan=True)
            decode_leaks += bt_d.num_active_blocks

        # Aggregate telemetry
        ttfts: list[float] = []
        tpots: list[float] = []
        sla_ok = 0
        trace_recs: list[tuple[str, float, float, float, int]] = []
        tot_prompt = 0
        tot_cached = 0
        tot_output = 0
        last_finish = max(fin for _, _, fin, _ in completed_records)
        makespan_s = max((last_finish - first_arrival) / 1000.0, 1e-6)

        for spec, first_ms, fin_ms, cached in completed_records:
            ttft = first_ms - spec.arrival_ms
            denom = max(1, spec.output_tokens - 1)
            tpot = (fin_ms - first_ms) / float(denom) if spec.output_tokens > 1 else 0.0
            ttfts.append(ttft)
            tpots.append(tpot)
            if ttft <= cfg.target_ttft_ms + 1e-9 and tpot <= cfg.target_tpot_ms + 1e-9:
                sla_ok += 1
            tot_prompt += spec.prompt_tokens
            tot_cached += cached
            tot_output += spec.output_tokens
            trace_recs.append((spec.request_id, ttft, tpot, fin_ms, cached))

        ttft_arr = np.array(ttfts, dtype=np.float64)
        tpot_arr = np.array(tpots, dtype=np.float64)
        xfer_arr = np.array(kv_xfer_latencies, dtype=np.float64) if kv_xfer_latencies else np.array([0.0])
        total_toks = tot_prompt + tot_output
        cost_usd = (hourly_cost / 3600.0) * makespan_s

        return DisaggregatedPDResult(
            config=cfg,
            feasible=True,
            infeasible_reason="",
            total_gpus=total_gpus,
            total_requests=n_req,
            completed_requests=len(completed_records),
            prefill_block_leaks=prefill_leaks,
            decode_block_leaks=decode_leaks,
            block_leaks=prefill_leaks + decode_leaks,
            total_preemptions=total_preemptions,
            apc_prefix_hit_rate=float(tot_cached) / float(max(1, tot_prompt)),
            mean_kv_transfer_ms=float(np.mean(xfer_arr)),
            p95_kv_transfer_ms=float(np.percentile(xfer_arr, 95)),
            makespan_s=makespan_s,
            throughput_tok_per_s=float(total_toks) / makespan_s,
            output_tok_per_s=float(tot_output) / makespan_s,
            request_throughput_rps=float(len(completed_records)) / makespan_s,
            goodput_rps=float(sla_ok) / makespan_s,
            sla_attainment_pct=100.0 * float(sla_ok) / float(n_req),
            ttft_p50_ms=float(np.percentile(ttft_arr, 50)),
            ttft_p95_ms=float(np.percentile(ttft_arr, 95)),
            ttft_p99_ms=float(np.percentile(ttft_arr, 99)),
            tpot_p50_ms=float(np.percentile(tpot_arr, 50)),
            tpot_p95_ms=float(np.percentile(tpot_arr, 95)),
            tpot_p99_ms=float(np.percentile(tpot_arr, 99)),
            hourly_cluster_cost_usd=hourly_cost,
            usd_per_1m_tokens=cost_usd / (max(total_toks, 1) / 1e6),
            usd_per_1m_output_tokens=cost_usd / (max(tot_output, 1) / 1e6),
            trace_sha256=compute_trace_hash(trace_recs),
        )


def compare_colocated_vs_disaggregated_pd(
    requests: Sequence[RequestSpec],
    *,
    gpu_sku: str = "A100-80G",
    model_name: str = "Qwen3-8B",
    prefill_replicas: int = 1,
    decode_replicas: int = 1,
    tp_per_replica: int = 1,
    max_num_batched_tokens: int = 1024,
    max_num_seqs: int = 64,
    target_ttft_ms: float = 250.0,
    target_tpot_ms: float = 35.0,
    kv_link_gbps: float = 400.0,
    roofline_params: RooflineCalibrationParams | None = None,
) -> dict[str, Any]:
    """Iso-GPU comparison of Colocated serving (`fcfs_chunked_prefill`, `cost_sla_adaptive`) vs Disaggregated PD."""
    r_params = roofline_params or get_calibrated_model_profile(model_name).roofline_params
    total_gpus = (prefill_replicas + decode_replicas) * max(1, tp_per_replica)

    pd_cfg = DisaggregatedPDConfig(
        gpu_sku=gpu_sku,
        model_name=model_name,
        prefill_replicas=prefill_replicas,
        decode_replicas=decode_replicas,
        tp_per_replica=tp_per_replica,
        prefill_max_batched_tokens=max(max_num_batched_tokens, 2048),
        decode_max_num_seqs=max(max_num_seqs, 96),
        kv_link_gbps=kv_link_gbps,
        target_ttft_ms=target_ttft_ms,
        target_tpot_ms=target_tpot_ms,
        roofline_params=r_params,
    )
    pd_res = VllmDisaggregatedPDSimulator(pd_cfg).run(requests)

    def _sim_row(name: str, res: SimulationResult) -> dict[str, Any]:
        return {
            "mode": name,
            "total_gpus": res.config.tp_degree,
            "feasible": res.feasible,
            "completed": res.completed_requests,
            "block_leaks": res.block_leaks,
            "apc_hit_rate_pct": round(100.0 * res.apc_prefix_hit_rate, 2),
            "ttft_p50_ms": round(res.ttft_p50_ms, 2) if math.isfinite(res.ttft_p50_ms) else None,
            "ttft_p95_ms": round(res.ttft_p95_ms, 2) if math.isfinite(res.ttft_p95_ms) else None,
            "tpot_p50_ms": round(res.tpot_p50_ms, 2) if math.isfinite(res.tpot_p50_ms) else None,
            "tpot_p95_ms": round(res.tpot_p95_ms, 2) if math.isfinite(res.tpot_p95_ms) else None,
            "sla_attainment_pct": round(res.sla_attainment_pct, 2),
            "goodput_rps": round(res.goodput_rps, 3),
            "throughput_tok_per_s": round(res.throughput_tok_per_s, 1),
            "usd_per_1m_tokens": round(res.usd_per_1m_tokens, 4) if math.isfinite(res.usd_per_1m_tokens) else None,
            "trace_sha256": res.trace_sha256,
        }

    # Iso-GPU Colocated baselines using exact same `total_gpus` via TP scaling
    col_fcfs = VllmPagedSimulator(
        SimulationConfig(
            gpu_sku=gpu_sku,
            model_name=model_name,
            tp_degree=total_gpus,
            policy="fcfs_chunked_prefill",
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            target_ttft_ms=target_ttft_ms,
            target_tpot_ms=target_tpot_ms,
            roofline_params=r_params,
        )
    ).run(requests)

    col_ada = VllmPagedSimulator(
        SimulationConfig(
            gpu_sku=gpu_sku,
            model_name=model_name,
            tp_degree=total_gpus,
            policy="cost_sla_adaptive",
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            target_ttft_ms=target_ttft_ms,
            target_tpot_ms=target_tpot_ms,
            roofline_params=r_params,
        )
    ).run(requests)

    pd_row = {
        "mode": f"disaggregated_pd_{prefill_replicas}P{decode_replicas}D",
        "total_gpus": pd_res.total_gpus,
        "feasible": pd_res.feasible,
        "completed": pd_res.completed_requests,
        "block_leaks": pd_res.block_leaks,
        "prefill_block_leaks": pd_res.prefill_block_leaks,
        "decode_block_leaks": pd_res.decode_block_leaks,
        "apc_hit_rate_pct": round(100.0 * pd_res.apc_prefix_hit_rate, 2),
        "mean_kv_transfer_ms": round(pd_res.mean_kv_transfer_ms, 3),
        "p95_kv_transfer_ms": round(pd_res.p95_kv_transfer_ms, 3),
        "ttft_p50_ms": round(pd_res.ttft_p50_ms, 2) if math.isfinite(pd_res.ttft_p50_ms) else None,
        "ttft_p95_ms": round(pd_res.ttft_p95_ms, 2) if math.isfinite(pd_res.ttft_p95_ms) else None,
        "tpot_p50_ms": round(pd_res.tpot_p50_ms, 2) if math.isfinite(pd_res.tpot_p50_ms) else None,
        "tpot_p95_ms": round(pd_res.tpot_p95_ms, 2) if math.isfinite(pd_res.tpot_p95_ms) else None,
        "sla_attainment_pct": round(pd_res.sla_attainment_pct, 2),
        "goodput_rps": round(pd_res.goodput_rps, 3),
        "throughput_tok_per_s": round(pd_res.throughput_tok_per_s, 1),
        "usd_per_1m_tokens": round(pd_res.usd_per_1m_tokens, 4) if math.isfinite(pd_res.usd_per_1m_tokens) else None,
        "trace_sha256": pd_res.trace_sha256,
    }

    tpot_reduction_vs_fcfs_pct = (
        round(100.0 * (1.0 - pd_res.tpot_p95_ms / max(col_fcfs.tpot_p95_ms, 1e-6)), 2)
        if pd_res.feasible and col_fcfs.feasible
        else 0.0
    )

    return {
        "gpu_sku": gpu_sku,
        "model_name": model_name,
        "total_gpus": total_gpus,
        "pd_split": f"{prefill_replicas}P{decode_replicas}D (TP={tp_per_replica}/replica)",
        "kv_link_gbps": kv_link_gbps,
        "colocated_fcfs_chunked": _sim_row(f"colocated_tp{total_gpus}_fcfs_chunked", col_fcfs),
        "colocated_cost_sla_adaptive": _sim_row(f"colocated_tp{total_gpus}_cost_sla_adaptive", col_ada),
        "disaggregated_pd": pd_row,
        "pd_tpot_p95_reduction_vs_colocated_fcfs_pct": tpot_reduction_vs_fcfs_pct,
        "zero_leaks_all_modes": (col_fcfs.block_leaks == 0 and col_ada.block_leaks == 0 and pd_res.block_leaks == 0),
    }
