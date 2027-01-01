"""Multi-SKU GPU Serving Cost ($/1M Tokens) vs Goodput Pareto Optimizer (MS-455 Track 3.5).

Sweeps (GPU SKU, TP degree, max_num_batched_tokens, max_num_seqs, prefix_cache_on, policy)
under strict SLA gates (P95 TTFT <= 250 ms, P95 TPOT <= 35 ms, 0 KV block leaks) to extract
the exact non-dominated 2D Pareto frontier of $/1M tokens vs Goodput (req/s).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .vllm_paged_simulator import (
    GPU_SKUS,
    RequestSpec,
    RooflineCalibrationParams,
    SimulationConfig,
    VllmPagedSimulator,
    compute_kv_block_capacity,
)


@dataclass(frozen=True)
class ParetoPoint:
    """Single evaluated serving deployment configuration with SLA and cost telemetry."""

    gpu_sku: str
    tp_degree: int
    policy: str
    max_num_batched_tokens: int
    max_num_seqs: int
    enable_prefix_cache: bool
    hourly_cost_usd: float
    usd_per_1m_tokens: float
    usd_per_1m_output_tokens: float
    goodput_rps: float
    throughput_tok_per_s: float
    ttft_p95_ms: float
    tpot_p95_ms: float
    sla_attainment_pct: float
    apc_prefix_hit_rate: float
    sla_compliant: bool
    block_leaks: int


@dataclass(frozen=True)
class ParetoOptimizationReport:
    """Complete multi-SKU GPU serving Pareto sweep outcome."""

    model_name: str
    sla_max_p95_ttft_ms: float
    sla_max_p95_tpot_ms: float
    total_configs_evaluated: int
    sla_compliant_count: int
    pareto_frontier: tuple[ParetoPoint, ...]
    cheapest_sla_point: ParetoPoint | None
    highest_goodput_sla_point: ParetoPoint | None
    naive_baseline_point: ParetoPoint
    cost_savings_vs_naive_pct: float
    goodput_gain_vs_naive_pct: float
    all_points: tuple[ParetoPoint, ...] = field(default_factory=tuple)


def extract_pareto_frontier(points: Sequence[ParetoPoint]) -> tuple[ParetoPoint, ...]:
    """Extract exact non-dominated 2D Pareto frontier: minimize `usd_per_1m_tokens`, maximize `goodput_rps`."""
    compliant = [p for p in points if p.sla_compliant and p.block_leaks == 0 and p.goodput_rps > 0.0]
    if not compliant:
        return ()
    # Sort by cost ascending, then goodput descending
    ordered = sorted(compliant, key=lambda p: (round(p.usd_per_1m_tokens, 8), -round(p.goodput_rps, 8), p.gpu_sku, p.tp_degree))
    frontier: list[ParetoPoint] = []
    best_goodput = -1.0
    for pt in ordered:
        if pt.goodput_rps > best_goodput + 1e-9:
            frontier.append(pt)
            best_goodput = pt.goodput_rps
    return tuple(frontier)


def _evaluate_single_config(
    requests: Sequence[RequestSpec],
    cfg: SimulationConfig,
    *,
    max_p95_ttft_ms: float,
    max_p95_tpot_ms: float,
) -> ParetoPoint | None:
    if compute_kv_block_capacity(cfg) <= 0:
        return None
    res = VllmPagedSimulator(cfg).run(requests)
    if not res.feasible:
        return None
    sla_ok = (
        res.block_leaks == 0
        and res.completed_requests == res.total_requests
        and res.ttft_p95_ms <= max_p95_ttft_ms + 1e-9
        and res.tpot_p95_ms <= max_p95_tpot_ms + 1e-9
    )
    return ParetoPoint(
        gpu_sku=cfg.gpu_sku,
        tp_degree=cfg.tp_degree,
        policy=cfg.policy,
        max_num_batched_tokens=cfg.max_num_batched_tokens,
        max_num_seqs=cfg.max_num_seqs,
        enable_prefix_cache=cfg.resolved_prefix_cache(),
        hourly_cost_usd=res.hourly_cluster_cost_usd,
        usd_per_1m_tokens=res.usd_per_1m_tokens,
        usd_per_1m_output_tokens=res.usd_per_1m_output_tokens,
        goodput_rps=res.goodput_rps,
        throughput_tok_per_s=res.throughput_tok_per_s,
        ttft_p95_ms=res.ttft_p95_ms,
        tpot_p95_ms=res.tpot_p95_ms,
        sla_attainment_pct=res.sla_attainment_pct,
        apc_prefix_hit_rate=res.apc_prefix_hit_rate,
        sla_compliant=sla_ok,
        block_leaks=res.block_leaks,
    )


def optimize_serving_pareto(
    requests: Sequence[RequestSpec],
    *,
    model_name: str = "Llama-3.1-8B-FP16",
    gpu_skus: Sequence[str] = tuple(GPU_SKUS.keys()),
    tp_degrees: Sequence[int] = (1, 2, 4),
    batched_token_grid: Sequence[int] = (512, 1024, 2048),
    max_seqs_grid: Sequence[int] = (32, 64, 128),
    prefix_cache_grid: Sequence[bool] = (False, True),
    policies: Sequence[str] = ("fcfs_chunked_prefill", "apc_prefix_aware", "cost_sla_adaptive"),
    max_p95_ttft_ms: float = 250.0,
    max_p95_tpot_ms: float = 35.0,
    roofline_params: RooflineCalibrationParams | None = None,
    naive_baseline_sku: str = "H100-80G",
    naive_baseline_tp: int = 1,
) -> ParetoOptimizationReport:
    """Sweep GPU SKU, TP degree, chunk budget, concurrency, and APC settings under strict SLA gates."""
    r_params = roofline_params or RooflineCalibrationParams()

    # 1. Evaluate realistic naive default baseline (classic unchunked vLLM v0 without APC on flagship H100/A100)
    naive_cfg = SimulationConfig(
        gpu_sku=naive_baseline_sku,
        model_name=model_name,
        tp_degree=naive_baseline_tp,
        policy="fcfs_no_chunk",
        max_num_batched_tokens=2048,
        max_num_seqs=64,
        enable_prefix_cache=False,
        target_ttft_ms=max_p95_ttft_ms,
        target_tpot_ms=max_p95_tpot_ms,
        verify_conservation_every_step=False,
        roofline_params=r_params,
    )
    naive_pt = _evaluate_single_config(
        requests, naive_cfg, max_p95_ttft_ms=max_p95_ttft_ms, max_p95_tpot_ms=max_p95_tpot_ms
    )
    if naive_pt is None:
        # Fall back to TP=2 if model doesn't fit in 1 GPU
        naive_cfg = SimulationConfig(
            gpu_sku=naive_baseline_sku,
            model_name=model_name,
            tp_degree=max(2, naive_baseline_tp),
            policy="fcfs_no_chunk",
            max_num_batched_tokens=2048,
            max_num_seqs=64,
            enable_prefix_cache=False,
            target_ttft_ms=max_p95_ttft_ms,
            target_tpot_ms=max_p95_tpot_ms,
            verify_conservation_every_step=False,
            roofline_params=r_params,
        )
        naive_pt = _evaluate_single_config(
            requests, naive_cfg, max_p95_ttft_ms=max_p95_ttft_ms, max_p95_tpot_ms=max_p95_tpot_ms
        )
    assert naive_pt is not None

    # 2. Sweep full grid (pruning redundant policy x prefix_cache duplicates)
    evaluated: list[ParetoPoint] = [naive_pt]
    seen_cfgs: set[tuple[str, int, str, int, int, bool]] = {
        (naive_pt.gpu_sku, naive_pt.tp_degree, naive_pt.policy, naive_pt.max_num_batched_tokens, naive_pt.max_num_seqs, naive_pt.enable_prefix_cache)
    }

    for sku in gpu_skus:
        for tp in tp_degrees:
            # Skip PCIe TP=4 on single-workstation SKUs if model already fits on TP=1/2 (keep realistic cluster topologies)
            if sku in ("L40S-48G", "RTX-PRO-6000-Blackwell-96G") and tp > 2:
                continue
            for pol in policies:
                for apc in prefix_cache_grid:
                    # `apc_prefix_aware` and `cost_sla_adaptive` natively leverage APC; skip redundant APC=False for apc_prefix_aware
                    if pol == "apc_prefix_aware" and not apc:
                        continue
                    for mb_toks in batched_token_grid:
                        for m_seqs in max_seqs_grid:
                            sig = (sku, tp, pol, mb_toks, m_seqs, apc)
                            if sig in seen_cfgs:
                                continue
                            seen_cfgs.add(sig)
                            cfg = SimulationConfig(
                                gpu_sku=sku,
                                model_name=model_name,
                                tp_degree=tp,
                                policy=pol,
                                max_num_batched_tokens=mb_toks,
                                max_num_seqs=m_seqs,
                                enable_prefix_cache=apc,
                                target_ttft_ms=max_p95_ttft_ms,
                                target_tpot_ms=max_p95_tpot_ms,
                                verify_conservation_every_step=False,
                                roofline_params=r_params,
                            )
                            pt = _evaluate_single_config(
                                requests, cfg, max_p95_ttft_ms=max_p95_ttft_ms, max_p95_tpot_ms=max_p95_tpot_ms
                            )
                            if pt is not None:
                                evaluated.append(pt)

    frontier = extract_pareto_frontier(evaluated)
    compliant = [p for p in evaluated if p.sla_compliant and p.block_leaks == 0]
    cheapest = frontier[0] if frontier else None
    highest_gp = frontier[-1] if frontier else None

    if cheapest is not None and naive_pt.usd_per_1m_tokens > 0.0:
        cost_savings_pct = 100.0 * (1.0 - cheapest.usd_per_1m_tokens / naive_pt.usd_per_1m_tokens)
    else:
        cost_savings_pct = 0.0

    if highest_gp is not None and naive_pt.goodput_rps > 0.0:
        gp_gain_pct = 100.0 * (highest_gp.goodput_rps / naive_pt.goodput_rps - 1.0)
    elif highest_gp is not None:
        gp_gain_pct = 100.0
    else:
        gp_gain_pct = 0.0

    return ParetoOptimizationReport(
        model_name=model_name,
        sla_max_p95_ttft_ms=max_p95_ttft_ms,
        sla_max_p95_tpot_ms=max_p95_tpot_ms,
        total_configs_evaluated=len(evaluated),
        sla_compliant_count=len(compliant),
        pareto_frontier=frontier,
        cheapest_sla_point=cheapest,
        highest_goodput_sla_point=highest_gp,
        naive_baseline_point=naive_pt,
        cost_savings_vs_naive_pct=cost_savings_pct,
        goodput_gain_vs_naive_pct=gp_gain_pct,
        all_points=tuple(evaluated),
    )


def format_pareto_report(report: ParetoOptimizationReport) -> str:
    """Format human-readable Pareto frontier summary table."""
    lines = [
        f"GPU Serving Cost Pareto Frontier ({report.model_name}, "
        f"SLA: P95 TTFT <= {report.sla_max_p95_ttft_ms:.0f} ms, P95 TPOT <= {report.sla_max_p95_tpot_ms:.0f} ms)",
        f"Evaluated: {report.total_configs_evaluated} configs | SLA-Compliant: {report.sla_compliant_count} | "
        f"Pareto Frontier: {len(report.pareto_frontier)} non-dominated points",
        "-" * 120,
        f"{'Role / GPU SKU':<30} | {'TP':>2} | {'Policy':<20} | {'Batch/Seq':>9} | {'APC':>3} | "
        f"{'$/1M tok':>8} | {'Goodput':>9} | {'P95 TTFT':>8} | {'P95 TPOT':>8}",
        "-" * 120,
    ]
    nb = report.naive_baseline_point
    lines.append(
        f"{'[Naive] ' + nb.gpu_sku:<30} | {nb.tp_degree:>2} | {nb.policy:<20} | "
        f"{nb.max_num_batched_tokens:>4}/{nb.max_num_seqs:<4} | {'ON' if nb.enable_prefix_cache else 'OFF':>3} | "
        f"{nb.usd_per_1m_tokens:>8.4f} | {nb.goodput_rps:>7.2f}/s | {nb.ttft_p95_ms:>6.1f}ms | {nb.tpot_p95_ms:>6.1f}ms"
    )
    for idx, pt in enumerate(report.pareto_frontier, 1):
        lines.append(
            f"{f'[P{idx}] ' + pt.gpu_sku:<30} | {pt.tp_degree:>2} | {pt.policy:<20} | "
            f"{pt.max_num_batched_tokens:>4}/{pt.max_num_seqs:<4} | {'ON' if pt.enable_prefix_cache else 'OFF':>3} | "
            f"{pt.usd_per_1m_tokens:>8.4f} | {pt.goodput_rps:>7.2f}/s | {pt.ttft_p95_ms:>6.1f}ms | {pt.tpot_p95_ms:>6.1f}ms"
        )
    lines.append("-" * 120)
    if report.cheapest_sla_point is not None:
        cheapest_gp_gain_pct = (
            100.0 * (report.cheapest_sla_point.goodput_rps / nb.goodput_rps - 1.0)
            if nb.goodput_rps > 0.0
            else 0.0
        )
        lines.append(
            f"Best SLA $/1M Tokens: ${report.cheapest_sla_point.usd_per_1m_tokens:.4f} vs Naive "
            f"${nb.usd_per_1m_tokens:.4f} -> Savings = {report.cost_savings_vs_naive_pct:+.1f}% "
            f"(Cheapest-SLA Goodput gain = {cheapest_gp_gain_pct:+.1f}% at "
            f"{report.cheapest_sla_point.goodput_rps:.2f} req/s)"
        )
    if report.highest_goodput_sla_point is not None:
        hg = report.highest_goodput_sla_point
        lines.append(
            f"Peak-Goodput SLA Point: {hg.gpu_sku} TP={hg.tp_degree} {hg.policy} "
            f"(${hg.usd_per_1m_tokens:.4f}/1M, {hg.goodput_rps:.2f} req/s, "
            f"Peak Goodput gain = {report.goodput_gain_vs_naive_pct:+.1f}%)"
        )
    return "\n".join(lines)
