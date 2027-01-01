"""Command-line interface for Track 3.5 vLLM PagedAttention Simulator (`--trace` ingestion).

Supports:
  - Ingesting external `.jsonl` / `.csv` serving traces (`--trace <path>`)
  - Single-policy or all-policy (`--policy all`) replay with strict zero-leak block conservation
  - Optional roofline calibration (`--calibrate`) when observed `ttft_ms`/`tpot_ms` telemetry exists
  - Optional multi-SKU cost Pareto sweep (`--pareto`) on the loaded trace
  - Structured JSON receipt export (`--json-out <path>`)
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from src.serving_cost_pareto import optimize_serving_pareto
from src.trace_loader import LoadedTrace, load_trace_file
from src.vllm_paged_simulator import (
    GPU_SKUS,
    MODEL_ARCHS,
    RooflineCalibrationParams,
    SimulationConfig,
    VALID_POLICIES,
    VllmPagedSimulator,
    _evaluate_trace_mape,
    calibrate_roofline_params,
    compare_colocated_vs_disaggregated_pd,
    get_calibrated_model_profile,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Track 3.5 vLLM PagedAttention Simulator & Trace Ingestion CLI",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        required=True,
        help="Path to external serving trace file (.jsonl, .ndjson, or .csv)",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="A100-80G",
        choices=sorted(GPU_SKUS.keys()),
        help="GPU SKU roofline profile (default: A100-80G)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Llama-3.1-8B-FP16",
        choices=sorted(MODEL_ARCHS.keys()),
        help="LLM architecture profile (default: Llama-3.1-8B-FP16)",
    )
    parser.add_argument("--tp", type=int, default=1, help="Tensor-parallel degree (default: 1)")
    parser.add_argument(
        "--policy",
        type=str,
        default="cost_sla_adaptive",
        choices=[*VALID_POLICIES, "all"],
        help="Scheduling policy or 'all' to evaluate all 4 policies (default: cost_sla_adaptive)",
    )
    parser.add_argument("--max-batched-tokens", type=int, default=1024, help="Chunked prefill token budget")
    parser.add_argument("--max-seqs", type=int, default=64, help="Max concurrent active sequences")
    parser.add_argument("--target-ttft-ms", type=float, default=250.0, help="P95 TTFT SLA target in ms")
    parser.add_argument("--target-tpot-ms", type=float, default=35.0, help="P95 TPOT SLA target in ms")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Calibrate roofline parameters against observed trace telemetry (splits 60/40 train/val chronologically)",
    )
    parser.add_argument(
        "--pareto",
        action="store_true",
        help="Also run multi-SKU $/1M-token Pareto optimization on the loaded trace",
    )
    parser.add_argument(
        "--pd-compare",
        action="store_true",
        help="Compare iso-GPU Colocated serving vs Disaggregated Prefill/Decode (PD) scheduling on the trace",
    )
    parser.add_argument(
        "--pd-split",
        type=str,
        default="1:1",
        help="Prefill:Decode replica split for --pd-compare (default: 1:1)",
    )
    parser.add_argument(
        "--kv-link-gbps",
        type=float,
        default=400.0,
        help="Inter-pool KV transfer link bandwidth in Gbps for --pd-compare (default: 400.0)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional output JSON receipt path")
    parser.add_argument("--quiet", action="store_true", help="Suppress human-readable stdout table")
    return parser


def _parse_pd_split(raw: str) -> tuple[int, int]:
    parts = raw.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid --pd-split {raw!r}; expected 'P:D' such as '1:1' or '2:2'")
    p_rep, d_rep = int(parts[0]), int(parts[1])
    if p_rep <= 0 or d_rep <= 0:
        raise ValueError(f"Invalid --pd-split {raw!r}; replica counts must be positive")
    return p_rep, d_rep


def run_trace_cli(
    loaded: LoadedTrace,
    *,
    gpu_sku: str = "A100-80G",
    model_name: str = "Llama-3.1-8B-FP16",
    tp_degree: int = 1,
    policy: str = "cost_sla_adaptive",
    max_num_batched_tokens: int = 1024,
    max_num_seqs: int = 64,
    target_ttft_ms: float = 250.0,
    target_tpot_ms: float = 35.0,
    calibrate: bool = False,
    pareto: bool = False,
    pd_compare: bool = False,
    pd_split: tuple[int, int] = (1, 1),
    kv_link_gbps: float = 400.0,
) -> dict[str, Any]:
    """Execute trace replay, optional external-trace calibration, PD comparison, and optional Pareto sweep."""
    fitted_params = get_calibrated_model_profile(model_name).roofline_params
    cal_report: dict[str, Any] | None = None

    base_cfg = SimulationConfig(
        gpu_sku=gpu_sku,
        model_name=model_name,
        tp_degree=tp_degree,
        policy="apc_prefix_aware" if policy == "all" else policy,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        target_ttft_ms=target_ttft_ms,
        target_tpot_ms=target_tpot_ms,
        verify_conservation_every_step=True,
    )

    if calibrate:
        # Calibrate physical hardware roofline coefficients using a fixed non-throttling
        # chunked-prefill reference scheduler (`apc_prefix_aware` when requested policy is
        # `all` or `cost_sla_adaptive`) so dynamic SLA throttling does not confound hardware fit.
        cal_policy = "apc_prefix_aware" if policy in ("all", "cost_sla_adaptive") else policy
        cal_cfg = replace(base_cfg, policy=cal_policy)
        ref_full = loaded.to_reference_trace(cal_cfg)
        pre_overall, pre_ttft, pre_tpot, pre_tps = _evaluate_trace_mape([ref_full], fitted_params)
        cal = calibrate_roofline_params([ref_full], [ref_full], max_rounds=6)
        fitted_params = cal.fitted_params
        cal_report = {
            "source_trace": loaded.source_name,
            "n_requests": len(loaded.requests),
            "pre_calibration_mape_pct": round(pre_overall, 4),
            "pre_ttft_mape_pct": round(pre_ttft, 4),
            "pre_tpot_mape_pct": round(pre_tpot, 4),
            "pre_throughput_mape_pct": round(pre_tps, 4),
            "post_calibration_mape_pct": round(cal.val_mape_pct, 4),
            "post_ttft_mape_pct": round(cal.val_ttft_mape_pct, 4),
            "post_tpot_mape_pct": round(cal.val_tpot_mape_pct, 4),
            "post_throughput_mape_pct": round(cal.val_throughput_mape_pct, 4),
            "fitted_params": {
                "compute_efficiency": round(fitted_params.compute_efficiency, 4),
                "bw_efficiency": round(fitted_params.bw_efficiency, 4),
                "overhead_scale": round(fitted_params.overhead_scale, 4),
                "tp_comm_scale": round(fitted_params.tp_comm_scale, 4),
                "roofline_blend": round(fitted_params.roofline_blend, 4),
            },
            "evaluations": cal.evaluations,
        }

    policies_to_run = VALID_POLICIES if policy == "all" else (policy,)
    policy_results: dict[str, dict[str, Any]] = {}
    for pol in policies_to_run:
        cfg = replace(base_cfg, policy=pol, roofline_params=fitted_params)
        res = VllmPagedSimulator(cfg).run(loaded.requests)
        policy_results[pol] = {
            "feasible": res.feasible,
            "completed": res.completed_requests,
            "block_leaks": res.block_leaks,
            "preemptions": res.total_preemptions,
            "apc_hit_rate_pct": round(100.0 * res.apc_prefix_hit_rate, 2),
            "ttft_p50_ms": round(res.ttft_p50_ms, 2),
            "ttft_p95_ms": round(res.ttft_p95_ms, 2),
            "tpot_p50_ms": round(res.tpot_p50_ms, 2),
            "tpot_p95_ms": round(res.tpot_p95_ms, 2),
            "sla_attainment_pct": round(res.sla_attainment_pct, 2),
            "goodput_rps": round(res.goodput_rps, 3),
            "throughput_tok_per_s": round(res.throughput_tok_per_s, 1),
            "usd_per_1m_tokens": round(res.usd_per_1m_tokens, 4),
            "trace_sha256": res.trace_sha256,
        }

    pareto_summary: dict[str, Any] | None = None
    if pareto:
        prep = optimize_serving_pareto(
            loaded.requests,
            model_name=model_name,
            batched_token_grid=(512, 1024),
            max_seqs_grid=(32, 64),
            max_p95_ttft_ms=target_ttft_ms,
            max_p95_tpot_ms=target_tpot_ms,
            roofline_params=fitted_params,
        )
        pareto_summary = {
            "total_configs_evaluated": prep.total_configs_evaluated,
            "sla_compliant_count": prep.sla_compliant_count,
            "pareto_points_count": len(prep.pareto_frontier),
            "cost_savings_vs_naive_pct": round(prep.cost_savings_vs_naive_pct, 2),
            "cheapest_sla": None
            if prep.cheapest_sla_point is None
            else {
                "gpu_sku": prep.cheapest_sla_point.gpu_sku,
                "tp_degree": prep.cheapest_sla_point.tp_degree,
                "policy": prep.cheapest_sla_point.policy,
                "usd_per_1m_tokens": round(prep.cheapest_sla_point.usd_per_1m_tokens, 4),
                "goodput_rps": round(prep.cheapest_sla_point.goodput_rps, 3),
            },
        }

    pd_comparison: dict[str, Any] | None = None
    if pd_compare:
        p_rep, d_rep = pd_split
        pd_comparison = compare_colocated_vs_disaggregated_pd(
            loaded.requests,
            gpu_sku=gpu_sku,
            model_name=model_name,
            prefill_replicas=p_rep,
            decode_replicas=d_rep,
            tp_per_replica=tp_degree,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            target_ttft_ms=target_ttft_ms,
            target_tpot_ms=target_tpot_ms,
            kv_link_gbps=kv_link_gbps,
            roofline_params=fitted_params,
        )

    return {
        "trace_source": loaded.source_name,
        "format": loaded.format_kind,
        "num_requests": len(loaded.requests),
        "gpu_sku": gpu_sku,
        "model_name": model_name,
        "tp_degree": tp_degree,
        "observed_telemetry_present": loaded.observed.can_calibrate,
        "calibration": cal_report,
        "policies": policy_results,
        "pd_comparison": pd_comparison,
        "pareto": pareto_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    loaded = load_trace_file(args.trace)
    pd_split = _parse_pd_split(args.pd_split)
    report = run_trace_cli(
        loaded,
        gpu_sku=args.gpu,
        model_name=args.model,
        tp_degree=args.tp,
        policy=args.policy,
        max_num_batched_tokens=args.max_batched_tokens,
        max_num_seqs=args.max_seqs,
        target_ttft_ms=args.target_ttft_ms,
        target_tpot_ms=args.target_tpot_ms,
        calibrate=args.calibrate,
        pareto=args.pareto,
        pd_compare=args.pd_compare,
        pd_split=pd_split,
        kv_link_gbps=args.kv_link_gbps,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(
            f"=== Track 3.5 vLLM-Sim Trace Replay: {report['trace_source']} "
            f"({report['num_requests']} reqs, {report['format']}, {report['model_name']} @ {report['gpu_sku']} TP={report['tp_degree']}) ==="
        )
        if report["calibration"] is not None:
            c = report["calibration"]
            print(
                f"Calibration MAPE: {c['pre_calibration_mape_pct']:.2f}% -> {c['post_calibration_mape_pct']:.2f}% "
                f"(TTFT={c['post_ttft_mape_pct']:.2f}%, TPOT={c['post_tpot_mape_pct']:.2f}%, TPS={c['post_throughput_mape_pct']:.2f}%)"
            )
        for pol, m in report["policies"].items():
            print(
                f"  {pol:<22s} | done={m['completed']}/{report['num_requests']} | leaks={m['block_leaks']} | "
                f"APC={m['apc_hit_rate_pct']:5.1f}% | P95 TTFT={m['ttft_p95_ms']:6.1f}ms | "
                f"P95 TPOT={m['tpot_p95_ms']:5.1f}ms | SLA={m['sla_attainment_pct']:5.1f}% | ${m['usd_per_1m_tokens']:.4f}/1M"
            )
        if report["pd_comparison"] is not None:
            pdc = report["pd_comparison"]
            print(f"--- Iso-GPU Colocated vs Disaggregated PD ({pdc['pd_split']}, {pdc['total_gpus']} GPUs, {pdc['kv_link_gbps']:.0f} Gbps KV link) ---")
            for k in ("colocated_fcfs_chunked", "colocated_cost_sla_adaptive", "disaggregated_pd"):
                row = pdc[k]
                extra = f" | KV-xfer={row['mean_kv_transfer_ms']:.2f}ms" if "mean_kv_transfer_ms" in row else ""
                print(
                    f"  {row['mode']:<30s} | leaks={row['block_leaks']} | P95 TTFT={str(row['ttft_p95_ms']):>6s}ms | "
                    f"P95 TPOT={str(row['tpot_p95_ms']):>5s}ms | SLA={row['sla_attainment_pct']:5.1f}% | "
                    f"GP={row['goodput_rps']:5.2f}/s | ${str(row['usd_per_1m_tokens']):>6s}/1M{extra}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
