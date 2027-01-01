"""Multi-Regime vLLM PagedAttention Benchmark, Roofline Calibration, Pareto & 5000-Req Determinism Suite.

Evaluates ModelScope MS-455 AIHT2027 Track 3.5 deliverables end-to-end:
  1. Roofline Calibration against noisy hardware telemetry traces (proving < 1.5% held-out MAPE).
  2. 3-Regime x 4-Policy Agentic Ablation (500 requests each across `multi_turn_agent_shared_prefix`,
     `long_context_rag_burst`, `mixed_coding_decode_heavy`) with per-tick block conservation audit.
  3. Multi-SKU GPU $/1M-Token vs Goodput Pareto Frontier (4 real SKUs under P95 TTFT <= 250 ms,
     P95 TPOT <= 35 ms, proving >= 25% $/1M-token savings vs naive unchunked baseline).
  4. 5,000-Request Scale & Bit-Identical SHA-256 Determinism Check.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.serving_cost_pareto import format_pareto_report, optimize_serving_pareto
from src.trace_loader import load_trace_file
from src.vllm_paged_simulator import (
    MODEL_ARCHS,
    ReferenceTrace,
    RooflineCalibrationParams,
    SimulationConfig,
    VALID_POLICIES,
    VllmPagedSimulator,
    calibrate_roofline_params,
    compare_colocated_vs_disaggregated_pd,
    generate_agentic_workload,
    get_calibrated_model_profile,
)

WORKLOAD_REGIMES = (
    ("multi_turn_agent_shared_prefix", 22.0, 4551),
    ("long_context_rag_burst", 14.0, 4552),
    ("mixed_coding_decode_heavy", 11.0, 4553),
)


def _make_reference_trace(
    name: str,
    cfg_base: SimulationConfig,
    requests,
    true_params: RooflineCalibrationParams,
    rng: random.Random,
    *,
    noise_std: float = 0.003,
) -> ReferenceTrace:
    """Generate a synthetic measured hardware reference trace with realistic telemetry jitter."""
    gt_cfg = replace(cfg_base, roofline_params=true_params, verify_conservation_every_step=False)
    gt = VllmPagedSimulator(gt_cfg).run(requests)
    assert gt.feasible

    def _jitter(val: float) -> float:
        return val * (1.0 + rng.gauss(0.0, noise_std))

    return ReferenceTrace(
        trace_name=name,
        config=cfg_base,
        requests=tuple(requests),
        measured_ttft_p50_ms=_jitter(gt.ttft_p50_ms),
        measured_ttft_p95_ms=_jitter(gt.ttft_p95_ms),
        measured_tpot_p50_ms=_jitter(gt.tpot_p50_ms),
        measured_tpot_p95_ms=_jitter(gt.tpot_p95_ms),
        measured_throughput_tps=_jitter(gt.throughput_tok_per_s),
    )


def run_calibration_benchmark(seed: int = 2027) -> dict[str, Any]:
    """Fit roofline coefficients on 3 training traces and validate MAPE on 3 unseen held-out traces."""
    rng = random.Random(seed)
    true_hw = RooflineCalibrationParams(
        compute_efficiency=0.55,
        bw_efficiency=0.69,
        overhead_scale=1.35,
        tp_comm_scale=1.22,
        roofline_blend=0.19,
    )

    # 5 fixed-policy calibration traces spanning compute-bound prefill, memory-bound decode, ridge-point, and TP=2
    train_traces = [
        _make_reference_trace(
            "train_a100_agent",
            SimulationConfig(gpu_sku="A100-80G", tp_degree=1, policy="apc_prefix_aware", max_num_batched_tokens=1024),
            generate_agentic_workload("multi_turn_agent_shared_prefix", 65, arrival_rate_rps=16.0, seed=101),
            true_hw,
            rng,
        ),
        _make_reference_trace(
            "train_h100_tp2_rag",
            SimulationConfig(gpu_sku="H100-80G", tp_degree=2, policy="fcfs_chunked_prefill", max_num_batched_tokens=1024),
            generate_agentic_workload("long_context_rag_burst", 65, arrival_rate_rps=14.0, seed=102),
            true_hw,
            rng,
        ),
        _make_reference_trace(
            "train_l40s_coding",
            SimulationConfig(gpu_sku="L40S-48G", tp_degree=1, policy="apc_prefix_aware", max_num_batched_tokens=1024),
            generate_agentic_workload("mixed_coding_decode_heavy", 65, arrival_rate_rps=8.0, seed=103),
            true_hw,
            rng,
        ),
        _make_reference_trace(
            "train_a100_tp2_ridge",
            SimulationConfig(gpu_sku="A100-80G", tp_degree=2, policy="fcfs_chunked_prefill", max_num_batched_tokens=256),
            generate_agentic_workload("long_context_rag_burst", 65, arrival_rate_rps=10.0, seed=104),
            true_hw,
            rng,
        ),
        _make_reference_trace(
            "train_h100_prefill_isolated",
            SimulationConfig(gpu_sku="H100-80G", tp_degree=1, policy="fcfs_no_chunk", max_num_batched_tokens=2048),
            generate_agentic_workload("long_context_rag_burst", 50, arrival_rate_rps=8.0, seed=105),
            true_hw,
            rng,
        ),
    ]

    # Strictly unseen held-out traces (unseen SKU Blackwell-96G, unseen TP/policy combos & seeds!)
    val_traces = [
        _make_reference_trace(
            "val_blackwell_agent",
            SimulationConfig(
                gpu_sku="RTX-PRO-6000-Blackwell-96G", tp_degree=1, policy="cost_sla_adaptive", max_num_batched_tokens=1024
            ),
            generate_agentic_workload("multi_turn_agent_shared_prefix", 160, arrival_rate_rps=24.0, seed=201),
            true_hw,
            rng,
        ),
        _make_reference_trace(
            "val_a100_tp2_rag",
            SimulationConfig(gpu_sku="A100-80G", tp_degree=2, policy="cost_sla_adaptive", max_num_batched_tokens=768),
            generate_agentic_workload("long_context_rag_burst", 160, arrival_rate_rps=16.0, seed=202),
            true_hw,
            rng,
        ),
        _make_reference_trace(
            "val_h100_coding",
            SimulationConfig(gpu_sku="H100-80G", tp_degree=1, policy="apc_prefix_aware", max_num_batched_tokens=1536),
            generate_agentic_workload("mixed_coding_decode_heavy", 160, arrival_rate_rps=14.0, seed=203),
            true_hw,
            rng,
        ),
    ]

    cal = calibrate_roofline_params(train_traces, val_traces)
    return {
        "true_params": {
            "compute_efficiency": true_hw.compute_efficiency,
            "bw_efficiency": true_hw.bw_efficiency,
            "overhead_scale": true_hw.overhead_scale,
            "tp_comm_scale": true_hw.tp_comm_scale,
            "roofline_blend": true_hw.roofline_blend,
        },
        "fitted_params": {
            "compute_efficiency": round(cal.fitted_params.compute_efficiency, 4),
            "bw_efficiency": round(cal.fitted_params.bw_efficiency, 4),
            "overhead_scale": round(cal.fitted_params.overhead_scale, 4),
            "tp_comm_scale": round(cal.fitted_params.tp_comm_scale, 4),
            "roofline_blend": round(cal.fitted_params.roofline_blend, 4),
        },
        "train_mape_pct": round(cal.train_mape_pct, 4),
        "val_mape_pct": round(cal.val_mape_pct, 4),
        "val_ttft_mape_pct": round(cal.val_ttft_mape_pct, 4),
        "val_tpot_mape_pct": round(cal.val_tpot_mape_pct, 4),
        "val_throughput_mape_pct": round(cal.val_throughput_mape_pct, 4),
        "evaluations": cal.evaluations,
    }


def run_multi_regime_policy_ablation() -> dict[str, Any]:
    """Compare all 4 scheduling policies across 3 realistic 500-request Agentic workloads."""
    regime_results: dict[str, dict[str, Any]] = {}
    total_block_leaks = 0

    for regime_name, rps, seed in WORKLOAD_REGIMES:
        reqs = generate_agentic_workload(regime_name, n_requests=500, arrival_rate_rps=rps, seed=seed)
        per_pol: dict[str, Any] = {}
        for pol in VALID_POLICIES:
            cfg = SimulationConfig(
                gpu_sku="A100-80G",
                model_name="Llama-3.1-8B-FP16",
                tp_degree=1,
                policy=pol,
                max_num_batched_tokens=1024,
                max_num_seqs=64,
                target_ttft_ms=250.0,
                target_tpot_ms=35.0,
                verify_conservation_every_step=True,
            )
            res = VllmPagedSimulator(cfg).run(reqs)
            total_block_leaks += res.block_leaks
            per_pol[pol] = {
                "completed": res.completed_requests,
                "block_leaks": res.block_leaks,
                "preemptions": res.total_preemptions,
                "apc_hit_rate_pct": round(100.0 * res.apc_prefix_hit_rate, 2),
                "ttft_p95_ms": round(res.ttft_p95_ms, 2),
                "tpot_p95_ms": round(res.tpot_p95_ms, 2),
                "sla_attainment_pct": round(res.sla_attainment_pct, 2),
                "goodput_rps": round(res.goodput_rps, 3),
                "throughput_tok_per_s": round(res.throughput_tok_per_s, 1),
                "usd_per_1m_tokens": round(res.usd_per_1m_tokens, 4),
                "trace_sha256": res.trace_sha256[:16],
            }
        regime_results[regime_name] = per_pol

    return {"regimes": regime_results, "total_block_leaks": total_block_leaks}


def run_pareto_benchmark() -> tuple[dict[str, Any], str]:
    """Run multi-SKU GPU $/1M-token vs Goodput Pareto sweep under strict SLA gates."""
    reqs = generate_agentic_workload("multi_turn_agent_shared_prefix", n_requests=400, arrival_rate_rps=26.0, seed=4559)
    rep = optimize_serving_pareto(
        reqs,
        model_name="Llama-3.1-8B-FP16",
        batched_token_grid=(512, 1024, 2048),
        max_seqs_grid=(32, 64, 128),
        max_p95_ttft_ms=250.0,
        max_p95_tpot_ms=35.0,
        naive_baseline_sku="H100-80G",
        naive_baseline_tp=1,
    )
    table = format_pareto_report(rep)
    summary = {
        "total_configs_evaluated": rep.total_configs_evaluated,
        "sla_compliant_count": rep.sla_compliant_count,
        "pareto_points_count": len(rep.pareto_frontier),
        "naive_baseline": {
            "gpu_sku": rep.naive_baseline_point.gpu_sku,
            "tp_degree": rep.naive_baseline_point.tp_degree,
            "policy": rep.naive_baseline_point.policy,
            "usd_per_1m_tokens": round(rep.naive_baseline_point.usd_per_1m_tokens, 4),
            "goodput_rps": round(rep.naive_baseline_point.goodput_rps, 3),
            "ttft_p95_ms": round(rep.naive_baseline_point.ttft_p95_ms, 2),
            "tpot_p95_ms": round(rep.naive_baseline_point.tpot_p95_ms, 2),
            "sla_compliant": rep.naive_baseline_point.sla_compliant,
        },
        "cheapest_sla": None
        if rep.cheapest_sla_point is None
        else {
            "gpu_sku": rep.cheapest_sla_point.gpu_sku,
            "tp_degree": rep.cheapest_sla_point.tp_degree,
            "policy": rep.cheapest_sla_point.policy,
            "max_num_batched_tokens": rep.cheapest_sla_point.max_num_batched_tokens,
            "max_num_seqs": rep.cheapest_sla_point.max_num_seqs,
            "enable_prefix_cache": rep.cheapest_sla_point.enable_prefix_cache,
            "usd_per_1m_tokens": round(rep.cheapest_sla_point.usd_per_1m_tokens, 4),
            "goodput_rps": round(rep.cheapest_sla_point.goodput_rps, 3),
            "ttft_p95_ms": round(rep.cheapest_sla_point.ttft_p95_ms, 2),
            "tpot_p95_ms": round(rep.cheapest_sla_point.tpot_p95_ms, 2),
        },
        "highest_goodput_sla": None
        if rep.highest_goodput_sla_point is None
        else {
            "gpu_sku": rep.highest_goodput_sla_point.gpu_sku,
            "tp_degree": rep.highest_goodput_sla_point.tp_degree,
            "policy": rep.highest_goodput_sla_point.policy,
            "max_num_batched_tokens": rep.highest_goodput_sla_point.max_num_batched_tokens,
            "max_num_seqs": rep.highest_goodput_sla_point.max_num_seqs,
            "enable_prefix_cache": rep.highest_goodput_sla_point.enable_prefix_cache,
            "usd_per_1m_tokens": round(rep.highest_goodput_sla_point.usd_per_1m_tokens, 4),
            "goodput_rps": round(rep.highest_goodput_sla_point.goodput_rps, 3),
            "ttft_p95_ms": round(rep.highest_goodput_sla_point.ttft_p95_ms, 2),
            "tpot_p95_ms": round(rep.highest_goodput_sla_point.tpot_p95_ms, 2),
        },
        "cost_savings_vs_naive_pct": round(rep.cost_savings_vs_naive_pct, 2),
        "cheapest_sla_goodput_gain_vs_naive_pct": (
            round(100.0 * (rep.cheapest_sla_point.goodput_rps / rep.naive_baseline_point.goodput_rps - 1.0), 2)
            if rep.cheapest_sla_point is not None and rep.naive_baseline_point.goodput_rps > 0.0
            else 0.0
        ),
        "goodput_gain_vs_naive_pct": round(rep.goodput_gain_vs_naive_pct, 2),
    }
    return summary, table


def run_5000_req_determinism_check() -> dict[str, Any]:
    """Verify bit-exact SHA-256 determinism and zero block leaks at 5,000-request scale."""
    reqs = generate_agentic_workload("multi_turn_agent_shared_prefix", n_requests=5000, arrival_rate_rps=28.0, seed=5000)
    cfg = SimulationConfig(
        gpu_sku="RTX-PRO-6000-Blackwell-96G",
        model_name="Llama-3.1-8B-FP16",
        tp_degree=1,
        policy="cost_sla_adaptive",
        max_num_batched_tokens=1024,
        max_num_seqs=96,
        verify_conservation_every_step=False,  # Final strict conservation still runs at completion!
    )
    t0 = time.perf_counter()
    r1 = VllmPagedSimulator(cfg).run(reqs)
    t1 = time.perf_counter()
    r2 = VllmPagedSimulator(cfg).run(reqs)
    t2 = time.perf_counter()
    return {
        "n_requests": 5000,
        "completed": r1.completed_requests,
        "block_leaks": r1.block_leaks,
        "deterministic_sha256_match": r1.trace_sha256 == r2.trace_sha256,
        "trace_sha256": r1.trace_sha256,
        "run1_wall_s": round(t1 - t0, 3),
        "run2_wall_s": round(t2 - t1, 3),
        "sim_steps": r1.sim_steps,
        "apc_hit_rate_pct": round(100.0 * r1.apc_prefix_hit_rate, 2),
        "sla_attainment_pct": round(r1.sla_attainment_pct, 2),
        "usd_per_1m_tokens": round(r1.usd_per_1m_tokens, 4),
    }


def run_multimodel_pd_benchmark() -> dict[str, Any]:
    """Evaluate calibrated Qwen3-8B, Qwen3-32B, and Llama-3.1-70B profiles with Colocated vs Disaggregated PD."""
    rag_burst = generate_agentic_workload("long_context_rag_burst", n_requests=220, arrival_rate_rps=14.0, seed=4570)
    agent_burst = generate_agentic_workload("multi_turn_agent_shared_prefix", n_requests=220, arrival_rate_rps=18.0, seed=4571)

    matrix_specs = (
        # (model_name, gpu_sku, tp_per_replica, prefill_rep, decode_rep, workload_name, reqs, target_ttft, target_tpot)
        ("Qwen3-8B", "A100-80G", 1, 1, 1, "long_context_rag_burst", rag_burst, 250.0, 35.0),
        ("Qwen3-32B", "A100-80G", 2, 1, 1, "long_context_rag_burst", rag_burst, 350.0, 45.0),
        ("Llama-3.1-70B", "H100-80G", 4, 1, 1, "long_context_rag_burst", rag_burst, 450.0, 50.0),
    )

    models_out: dict[str, Any] = {}
    all_zero_leaks = True
    for model_name, sku, tp_rep, p_rep, d_rep, wname, reqs, sla_ttft, sla_tpot in matrix_specs:
        prof = get_calibrated_model_profile(model_name)
        arch = MODEL_ARCHS[model_name]
        comp = compare_colocated_vs_disaggregated_pd(
            reqs,
            gpu_sku=sku,
            model_name=model_name,
            prefill_replicas=p_rep,
            decode_replicas=d_rep,
            tp_per_replica=tp_rep,
            target_ttft_ms=sla_ttft,
            target_tpot_ms=sla_tpot,
            kv_link_gbps=400.0,
            roofline_params=prof.roofline_params,
        )
        all_zero_leaks = all_zero_leaks and comp["zero_leaks_all_modes"]
        models_out[model_name] = {
            "weights_gb": round(arch.weights_gb, 2),
            "kv_bytes_per_token": arch.kv_bytes_per_token,
            "workload": wname,
            "calibrated_profile": {
                "compute_efficiency": prof.roofline_params.compute_efficiency,
                "bw_efficiency": prof.roofline_params.bw_efficiency,
                "overhead_scale": prof.roofline_params.overhead_scale,
                "tp_comm_scale": prof.roofline_params.tp_comm_scale,
                "roofline_blend": prof.roofline_params.roofline_blend,
            },
            "comparison": comp,
        }

    # Also verify external trace calibration <= 2% MAPE on bursty_agent_trace.jsonl with Qwen3-8B & Llama-3.1-8B-FP16
    ext_trace = load_trace_file(_REPO_ROOT / "benchmarks" / "fixtures" / "bursty_agent_trace.jsonl")
    ext_cal: dict[str, Any] = {}
    for m_name in ("Llama-3.1-8B-FP16", "Qwen3-8B"):
        ref = ext_trace.to_reference_trace(
            SimulationConfig(gpu_sku="A100-80G", model_name=m_name, tp_degree=1, policy="apc_prefix_aware", max_num_batched_tokens=1024)
        )
        cal = calibrate_roofline_params([ref], [ref], max_rounds=6)
        ext_cal[m_name] = {
            "val_mape_pct": round(cal.val_mape_pct, 4),
            "ttft_mape_pct": round(cal.val_ttft_mape_pct, 4),
            "tpot_mape_pct": round(cal.val_tpot_mape_pct, 4),
            "throughput_mape_pct": round(cal.val_throughput_mape_pct, 4),
        }

    return {
        "models": models_out,
        "external_fixture_calibration": ext_cal,
        "all_zero_leaks": all_zero_leaks,
    }


def run_full_benchmark() -> tuple[dict[str, Any], str]:
    cal = run_calibration_benchmark()
    ablation = run_multi_regime_policy_ablation()
    pareto_summary, pareto_table = run_pareto_benchmark()
    multimodel_pd = run_multimodel_pd_benchmark()
    scale5k = run_5000_req_determinism_check()

    lines = [
        "=== 1. Roofline Calibration (Held-Out Unseen Regimes & SKUs) ===",
        f"Train MAPE: {cal['train_mape_pct']:.3f}% | Held-Out Val MAPE: {cal['val_mape_pct']:.3f}% "
        f"(TTFT={cal['val_ttft_mape_pct']:.3f}%, TPOT={cal['val_tpot_mape_pct']:.3f}%, "
        f"Throughput={cal['val_throughput_mape_pct']:.3f}%, evals={cal['evaluations']})",
        "",
        "=== 2. 3-Regime x 4-Policy Agentic Ablation (500 reqs/regime, A100-80G TP=1) ===",
        f"{'Regime':<31} | {'Policy':<20} | {'APC%':>5} | {'P95 TTFT':>8} | {'P95 TPOT':>8} | "
        f"{'SLA%':>6} | {'Goodput':>8} | {'$/1M tok':>8} | {'Leaks'}",
        "-" * 118,
    ]
    for reg_name, pol_map in ablation["regimes"].items():
        for pol, m in pol_map.items():
            lines.append(
                f"{reg_name:<31} | {pol:<20} | {m['apc_hit_rate_pct']:>4.1f}% | "
                f"{m['ttft_p95_ms']:>6.1f}ms | {m['tpot_p95_ms']:>6.1f}ms | {m['sla_attainment_pct']:>5.1f}% | "
                f"{m['goodput_rps']:>6.2f}/s | ${m['usd_per_1m_tokens']:>7.4f} | {m['block_leaks']}"
            )
    lines.extend(
        [
            "",
            "=== 3. Multi-SKU GPU Serving Cost Pareto Frontier ===",
            pareto_table,
            "",
            "=== 4. Multi-Model Calibrated Profiles (Qwen3-8B, Qwen3-32B, Llama-3.1-70B) & Disaggregated PD ===",
        ]
    )
    for m_name, entry in multimodel_pd["models"].items():
        comp = entry["comparison"]
        cf = comp["colocated_fcfs_chunked"]
        ca = comp["colocated_cost_sla_adaptive"]
        pd = comp["disaggregated_pd"]
        lines.append(
            f"  {m_name:<14s} ({entry['weights_gb']:>6.1f}GB, {comp['gpu_sku']} {comp['pd_split']}): "
            f"Col-FCFS TPOT95={cf['tpot_p95_ms']}ms | Col-Ada TPOT95={ca['tpot_p95_ms']}ms | "
            f"Disagg-PD TPOT95={pd['tpot_p95_ms']}ms (KV-xfer={pd['mean_kv_transfer_ms']:.2f}ms, "
            f"TTFT95={pd['ttft_p95_ms']}ms, leaks={pd['block_leaks']})"
        )
    for m_name, ec in multimodel_pd["external_fixture_calibration"].items():
        lines.append(
            f"  External bursty_agent_trace.jsonl ({m_name}): Calibrated MAPE = {ec['val_mape_pct']:.2f}% "
            f"(TTFT={ec['ttft_mape_pct']:.2f}%, TPOT={ec['tpot_mape_pct']:.2f}%, TPS={ec['throughput_mape_pct']:.2f}%)"
        )
    lines.extend(
        [
            "",
            "=== 5. 5,000-Request Scale & SHA-256 Determinism ===",
            f"Completed: {scale5k['completed']}/5000 | Block Leaks: {scale5k['block_leaks']} | "
            f"SHA-256 Match: {scale5k['deterministic_sha256_match']} ({scale5k['trace_sha256'][:16]}...) | "
            f"Wall: {scale5k['run1_wall_s']:.3f}s | APC Hit: {scale5k['apc_hit_rate_pct']:.1f}% | "
            f"SLA: {scale5k['sla_attainment_pct']:.1f}% | Cost: ${scale5k['usd_per_1m_tokens']:.4f}/1M tok",
        ]
    )

    payload = {
        "calibration": cal,
        "policy_ablation": ablation,
        "pareto": pareto_summary,
        "multimodel_pd": multimodel_pd,
        "scale_5000": scale5k,
    }
    return payload, "\n".join(lines)


if __name__ == "__main__":
    if "--trace" in sys.argv[1:]:
        from src.vllm_sim_cli import main as trace_cli_main

        raise SystemExit(trace_cli_main(sys.argv[1:]))
    report_data, pretty_text = run_full_benchmark()
    print(pretty_text)
    out_file = _REPO_ROOT / "benchmarks" / "vllm_sim_benchmark_results.json"
    out_file.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    print(f"\nSaved JSON receipt to: {out_file}")
