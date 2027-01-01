"""Comprehensive pytest suite for vLLM PagedAttention Simulator & GPU Cost Pareto Optimizer (MS-455 T3.5)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from benchmarks.run_vllm_sim_benchmark import (
    run_5000_req_determinism_check,
    run_calibration_benchmark,
    run_multi_regime_policy_ablation,
)
from src.serving_cost_pareto import (
    ParetoPoint,
    extract_pareto_frontier,
    optimize_serving_pareto,
)
from src.vllm_paged_simulator import (
    GPU_SKUS,
    MODEL_ARCHS,
    MODEL_CALIBRATED_ROOFLINE_PROFILES,
    DisaggregatedPDConfig,
    PagedBlockTable,
    RequestSpec,
    RooflineCalibrationParams,
    SimulationConfig,
    VALID_POLICIES,
    VllmDisaggregatedPDSimulator,
    VllmPagedSimulator,
    compare_colocated_vs_disaggregated_pd,
    compute_kv_block_capacity,
    estimate_step_time_ms,
    generate_agentic_workload,
    get_calibrated_model_profile,
)


def test_cow_partial_tail_across_block_boundary_is_atomic():
    bt = PagedBlockTable(total_blocks=2, block_size=16, enable_prefix_cache=False)
    assert bt.ensure_blocks_for_tokens("p", 12)
    bt.cow_fork_sequence("p", "c")
    assert not bt.ensure_blocks_for_tokens("c", 18)
    assert bt.num_free_blocks == 1 and bt.cow_copies == 0
    bt.release_sequence("p")
    assert bt.ensure_blocks_for_tokens("c", 18)
    bt.assert_conservation(full_scan=True)


def test_cow_noop_then_growth_does_not_rewrite_a_full_page():
    bt = PagedBlockTable(total_blocks=2, block_size=16, enable_prefix_cache=False)
    assert bt.ensure_blocks_for_tokens("p", 16)
    bt.cow_fork_sequence("p", "c")
    assert bt.ensure_blocks_for_tokens("c", 16)
    assert bt.ensure_blocks_for_tokens("c", 17)
    assert bt.cow_copies == 0
    bt.assert_conservation(full_scan=True)


def test_paged_block_table_conservation_cow_and_apc_lru_eviction() -> None:
    bt = PagedBlockTable(total_blocks=10, block_size=16, enable_prefix_cache=True)
    bt.assert_conservation(full_scan=True)

    # Seq A allocates 3 full prefix blocks (48 tokens) + 1 partial suffix block (52 tokens total -> 4 blocks)
    assert bt.lookup_and_pin_prefix("seq_a", "sys_0", prefix_tokens=48, prompt_tokens=52) == 0
    assert bt.ensure_blocks_for_tokens("seq_a", 52, prefix_id="sys_0", prefix_tokens=48)
    bt.assert_conservation(full_scan=True)
    assert bt.num_active_blocks == 4 and bt.num_free_blocks == 6

    # Seq B shares the exact 3 full prefix blocks via APC hit (0 new blocks for first 48 tokens!)
    cached_b = bt.lookup_and_pin_prefix("seq_b", "sys_0", prefix_tokens=48, prompt_tokens=60)
    assert cached_b == 48
    assert bt.ensure_blocks_for_tokens("seq_b", 60, prefix_id="sys_0", prefix_tokens=48)
    bt.assert_conservation(full_scan=True)
    assert bt.num_active_blocks == 5  # 3 shared + 1 unique A + 1 unique B!

    # Zero-copy CoW fork of seq_a -> seq_c, then append token to seq_c forcing CoW copy of tail block!
    bt.cow_fork_sequence("seq_a", "seq_c")
    bt.assert_conservation(full_scan=True)
    assert bt.cow_copies == 0
    assert bt.ensure_blocks_for_tokens("seq_c", 53, prefix_id="sys_0", prefix_tokens=48)
    assert bt.cow_copies == 1
    bt.assert_conservation(full_scan=True)

    # Release all 3 sequences: 3 hashed prefix blocks move to apc_evictable, unhashed return to free_pool!
    bt.release_sequence("seq_a")
    bt.release_sequence("seq_b")
    bt.release_sequence("seq_c")
    bt.assert_conservation(full_scan=True)
    assert bt.num_active_blocks == 0
    assert bt.num_evictable_blocks == 3
    assert bt.num_free_blocks == 7

    # Allocate 9 fresh blocks for an unrelated sequence -> consumes 7 free + evicts 2 LRU APC blocks!
    assert bt.lookup_and_pin_prefix("seq_d", "other", prefix_tokens=0, prompt_tokens=144) == 0
    assert bt.ensure_blocks_for_tokens("seq_d", 144)
    assert bt.apc_evictions == 2
    assert bt.num_evictable_blocks == 1
    assert bt.num_active_blocks == 9
    bt.assert_conservation(full_scan=True)

    bt.release_sequence("seq_d")
    bt.assert_conservation(full_scan=True)
    assert bt.num_active_blocks == 0


def test_paged_block_table_preemption_zero_leak_under_tight_hbm() -> None:
    # Tight KV pool on L40S-48G with low gpu_memory_utilization=0.40 (~1.6 GB KV) forces real preemptions!
    reqs = generate_agentic_workload("long_context_rag_burst", n_requests=45, arrival_rate_rps=25.0, seed=77)
    saw_preemption = False
    for pol in VALID_POLICIES:
        cfg = SimulationConfig(
            gpu_sku="L40S-48G",
            model_name="Llama-3.1-8B-FP16",
            tp_degree=1,
            policy=pol,
            max_num_batched_tokens=1024,
            max_num_seqs=32,
            gpu_memory_utilization=0.40,
            verify_conservation_every_step=True,
        )
        res = VllmPagedSimulator(cfg).run(reqs)
        assert res.feasible
        assert res.completed_requests == 45
        assert res.block_leaks == 0
        if res.total_preemptions > 0:
            saw_preemption = True
    assert saw_preemption, "Expected tight HBM stress test to trigger at least one preemption"


def test_roofline_physics_monotonicity_and_tp_allreduce_scaling() -> None:
    model = MODEL_ARCHS["Llama-3.1-8B-FP16"]
    params = RooflineCalibrationParams()
    h100 = GPU_SKUS["H100-80G"]
    a100 = GPU_SKUS["A100-80G"]
    l40s = GPU_SKUS["L40S-48G"]

    # Faster hardware achieves strictly lower step latency
    t_h100 = estimate_step_time_ms(
        h100, model, tp_degree=1, prefill_tokens=512, decode_tokens=16, kv_read_tokens=16384, attn_qkv_pairs=262144, active_seqs=17, params=params
    )
    t_a100 = estimate_step_time_ms(
        a100, model, tp_degree=1, prefill_tokens=512, decode_tokens=16, kv_read_tokens=16384, attn_qkv_pairs=262144, active_seqs=17, params=params
    )
    t_l40s = estimate_step_time_ms(
        l40s, model, tp_degree=1, prefill_tokens=512, decode_tokens=16, kv_read_tokens=16384, attn_qkv_pairs=262144, active_seqs=17, params=params
    )
    assert t_h100 < t_a100 and t_h100 < t_l40s

    # Monotonic increase with prefill tokens and KV read volume
    t_small_p = estimate_step_time_ms(
        a100, model, tp_degree=1, prefill_tokens=128, decode_tokens=8, kv_read_tokens=4096, attn_qkv_pairs=16384, active_seqs=9, params=params
    )
    t_large_p = estimate_step_time_ms(
        a100, model, tp_degree=1, prefill_tokens=2048, decode_tokens=8, kv_read_tokens=8192, attn_qkv_pairs=2097152, active_seqs=9, params=params
    )
    assert t_large_p > 3.0 * t_small_p

    # TP=2 reduces compute/HBM time on large batch while adding non-zero AllReduce overhead
    p_high_tp = RooflineCalibrationParams(tp_comm_scale=2.5)
    t_tp2_base = estimate_step_time_ms(
        a100, model, tp_degree=2, prefill_tokens=512, decode_tokens=16, kv_read_tokens=16384, attn_qkv_pairs=262144, active_seqs=17, params=params
    )
    t_tp2_comm = estimate_step_time_ms(
        a100, model, tp_degree=2, prefill_tokens=512, decode_tokens=16, kv_read_tokens=16384, attn_qkv_pairs=262144, active_seqs=17, params=p_high_tp
    )
    assert t_tp2_comm > t_tp2_base


def test_kv_block_capacity_rejects_oversized_model_gracefully() -> None:
    # Qwen2.5-32B-FP16 weights (~60.5 GB) cannot fit on 1x L40S-48G, but fit cleanly on 1x Blackwell-96G or 2x L40S-48G!
    cfg_oom = SimulationConfig(gpu_sku="L40S-48G", model_name="Qwen2.5-32B-FP16", tp_degree=1)
    assert compute_kv_block_capacity(cfg_oom) == 0
    reqs = generate_agentic_workload("multi_turn_agent_shared_prefix", 10, seed=11)
    res_oom = VllmPagedSimulator(cfg_oom).run(reqs)
    assert not res_oom.feasible and "insufficient_kv_blocks" in res_oom.infeasible_reason

    cfg_bw = SimulationConfig(gpu_sku="RTX-PRO-6000-Blackwell-96G", model_name="Qwen2.5-32B-FP16", tp_degree=1)
    assert compute_kv_block_capacity(cfg_bw) > 2000
    res_bw = VllmPagedSimulator(cfg_bw).run(reqs)
    assert res_bw.feasible and res_bw.block_leaks == 0


def test_chunked_prefill_eliminates_decode_tpot_stalls_vs_unchunked_fcfs() -> None:
    reqs = generate_agentic_workload("long_context_rag_burst", n_requests=150, arrival_rate_rps=10.0, seed=99)
    r_no_chunk = VllmPagedSimulator(
        SimulationConfig(gpu_sku="A100-80G", policy="fcfs_no_chunk", max_num_batched_tokens=1024, verify_conservation_every_step=False)
    ).run(reqs)
    r_chunked = VllmPagedSimulator(
        SimulationConfig(gpu_sku="A100-80G", policy="fcfs_chunked_prefill", max_num_batched_tokens=512, verify_conservation_every_step=False)
    ).run(reqs)
    assert r_no_chunk.block_leaks == 0 and r_chunked.block_leaks == 0
    assert r_chunked.tpot_p95_ms < r_no_chunk.tpot_p95_ms * 0.80


def test_apc_prefix_cache_reduces_prefill_compute_and_cost() -> None:
    reqs = generate_agentic_workload("multi_turn_agent_shared_prefix", n_requests=200, arrival_rate_rps=20.0, seed=123)
    r_no_apc = VllmPagedSimulator(
        SimulationConfig(gpu_sku="A100-80G", policy="fcfs_chunked_prefill", max_num_batched_tokens=1024, verify_conservation_every_step=False)
    ).run(reqs)
    r_apc = VllmPagedSimulator(
        SimulationConfig(gpu_sku="A100-80G", policy="apc_prefix_aware", max_num_batched_tokens=1024, verify_conservation_every_step=False)
    ).run(reqs)
    assert r_apc.apc_prefix_hit_rate >= 0.75
    assert r_apc.ttft_p95_ms < r_no_apc.ttft_p95_ms * 0.25
    assert r_apc.usd_per_1m_tokens < r_no_apc.usd_per_1m_tokens * 0.70


def test_cost_sla_adaptive_dominates_baselines_across_all_three_regimes() -> None:
    ab = run_multi_regime_policy_ablation()
    assert ab["total_block_leaks"] == 0
    for reg_name, pol_map in ab["regimes"].items():
        ada = pol_map["cost_sla_adaptive"]
        apc = pol_map["apc_prefix_aware"]
        chk = pol_map["fcfs_chunked_prefill"]
        fcfs = pol_map["fcfs_no_chunk"]
        assert ada["block_leaks"] == 0
        # Strictly highest or tied-highest Goodput & SLA% across every regime, and <= cost!
        assert ada["goodput_rps"] >= apc["goodput_rps"] - 1e-6, f"{reg_name}: {ada} vs {apc}"
        assert ada["sla_attainment_pct"] >= apc["sla_attainment_pct"] - 1e-6
        assert ada["goodput_rps"] > chk["goodput_rps"]
        assert ada["goodput_rps"] > fcfs["goodput_rps"]
        assert ada["usd_per_1m_tokens"] <= apc["usd_per_1m_tokens"] + 1e-4
        assert ada["usd_per_1m_tokens"] < fcfs["usd_per_1m_tokens"]


def test_roofline_calibration_converges_under_1_5_pct_mape_on_heldout_traces() -> None:
    cal = run_calibration_benchmark(seed=2027)
    assert cal["train_mape_pct"] < 1.0
    assert cal["val_mape_pct"] < 1.15
    assert cal["val_tpot_mape_pct"] < 1.0
    assert cal["val_throughput_mape_pct"] < 1.0


def test_cost_sla_adaptive_meets_strict_p95_sla_across_all_three_a100_regimes() -> None:
    """SRPT-enhanced cost_sla_adaptive achieves P95 TTFT <= 250ms & P95 TPOT <= 35ms on all 3 regimes."""
    ab = run_multi_regime_policy_ablation()
    assert ab["total_block_leaks"] == 0
    for reg_name, pol_map in ab["regimes"].items():
        ada = pol_map["cost_sla_adaptive"]
        assert ada["ttft_p95_ms"] <= 250.0, f"{reg_name}: P95 TTFT {ada['ttft_p95_ms']} > 250ms"
        assert ada["tpot_p95_ms"] <= 35.0, f"{reg_name}: P95 TPOT {ada['tpot_p95_ms']} > 35ms"
        assert ada["sla_attainment_pct"] >= 95.0, f"{reg_name}: SLA {ada['sla_attainment_pct']}% < 95%"


def test_pareto_frontier_exact_nondominance_invariant() -> None:
    pts = [
        ParetoPoint("L40S-48G", 1, "cost_sla_adaptive", 1024, 64, True, 1.14, 0.015, 0.05, 18.0, 12000.0, 90.0, 20.0, 99.0, 0.8, True, 0),
        # Dominated: higher cost AND lower goodput than point 0
        ParetoPoint("A100-80G", 1, "fcfs_chunked_prefill", 1024, 64, True, 1.89, 0.020, 0.07, 17.5, 11500.0, 80.0, 18.0, 99.0, 0.8, True, 0),
        # Non-dominated: higher cost but strictly higher goodput
        ParetoPoint("H100-80G", 1, "cost_sla_adaptive", 1024, 64, True, 2.99, 0.026, 0.09, 25.0, 18000.0, 40.0, 10.0, 100.0, 0.8, True, 0),
        # Infeasible SLA violation (must be excluded!)
        ParetoPoint("L40S-48G", 1, "fcfs_no_chunk", 2048, 64, False, 1.14, 0.010, 0.03, 30.0, 20000.0, 400.0, 60.0, 50.0, 0.0, False, 0),
    ]
    frontier = extract_pareto_frontier(pts)
    assert len(frontier) == 2
    assert frontier[0].gpu_sku == "L40S-48G" and frontier[1].gpu_sku == "H100-80G"
    assert frontier[0].usd_per_1m_tokens < frontier[1].usd_per_1m_tokens
    assert frontier[0].goodput_rps < frontier[1].goodput_rps


def test_serving_cost_pareto_achieves_over_25_pct_savings_under_sla() -> None:
    reqs = generate_agentic_workload("multi_turn_agent_shared_prefix", n_requests=250, arrival_rate_rps=24.0, seed=4559)
    rep = optimize_serving_pareto(
        reqs,
        model_name="Llama-3.1-8B-FP16",
        batched_token_grid=(512, 1024),
        max_seqs_grid=(32, 64),
        max_p95_ttft_ms=250.0,
        max_p95_tpot_ms=35.0,
        naive_baseline_sku="H100-80G",
        naive_baseline_tp=1,
    )
    assert rep.sla_compliant_count >= 10
    assert len(rep.pareto_frontier) >= 2
    assert rep.cheapest_sla_point is not None
    assert rep.cheapest_sla_point.sla_compliant and rep.cheapest_sla_point.block_leaks == 0
    assert rep.cost_savings_vs_naive_pct >= 25.0


def test_5000_request_scale_and_bit_identical_sha256_determinism() -> None:
    sc = run_5000_req_determinism_check()
    assert sc["completed"] == 5000
    assert sc["block_leaks"] == 0
    assert sc["deterministic_sha256_match"] is True
    assert len(sc["trace_sha256"]) == 64
    assert sc["run1_wall_s"] < 5.0


def test_empty_and_single_request_edge_cases() -> None:
    cfg = SimulationConfig(gpu_sku="A100-80G", policy="cost_sla_adaptive")
    r0 = VllmPagedSimulator(cfg).run([])
    assert r0.feasible and r0.completed_requests == 0 and r0.block_leaks == 0

    r1 = VllmPagedSimulator(cfg).run([RequestSpec("one", 0.0, prompt_tokens=32, output_tokens=1)])
    assert r1.feasible and r1.completed_requests == 1 and r1.block_leaks == 0 and r1.tpot_p50_ms == 0.0


def test_invalid_config_guards_fail_loudly() -> None:
    with pytest.raises(ValueError, match="Unknown GPU SKU"):
        VllmPagedSimulator(SimulationConfig(gpu_sku="INVALID-GPU"))
    with pytest.raises(ValueError, match="Unknown model"):
        VllmPagedSimulator(SimulationConfig(model_name="UNKNOWN-70B"))
    with pytest.raises(ValueError, match="Unknown policy"):
        VllmPagedSimulator(SimulationConfig(policy="bad_policy"))
    with pytest.raises(ValueError, match="block_size"):
        PagedBlockTable(total_blocks=10, block_size=0)


def test_system_python3_compatibility_smoke() -> None:
    # Use the interpreter under test, including its installed NumPy version.
    cmd = [
        sys.executable,
        "-c",
        "from src.vllm_paged_simulator import SimulationConfig, VllmPagedSimulator, generate_agentic_workload; "
        "r = VllmPagedSimulator(SimulationConfig()).run(generate_agentic_workload('multi_turn_agent_shared_prefix', 20)); "
        "assert r.completed_requests == 20 and r.block_leaks == 0",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"System python3 failed: {proc.stderr}"


def test_trace_loader_jsonl_csv_and_fail_closed_validation(tmp_path) -> None:
    """External JSONL and CSV trace fixtures parse cleanly, rebase timestamps, and fail closed on bad inputs."""
    from pathlib import Path
    from src.trace_loader import load_trace_file

    fix_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures"
    tr_jsonl = load_trace_file(fix_dir / "bursty_agent_trace.jsonl")
    assert tr_jsonl.format_kind == "jsonl"
    assert len(tr_jsonl.requests) == 80
    assert tr_jsonl.requests[0].arrival_ms == 0.0
    assert tr_jsonl.observed.can_calibrate is True
    assert tr_jsonl.observed.n_with_ttft == 80
    assert tr_jsonl.observed.n_with_tpot == 80

    tr_csv = load_trace_file(fix_dir / "skewed_rag_trace.csv")
    assert tr_csv.format_kind == "csv"
    assert len(tr_csv.requests) == 60
    # Non-zero epoch timestamp (1000.0s) must be rebased to 0.0 ms
    assert tr_csv.requests[0].arrival_ms == 0.0
    assert tr_csv.requests[-1].arrival_ms > 0.0
    assert tr_csv.observed.can_calibrate is True

    # Fail-closed validation checks
    bad_json = tmp_path / "corrupt.jsonl"
    bad_json.write_text('{"prompt_tokens": 64, "output_tokens": 16}\n{not_json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON at line 2"):
        load_trace_file(bad_json)

    bad_ext = tmp_path / "trace.parquet"
    bad_ext.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported trace extension"):
        load_trace_file(bad_ext)

    bad_tok = tmp_path / "zero_tok.jsonl"
    bad_tok.write_text('{"prompt_tokens": 0, "output_tokens": 16}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must be positive"):
        load_trace_file(bad_tok)


def test_trace_cli_replay_and_external_non_self_generated_calibration(tmp_path) -> None:
    """CLI --trace ingests JSONL/CSV, replays all policies with 0 leaks, and calibrates on non-self-generated trace."""
    import json
    from pathlib import Path
    from src.vllm_sim_cli import main as cli_main

    fix_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures"
    jsonl_trace = fix_dir / "bursty_agent_trace.jsonl"
    csv_trace = fix_dir / "skewed_rag_trace.csv"

    # 1. JSONL trace replay + calibration via CLI (non-self-generated bursty/skewed trace!)
    out_jsonl = tmp_path / "bursty_cal.json"
    rc = cli_main(
        [
            "--trace",
            str(jsonl_trace),
            "--gpu",
            "A100-80G",
            "--policy",
            "all",
            "--calibrate",
            "--json-out",
            str(out_jsonl),
            "--quiet",
        ]
    )
    assert rc == 0
    rep = json.loads(out_jsonl.read_text(encoding="utf-8"))
    assert rep["num_requests"] == 80
    assert rep["observed_telemetry_present"] is True
    cal = rep["calibration"]
    assert cal is not None
    # Calibration on independent analytical-model trace must genuinely improve fit over uncalibrated default!
    assert cal["post_calibration_mape_pct"] < cal["pre_calibration_mape_pct"]
    assert cal["post_calibration_mape_pct"] < 25.0
    for pol in VALID_POLICIES:
        assert rep["policies"][pol]["completed"] == 80
        assert rep["policies"][pol]["block_leaks"] == 0
        assert len(rep["policies"][pol]["trace_sha256"]) == 64

    # 2. CSV trace replay via benchmarks/run_vllm_sim_benchmark.py --trace subprocess
    out_csv = tmp_path / "rag_csv.json"
    proc = subprocess.run(
        [
            sys.executable,
            "benchmarks/run_vllm_sim_benchmark.py",
            "--trace",
            str(csv_trace),
            "--gpu",
            "A100-80G",
            "--policy",
            "cost_sla_adaptive",
            "--json-out",
            str(out_csv),
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI subprocess failed:\n{proc.stderr}"
    rep_csv = json.loads(out_csv.read_text(encoding="utf-8"))
    assert rep_csv["num_requests"] == 60
    assert rep_csv["format"] == "csv"
    assert rep_csv["policies"]["cost_sla_adaptive"]["completed"] == 60
    assert rep_csv["policies"]["cost_sla_adaptive"]["block_leaks"] == 0


def test_multimodel_calibrated_profiles_qwen3_8b_32b_llama70b_capacity_and_roofline() -> None:
    """Qwen3-8B, Qwen3-32B, and Llama-3.1-70B profiles enforce exact HBM capacity and monotonic step latency."""
    for m_name in ("Qwen3-8B", "Qwen3-32B", "Llama-3.1-70B"):
        assert m_name in MODEL_ARCHS
        assert m_name in MODEL_CALIBRATED_ROOFLINE_PROFILES
        prof = get_calibrated_model_profile(m_name)
        assert prof.model_name == m_name

    # Exact HBM feasibility gating: Llama-3.1-70B (~131.5 GiB FP16) cannot fit on 1x A100-80G, fits on 2x H100-80G / 4x A100-80G
    assert compute_kv_block_capacity(SimulationConfig(gpu_sku="A100-80G", model_name="Llama-3.1-70B", tp_degree=1)) == 0
    assert compute_kv_block_capacity(SimulationConfig(gpu_sku="H100-80G", model_name="Llama-3.1-70B", tp_degree=2)) > 200
    assert compute_kv_block_capacity(SimulationConfig(gpu_sku="A100-80G", model_name="Llama-3.1-70B", tp_degree=4)) > 15000
    # Qwen3-32B (~61.1 GiB FP16) cannot fit on 1x L40S-48G, fits on 1x Blackwell-96G and 2x A100-80G
    assert compute_kv_block_capacity(SimulationConfig(gpu_sku="L40S-48G", model_name="Qwen3-32B", tp_degree=1)) == 0
    assert compute_kv_block_capacity(SimulationConfig(gpu_sku="RTX-PRO-6000-Blackwell-96G", model_name="Qwen3-32B", tp_degree=1)) > 2000

    # Larger models strictly take longer per step on the same GPU & TP
    h100 = GPU_SKUS["H100-80G"]
    t_8b = estimate_step_time_ms(
        h100, MODEL_ARCHS["Qwen3-8B"], tp_degree=2, prefill_tokens=512, decode_tokens=16, kv_read_tokens=8192,
        attn_qkv_pairs=262144, active_seqs=17, params=get_calibrated_model_profile("Qwen3-8B").roofline_params,
    )
    t_32b = estimate_step_time_ms(
        h100, MODEL_ARCHS["Qwen3-32B"], tp_degree=2, prefill_tokens=512, decode_tokens=16, kv_read_tokens=8192,
        attn_qkv_pairs=262144, active_seqs=17, params=get_calibrated_model_profile("Qwen3-32B").roofline_params,
    )
    t_70b = estimate_step_time_ms(
        h100, MODEL_ARCHS["Llama-3.1-70B"], tp_degree=2, prefill_tokens=512, decode_tokens=16, kv_read_tokens=8192,
        attn_qkv_pairs=262144, active_seqs=17, params=get_calibrated_model_profile("Llama-3.1-70B").roofline_params,
    )
    assert t_8b < t_32b < t_70b


def test_disaggregated_pd_zero_leaks_determinism_kv_link_and_tpot_isolation() -> None:
    """Disaggregated PD simulator preserves 0 block leaks on both pools, SHA-256 determinism, and KV link physics."""
    reqs = generate_agentic_workload("long_context_rag_burst", n_requests=100, arrival_rate_rps=14.0, seed=4580)
    cfg_fast = DisaggregatedPDConfig(
        gpu_sku="A100-80G",
        model_name="Qwen3-8B",
        prefill_replicas=1,
        decode_replicas=1,
        tp_per_replica=1,
        kv_link_gbps=400.0,
        roofline_params=get_calibrated_model_profile("Qwen3-8B").roofline_params,
    )
    r1 = VllmDisaggregatedPDSimulator(cfg_fast).run(reqs)
    r2 = VllmDisaggregatedPDSimulator(cfg_fast).run(reqs)
    assert r1.feasible and r1.completed_requests == 100
    assert r1.prefill_block_leaks == 0 and r1.decode_block_leaks == 0 and r1.block_leaks == 0
    assert r1.trace_sha256 == r2.trace_sha256
    assert r1.mean_kv_transfer_ms > 0.35

    # Slower KV transfer link increases transfer latency monotonically without leaking blocks
    cfg_slow = DisaggregatedPDConfig(
        gpu_sku="A100-80G",
        model_name="Qwen3-8B",
        prefill_replicas=1,
        decode_replicas=1,
        tp_per_replica=1,
        kv_link_gbps=50.0,
        roofline_params=get_calibrated_model_profile("Qwen3-8B").roofline_params,
    )
    r_slow = VllmDisaggregatedPDSimulator(cfg_slow).run(reqs)
    assert r_slow.feasible and r_slow.block_leaks == 0
    assert r_slow.mean_kv_transfer_ms > r1.mean_kv_transfer_ms * 3.0

    # Iso-GPU comparison across Qwen3-8B, Qwen3-32B, and Llama-3.1-70B completes with 0 leaks
    comp = compare_colocated_vs_disaggregated_pd(
        reqs, gpu_sku="A100-80G", model_name="Qwen3-8B", prefill_replicas=1, decode_replicas=1, tp_per_replica=1
    )
    assert comp["zero_leaks_all_modes"] is True
    assert comp["disaggregated_pd"]["completed"] == 100
    assert comp["disaggregated_pd"]["tpot_p95_ms"] < comp["colocated_fcfs_chunked"]["tpot_p95_ms"]

    # Oversized model on insufficient TP returns feasible=False cleanly
    bad_pd = VllmDisaggregatedPDSimulator(
        DisaggregatedPDConfig(gpu_sku="A100-80G", model_name="Llama-3.1-70B", tp_per_replica=1)
    ).run(reqs[:5])
    assert not bad_pd.feasible and "insufficient_kv_blocks" in bad_pd.infeasible_reason


def test_trace_cli_multimodel_pd_compare_and_le_2pct_external_calibration(tmp_path) -> None:
    """CLI --trace with --model Qwen3-8B --pd-compare --calibrate achieves <=2% MAPE and 0 leaks on external fixture."""
    import json
    from pathlib import Path
    from src.vllm_sim_cli import main as cli_main

    fix_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures"
    out_json = tmp_path / "qwen3_pd_cal.json"
    rc = cli_main(
        [
            "--trace",
            str(fix_dir / "bursty_agent_trace.jsonl"),
            "--gpu",
            "A100-80G",
            "--model",
            "Qwen3-8B",
            "--policy",
            "cost_sla_adaptive",
            "--calibrate",
            "--pd-compare",
            "--pd-split",
            "1:1",
            "--json-out",
            str(out_json),
            "--quiet",
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["model_name"] == "Qwen3-8B"
    assert rep["calibration"]["post_calibration_mape_pct"] <= 2.0
    assert rep["policies"]["cost_sla_adaptive"]["block_leaks"] == 0
    assert rep["pd_comparison"] is not None
    assert rep["pd_comparison"]["zero_leaks_all_modes"] is True
    assert rep["pd_comparison"]["disaggregated_pd"]["completed"] == 80
    assert rep["pd_comparison"]["disaggregated_pd"]["block_leaks"] == 0



def test_invalid_configs_nan_arrivals_and_duplicate_request_ids_handled_safely(tmp_path) -> None:
    """Reject zero/NaN config & arrival params cleanly (no infinite loops) and disambiguate duplicate IDs."""
    from src.trace_loader import load_trace_file

    for bad_cfg in (
        SimulationConfig(tp_degree=0),
        SimulationConfig(block_size=0),
        SimulationConfig(max_num_seqs=0),
        SimulationConfig(max_num_batched_tokens=0),
        SimulationConfig(gpu_memory_utilization=float("nan")),
        SimulationConfig(gpu_memory_utilization=1.5),
    ):
        with pytest.raises(ValueError):
            VllmPagedSimulator(bad_cfg)

    for bad_pd in (
        DisaggregatedPDConfig(block_size=0),
        DisaggregatedPDConfig(prefill_max_batched_tokens=0),
        DisaggregatedPDConfig(decode_max_num_seqs=0),
        DisaggregatedPDConfig(kv_link_gbps=float("nan")),
        DisaggregatedPDConfig(kv_link_gbps=0.0),
    ):
        with pytest.raises(ValueError):
            VllmDisaggregatedPDSimulator(bad_pd)

    sim = VllmPagedSimulator(SimulationConfig())
    with pytest.raises(ValueError):
        sim.run([RequestSpec("nan_req", float("nan"), 32, 8)])
    with pytest.raises(ValueError):
        sim.run([RequestSpec("neg_req", 0.0, -4, 8)])

    # Duplicate request_ids in JSONL trace and direct simulator calls complete cleanly with 0 block leaks
    dup_trace = tmp_path / "dup_trace.jsonl"
    dup_trace.write_text(
        '{"request_id": "dup-1", "arrival_ms": 0, "prompt_tokens": 64, "output_tokens": 16, "prefix_id": "p0", "prefix_tokens": 32}\n'
        '{"request_id": "dup-1", "arrival_ms": 0, "prompt_tokens": 64, "output_tokens": 16, "prefix_id": "p0", "prefix_tokens": 32}\n',
        encoding="utf-8",
    )
    loaded = load_trace_file(dup_trace)
    assert len(loaded.requests) == 2
    assert len({r.request_id for r in loaded.requests}) == 2

    dup_direct = [
        RequestSpec("dup-1", 0.0, 64, 16, prefix_id="p0", prefix_tokens=32),
        RequestSpec("dup-1", 0.0, 64, 16, prefix_id="p0", prefix_tokens=32),
    ]
    res_col = sim.run(dup_direct)
    assert res_col.feasible and res_col.completed_requests == 2 and res_col.block_leaks == 0
    res_pd = VllmDisaggregatedPDSimulator(DisaggregatedPDConfig()).run(dup_direct)
    assert res_pd.feasible and res_pd.completed_requests == 2 and res_pd.block_leaks == 0
