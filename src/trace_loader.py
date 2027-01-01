"""External vLLM / OpenAI / BurstGPT trace loader (JSONL & CSV) for Track 3.5.

Ingests real or external serving traces in JSONL or CSV format into `RequestSpec`
records while strictly separating any observed ground-truth serving telemetry
(`ttft_ms`, `tpot_ms`, `e2e_ms`) into an isolated `ObservedTraceTelemetry` object
so policy scheduling decisions remain 100% causal and zero-leakage.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.vllm_paged_simulator import ReferenceTrace, RequestSpec, SimulationConfig


@dataclass(frozen=True)
class ObservedTraceTelemetry:
    """Aggregated observed server latencies extracted strictly outside policy inputs."""

    n_with_ttft: int
    n_with_tpot: int
    measured_ttft_p50_ms: float | None
    measured_ttft_p95_ms: float | None
    measured_tpot_p50_ms: float | None
    measured_tpot_p95_ms: float | None
    measured_throughput_tps: float | None

    @property
    def can_calibrate(self) -> bool:
        return (
            self.measured_ttft_p50_ms is not None
            and self.measured_ttft_p95_ms is not None
            and self.measured_tpot_p50_ms is not None
            and self.measured_tpot_p95_ms is not None
            and self.measured_throughput_tps is not None
            and self.measured_throughput_tps > 0.0
        )


@dataclass(frozen=True)
class LoadedTrace:
    """Normalized request stream plus optional observed telemetry from an external trace file."""

    source_name: str
    format_kind: str  # "jsonl" | "csv"
    requests: tuple[RequestSpec, ...]
    observed: ObservedTraceTelemetry

    def to_reference_trace(self, config: SimulationConfig) -> ReferenceTrace:
        """Convert to a `ReferenceTrace` when observed latency/throughput telemetry is present."""
        if not self.observed.can_calibrate:
            raise ValueError(
                f"Trace {self.source_name!r} lacks complete observed telemetry "
                "(requires ttft_ms and tpot_ms observations for roofline calibration)."
            )
        assert self.observed.measured_ttft_p50_ms is not None
        assert self.observed.measured_ttft_p95_ms is not None
        assert self.observed.measured_tpot_p50_ms is not None
        assert self.observed.measured_tpot_p95_ms is not None
        assert self.observed.measured_throughput_tps is not None
        return ReferenceTrace(
            trace_name=self.source_name,
            config=config,
            requests=self.requests,
            measured_ttft_p50_ms=self.observed.measured_ttft_p50_ms,
            measured_ttft_p95_ms=self.observed.measured_ttft_p95_ms,
            measured_tpot_p50_ms=self.observed.measured_tpot_p50_ms,
            measured_tpot_p95_ms=self.observed.measured_tpot_p95_ms,
            measured_throughput_tps=self.observed.measured_throughput_tps,
        )


def _lookup(row: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    lower_map = {str(k).strip().lower(): v for k, v in row.items()}
    for k in keys:
        lk = k.lower()
        if lk in lower_map and lower_map[lk] not in (None, ""):
            return lower_map[lk]
    return default


def _parse_int(val: Any, field_name: str, row_idx: int) -> int:
    try:
        iv = int(round(float(val)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Row {row_idx}: invalid integer for {field_name!r}: {val!r}") from exc
    return iv


def _parse_opt_float(val: Any) -> float | None:
    if val in (None, ""):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if np.isfinite(fv) and fv >= 0.0 else None


def _normalize_rows(
    raw_rows: Sequence[Mapping[str, Any]],
    source_name: str,
    format_kind: str,
) -> LoadedTrace:
    if not raw_rows:
        raise ValueError(f"Trace {source_name!r} contains 0 request records")

    parsed: list[tuple[str, float, int, int, str, int, int, float | None, float | None, float | None]] = []
    seen_ids: dict[str, int] = {}
    for idx, row in enumerate(raw_rows, start=1):
        base_rid = str(_lookup(row, ("request_id", "req_id", "id"), f"req-{idx:05d}")).strip()
        if not base_rid:
            base_rid = f"req-{idx:05d}"
        cnt = seen_ids.get(base_rid, 0) + 1
        seen_ids[base_rid] = cnt
        if cnt == 1:
            rid = base_rid
        else:
            rid = f"{base_rid}#{cnt}"
            while rid in seen_ids:
                cnt += 1
                rid = f"{base_rid}#{cnt}"
            seen_ids[base_rid] = cnt
            seen_ids[rid] = 1

        # Timestamp / arrival handling (supports ms or seconds)
        arr_ms_raw = _lookup(row, ("arrival_ms", "timestamp_ms", "submit_ms"))
        if arr_ms_raw is not None:
            arr_ms = float(arr_ms_raw)
        else:
            arr_s_raw = _lookup(row, ("arrival_s", "timestamp", "timestamp_s", "time_s", "arrival_time"))
            if arr_s_raw is None:
                arr_ms = float((idx - 1) * 50.0)
            else:
                arr_ms = float(arr_s_raw) * 1000.0
        if not np.isfinite(arr_ms):
            raise ValueError(f"Row {idx}: non-finite arrival timestamp")

        pt_raw = _lookup(row, ("prompt_tokens", "input_tokens", "request tokens", "prompt_len", "context_tokens"))
        ot_raw = _lookup(row, ("output_tokens", "completion_tokens", "response tokens", "output_len", "gen_tokens"))
        if pt_raw is None or ot_raw is None:
            raise ValueError(
                f"Row {idx}: missing required token count fields (prompt_tokens/input_tokens and output_tokens/completion_tokens)"
            )
        prompt_tokens = _parse_int(pt_raw, "prompt_tokens", idx)
        output_tokens = _parse_int(ot_raw, "output_tokens", idx)
        if prompt_tokens <= 0 or output_tokens <= 0:
            raise ValueError(
                f"Row {idx}: prompt_tokens ({prompt_tokens}) and output_tokens ({output_tokens}) must be positive"
            )

        prefix_id = str(_lookup(row, ("prefix_id", "session_id", "system_prompt_id", "prefix id"), "") or "").strip()
        prefix_raw = _lookup(row, ("prefix_tokens", "shared_prefix_tokens", "prefix tokens"), 0)
        prefix_tokens = max(0, min(prompt_tokens, _parse_int(prefix_raw, "prefix_tokens", idx)))
        if not prefix_id:
            prefix_tokens = 0
        priority = _parse_int(_lookup(row, ("priority",), 0), "priority", idx)

        # Strictly isolated observed server telemetry (NEVER fed into simulator policy decisions)
        obs_ttft = _parse_opt_float(_lookup(row, ("ttft_ms", "observed_ttft_ms", "first_token_ms")))
        obs_tpot = _parse_opt_float(_lookup(row, ("tpot_ms", "observed_tpot_ms", "itl_ms")))
        obs_e2e = _parse_opt_float(_lookup(row, ("e2e_ms", "latency_ms", "observed_e2e_ms")))
        if obs_e2e is None and obs_ttft is not None and obs_tpot is not None:
            obs_e2e = obs_ttft + max(0, output_tokens - 1) * obs_tpot

        parsed.append((rid, arr_ms, prompt_tokens, output_tokens, prefix_id, prefix_tokens, priority, obs_ttft, obs_tpot, obs_e2e))

    # Rebase timestamps so earliest arrival starts at 0.0 ms and sort stably by (arrival_ms, request_id)
    min_arr = min(r[1] for r in parsed)
    parsed.sort(key=lambda r: (r[1], r[0]))

    requests: list[RequestSpec] = []
    ttft_vals: list[float] = []
    tpot_vals: list[float] = []
    obs_finish_ms: list[float] = []
    total_tokens = 0

    for rid, arr_ms, pt, ot, pid, ptok, prio, ottft, otpot, oe2e in parsed:
        rel_arr = max(0.0, arr_ms - min_arr)
        requests.append(
            RequestSpec(
                request_id=rid,
                arrival_ms=rel_arr,
                prompt_tokens=pt,
                output_tokens=ot,
                prefix_id=pid,
                prefix_tokens=ptok,
                priority=prio,
            )
        )
        total_tokens += pt + ot
        if ottft is not None:
            ttft_vals.append(ottft)
        if otpot is not None:
            tpot_vals.append(otpot)
        if oe2e is not None:
            obs_finish_ms.append(rel_arr + oe2e)

    ttft_p50 = float(np.percentile(ttft_vals, 50)) if ttft_vals else None
    ttft_p95 = float(np.percentile(ttft_vals, 95)) if ttft_vals else None
    tpot_p50 = float(np.percentile(tpot_vals, 50)) if tpot_vals else None
    tpot_p95 = float(np.percentile(tpot_vals, 95)) if tpot_vals else None

    obs_tps: float | None = None
    if obs_finish_ms:
        makespan_s = max(obs_finish_ms) / 1000.0
        if makespan_s > 1e-6:
            obs_tps = float(total_tokens) / makespan_s

    return LoadedTrace(
        source_name=source_name,
        format_kind=format_kind,
        requests=tuple(requests),
        observed=ObservedTraceTelemetry(
            n_with_ttft=len(ttft_vals),
            n_with_tpot=len(tpot_vals),
            measured_ttft_p50_ms=ttft_p50,
            measured_ttft_p95_ms=ttft_p95,
            measured_tpot_p50_ms=tpot_p50,
            measured_tpot_p95_ms=tpot_p95,
            measured_throughput_tps=obs_tps,
        ),
    )


def load_trace_file(path: Path | str) -> LoadedTrace:
    """Load an external vLLM / OpenAI / BurstGPT trace from a `.jsonl`, `.ndjson`, or `.csv` file."""
    fp = Path(path)
    if not fp.exists():
        raise FileNotFoundError(f"Trace file not found: {fp}")
    suffix = fp.suffix.lower()

    if suffix in (".jsonl", ".ndjson"):
        rows: list[Mapping[str, Any]] = []
        with fp.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSON at line {line_no} of {fp.name}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Line {line_no} of {fp.name}: expected JSON object")
                rows.append(obj)
        return _normalize_rows(rows, source_name=fp.name, format_kind="jsonl")

    if suffix == ".csv":
        with fp.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"CSV trace {fp.name!r} has no header row")
            rows = [dict(r) for r in reader]
        return _normalize_rows(rows, source_name=fp.name, format_kind="csv")

    raise ValueError(f"Unsupported trace extension {suffix!r} for {fp.name}; expected .jsonl, .ndjson, or .csv")
