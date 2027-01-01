#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== Track 3.5 vLLM PagedAttention Simulator Verification ==="
echo "Root: $ROOT_DIR"
"$PYTHON_BIN" --version
"$PYTHON_BIN" -c "import numpy; print('NumPy:', numpy.__version__)"

echo "--- [1/5] Hygiene gate (no local home paths, no AppleDouble ._*) ---"
"$PYTHON_BIN" - <<'PY'
from pathlib import Path
import re
import sys

root = Path(".")
home_re = re.compile(r"/" + r"Users/[A-Za-z0-9._-]+/")
bad_paths = []
apple_junk = []
for p in root.rglob("*"):
    rel = p.relative_to(root)
    if any(part in {".git", "__pycache__", ".pytest_cache", "dist", "build"} for part in rel.parts):
        continue
    if p.name.startswith("._"):
        apple_junk.append(str(rel))
    if p.is_file() and p.suffix in {".py", ".md", ".sh", ".toml", ".json", ".txt", ".svg"}:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if home_re.search(txt):
            bad_paths.append(str(rel))

if apple_junk:
    print("FAIL: AppleDouble junk found:", apple_junk, file=sys.stderr)
    sys.exit(1)
if bad_paths:
    print("FAIL: Local home path found:", bad_paths, file=sys.stderr)
    sys.exit(1)
print("Hygiene OK: 0 AppleDouble, 0 local home paths.")
PY

echo "--- [2/5] Pytest suite ---"
PYTHONPATH=. OMP_NUM_THREADS=1 "$PYTHON_BIN" -m pytest -q

echo "--- [3/5] External --trace CLI ingestion, calibration & Disaggregated PD smoke ---"
PYTHONPATH=. OMP_NUM_THREADS=1 "$PYTHON_BIN" -m src.vllm_sim_cli \
    --trace benchmarks/fixtures/bursty_agent_trace.jsonl \
    --gpu A100-80G --model Qwen3-8B --policy all --calibrate --pd-compare --pd-split 1:1
PYTHONPATH=. OMP_NUM_THREADS=1 "$PYTHON_BIN" -m src.vllm_sim_cli \
    --trace benchmarks/fixtures/skewed_rag_trace.csv \
    --gpu A100-80G --model Qwen3-8B --policy cost_sla_adaptive --pd-compare --pd-split 1:1

echo "--- [4/5] 5,000-request determinism & zero-leak check ---"
PYTHONPATH=. OMP_NUM_THREADS=1 "$PYTHON_BIN" - <<'PY'
from benchmarks.run_vllm_sim_benchmark import run_5000_req_determinism_check

sc = run_5000_req_determinism_check()
assert sc["completed"] == 5000
assert sc["block_leaks"] == 0
assert sc["deterministic_sha256_match"] is True
print(
    f"5,000-req scale OK: leaks={sc['block_leaks']}, sha256={sc['trace_sha256'][:16]}..., "
    f"wall={sc['run1_wall_s']:.3f}s, SLA={sc['sla_attainment_pct']:.1f}%, cost=${sc['usd_per_1m_tokens']:.4f}/1M"
)
PY

echo "--- [5/5] Optional gitleaks check ---"
if command -v gitleaks >/dev/null 2>&1; then
    gitleaks detect --no-git --redact --source "$ROOT_DIR"
else
    echo "gitleaks not installed in this container; skipping optional check."
fi

echo "=== ALL TRACK 3.5 VLLM SIM CHECKS PASSED ==="
