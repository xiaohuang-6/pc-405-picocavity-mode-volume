#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

TMP_BIN="$(mktemp /tmp/pc405_hdm_XXXXXX)"
TMP_SOL="$(mktemp /tmp/pc405_sol_XXXXXX.json)"
trap 'rm -f "$TMP_BIN" "$TMP_SOL"' EXIT

# 1. Exact SymPy proofs
python3 -B src/symbolic_proofs.py

# 2. 110-dps outward-rounded Arb certifications
python3 -B src/arb_certify.py

# 3. Compile and double-replay zero-dependency ISO C++17 solver
g++ -O2 -std=c++17 -Wall -Wextra -o "$TMP_BIN" src/hdm_sphere_solver.cpp -lm
"$TMP_BIN" data/solver_results.json
"$TMP_BIN" "$TMP_SOL" >/dev/null
cmp -s data/solver_results.json "$TMP_SOL"
echo "CPP_REPLAY_BYTE_IDENTICAL=OK"

# 4. Errata-notes schema check & 7 standalone math checks (no source-quote matching)
python3 -B src/validate_errata.py

# 5. Tamper tests (18/18) — run only when manifest.json exists
if [[ -f manifest.json ]]; then
  python3 -B src/tamper_test.py
fi

# 6. Hygiene checks: zero .pyc files and zero local path / credential leaks
PYC_COUNT="$(find "$ROOT" -name '*.pyc' -not -path '*/.git/*' | wc -l | tr -d ' ')"
LEAK_HITS="$((grep -rE '(/pscratch/|/global/homes/|/global/cfs/|ghp_|github_pat_|xhuang6@)' "$ROOT" --exclude-dir=.git --exclude='verify.sh' --exclude='tamper_test.py' || true) | wc -l | tr -d ' ')"
echo "PYC_COUNT=${PYC_COUNT}"
echo "LEAK_HITS=${LEAK_HITS}"
test "$PYC_COUNT" -eq 0
test "$LEAK_HITS" -eq 0
echo "VERIFY_STATUS=PASS"
