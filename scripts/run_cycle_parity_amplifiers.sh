#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPARE_SCRIPT="$ROOT_DIR/scripts/compare_scf_cycles.py"
FORTRAN_BUILD_DIR="${FORTRAN_BUILD_DIR:-$ROOT_DIR/tblite/build_debug}"
REPORT_DIR="${REPORT_DIR:-$ROOT_DIR/reports/amplifier_cycle_cases}"

mkdir -p "$REPORT_DIR"

extra_args=()
if [[ "${SKIP_RUST_BUILD:-0}" == "1" ]]; then
  extra_args+=(--skip-rust-build)
fi

run_case() {
  local label="$1"
  local input="$2"
  local output="$REPORT_DIR/${label}.md"

  python3 "$COMPARE_SCRIPT" "$ROOT_DIR/$input" \
    --label "$label" \
    --method gfn2 \
    --guess sad \
    --phase pre_mix \
    --fortran-build-dir "$FORTRAN_BUILD_DIR" \
    --fortran-solver gvr \
    --output "$output" \
    "${extra_args[@]}"

  echo "Wrote $output"
}

run_case "H4_square" "tests/parity_systems/H4_square.xyz"
run_case "BF3" "tests/parity_systems/BF3.xyz"
run_case "CO2" "tests/parity_systems/CO2.xyz"
run_case "SiH4" "tests/parity_systems/SiH4.xyz"
