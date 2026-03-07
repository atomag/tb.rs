#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPARE_SCRIPT="$ROOT_DIR/scripts/compare_scf_cycles.py"
FORTRAN_BUILD_DIR="${FORTRAN_BUILD_DIR:-$ROOT_DIR/tblite/build_debug}"
REPORT_DIR="${REPORT_DIR:-$ROOT_DIR/reports/heavy_cycle_cases}"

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

run_case "Xe" "tests/parity_systems/Xe.xyz"
run_case "I2" "tests/parity_systems/I2.xyz"
run_case "XeF2" "tests/parity_systems/XeF2.xyz"
run_case "LaCl3" "tests/parity_systems/LaCl3.xyz"
run_case "LuF3" "tests/parity_systems/LuF3.xyz"
