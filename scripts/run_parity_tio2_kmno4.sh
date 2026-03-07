#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORTRAN_BIN="$ROOT_DIR/tblite/build_shared/app/tblite"
FORTRAN_LIB_DIR="$ROOT_DIR/tblite/build_shared"
RUST_BIN="$ROOT_DIR/target/debug/ctb"
REPORT_DIR="$ROOT_DIR/reports"
REPORT_FILE="$REPORT_DIR/tblite_parity_tio2_kmno4.md"

mkdir -p "$REPORT_DIR"

if [[ ! -x "$FORTRAN_BIN" ]]; then
  echo "Fortran tblite binary not found: $FORTRAN_BIN" >&2
  exit 1
fi

(
  cd "$ROOT_DIR"
  RUSTFLAGS='-Awarnings' cargo build -q -p ctb --bin ctb
)

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

run_case() {
  local label="$1"
  local input="$2"

  local f_json="$tmp_dir/${label}_fortran.json"
  local f_log="$tmp_dir/${label}_fortran.log"
  local r_txt="$tmp_dir/${label}_rust.txt"
  local r_log="$tmp_dir/${label}_rust.log"

  (
    cd "$ROOT_DIR"
    DYLD_LIBRARY_PATH="$FORTRAN_LIB_DIR" \
      "$FORTRAN_BIN" run "$input" --method gfn2 --guess sad --json "$f_json" -s >"$f_log" 2>&1
  )

  (
    cd "$ROOT_DIR"
    "$RUST_BIN" energy "$input" --method gfn2 --guess sad --output "$r_txt" >"$r_log" 2>&1
  )

  local f_energy
  local r_energy
  local r_converged
  local r_iterations
  f_energy="$(grep '"energy"' "$f_json" | head -n1 | sed -E 's/.*"energy":[[:space:]]*([^,]+).*/\1/')"
  r_energy="$(grep '^total_energy_ha=' "$r_txt" | sed -E 's/total_energy_ha=//')"
  r_converged="$(grep '^converged=' "$r_txt" | sed -E 's/converged=//')"
  r_iterations="$(grep '^iterations=' "$r_txt" | sed -E 's/iterations=//')"

  local delta
  local abs_delta
  delta="$(awk -v r="$r_energy" -v f="$f_energy" 'BEGIN {printf "%.12f", r-f}')"
  abs_delta="$(awk -v d="$delta" 'BEGIN {if (d<0) d=-d; printf "%.12f", d}')"

  printf "| %s | %.12f | %.12f | %.12f | %.12f | %s | %s |\n" \
    "$label" "$r_energy" "$f_energy" "$delta" "$abs_delta" "$r_converged" "$r_iterations"
}

{
  echo "# TiO2/KMnO4 GFN2-xTB Parity vs Fortran tblite"
  echo
  echo "| System | Rust ctb.rs (Ha) | Fortran tblite (Ha) | Delta Rust-Fortran (Ha) | |Delta| (Ha) | Rust Converged | Rust Iterations |"
  echo "| --- | ---: | ---: | ---: | ---: | :---: | ---: |"
  run_case "TiO2_rutile_PBC" "tests/parity_systems/TiO2_rutile.poscar"
  run_case "KMnO4_gas_phase" "tests/parity_systems/KMnO4.xyz"
} >"$REPORT_FILE"

echo "Wrote parity report: $REPORT_FILE"
