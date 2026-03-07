#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORTRAN_BIN="$ROOT_DIR/tblite/build_shared/app/tblite"
FORTRAN_LIB_DIR="$ROOT_DIR/tblite/build_shared"
RUST_BIN="$ROOT_DIR/target/debug/ctb"
REPORT_DIR="$ROOT_DIR/reports"
REPORT_FILE="$REPORT_DIR/d4_parity_tio2_kmno4.md"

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

extract_fortran_term() {
  local label="$1"
  local file="$2"
  awk -v lbl="$label" '$1 == lbl && $2 == "energy" {print $(NF-1); exit}' "$file"
}

extract_dbg_value() {
  local field="$1"
  local file="$2"
  awk -v f="$field" '$1 == "DBG_CLASSICAL" {print $f; exit}' "$file"
}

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
      "$FORTRAN_BIN" run "$input" --method gfn2 --guess sad --json "$f_json" -v >"$f_log" 2>&1
  )

  (
    cd "$ROOT_DIR"
    CTB_DEBUG_CLASSICAL=1 \
      "$RUST_BIN" energy "$input" --method gfn2 --guess sad --output "$r_txt" >"$r_log" 2>&1
  )

  local f_total
  local f_rep
  local f_disp
  local r_total
  local r_rep
  local r_disp
  local r_classical
  local r_qnorm

  f_total="$(grep '"energy"' "$f_json" | head -n1 | sed -E 's/.*"energy":[[:space:]]*([^,]+).*/\1/')"
  f_rep="$(extract_fortran_term repulsion "$f_log")"
  f_disp="$(extract_fortran_term dispersion "$f_log")"

  r_total="$(grep '^total_energy_ha=' "$r_txt" | sed -E 's/total_energy_ha=//')"
  r_rep="$(extract_dbg_value 2 "$r_log")"
  r_disp="$(extract_dbg_value 3 "$r_log")"
  r_classical="$(extract_dbg_value 5 "$r_log")"
  r_qnorm="$(extract_dbg_value 6 "$r_log")"

  local d4_delta
  local d4_abs
  local rep_delta
  local total_delta
  d4_delta="$(awk -v r="$r_disp" -v f="$f_disp" 'BEGIN {printf "%.12f", r-f}')"
  d4_abs="$(awk -v d="$d4_delta" 'BEGIN {if (d<0) d=-d; printf "%.12f", d}')"
  rep_delta="$(awk -v r="$r_rep" -v f="$f_rep" 'BEGIN {printf "%.12f", r-f}')"
  total_delta="$(awk -v r="$r_total" -v f="$f_total" 'BEGIN {printf "%.12f", r-f}')"

  printf "| %s | %.12f | %.12f | %.12f | %.12f | %.12f | %.12f | %.12f | %.12f | %.12f |\n" \
    "$label" "$f_disp" "$r_disp" "$d4_delta" "$d4_abs" \
    "$f_rep" "$r_rep" "$rep_delta" "$total_delta" "$r_qnorm"
}

{
  echo "# D4 Term Parity (TiO2 + KMnO4)"
  echo
  echo "Fortran term = printed \`dispersion energy\` in verbose output."
  echo "Rust term = \`DBG_CLASSICAL\` dispersion component from \`CTB_DEBUG_CLASSICAL=1\`."
  echo
  echo "| System | Fortran D4 (Ha) | Rust D4 (Ha) | D4 Delta R-F (Ha) | |D4 Delta| (Ha) | Fortran Repulsion (Ha) | Rust Repulsion (Ha) | Rep Delta R-F (Ha) | Total Delta R-F (Ha) | Rust qnorm |"
  echo "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
  run_case "TiO2_rutile_PBC" "tests/parity_systems/TiO2_rutile.poscar"
  run_case "KMnO4_gas_phase" "tests/parity_systems/KMnO4.xyz"
} >"$REPORT_FILE"

echo "Wrote D4 parity report: $REPORT_FILE"
