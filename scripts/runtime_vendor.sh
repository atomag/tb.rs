#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

src="${1:-vendor}"
dst="${2:-vendor-runtime}"

if [[ "$src" == "$dst" ]]; then
  echo "runtime vendor destination must differ from source vendor" >&2
  exit 1
fi

if [[ ! -d "$src" ]]; then
  echo "$src does not exist" >&2
  exit 1
fi

tmp="target/vendor-runtime"
rm -rf "$tmp"
mkdir -p "$tmp"

cargo metadata --locked --offline --format-version 1 --no-deps >/dev/null

awk '
  /^\[\[package\]\]/ {
    name = ""
    version = ""
    next
  }
  $1 == "name" && $2 == "=" {
    name = $3
    gsub(/"/, "", name)
    next
  }
  $1 == "version" && $2 == "=" {
    version = $3
    gsub(/"/, "", version)
    if (name != "") {
      if (name == "algebra" || name == "integral" || name == "dftd4" || name == "mctc" || name == "tb" || name == "tblite") {
        next
      }
      print name "-" version
    }
  }
' Cargo.lock | sort -u > "$tmp/keep.txt"

rm -rf "$dst"
mkdir -p "$dst"
(
  cd "$src"
  tar cf - .
) | (
  cd "$dst"
  tar xf -
)

find "$dst" -mindepth 1 -maxdepth 1 -type d -exec basename {} \; \
  | sort > "$tmp/have.txt"

comm -23 "$tmp/have.txt" "$tmp/keep.txt" > "$tmp/remove.txt"

while IFS= read -r crate; do
  [[ -n "$crate" ]] || continue
  rm -rf "$dst/$crate"
done < "$tmp/remove.txt"

kept="$(wc -l < "$tmp/keep.txt" | tr -d ' ')"
removed="$(wc -l < "$tmp/remove.txt" | tr -d ' ')"
size="$(du -sh "$dst" | awk "{print \$1}")"

echo "Runtime vendor scope: Cargo.lock registry packages"
echo "Kept $kept registry packages; removed $removed package directories."
echo "Runtime vendor size: $size"
echo
echo "Build with:"
echo "cargo build --locked --offline --config 'source.vendored-sources.directory=\"$dst\"' --release -p tb-cli --bin tb"
