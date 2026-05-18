#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

if [[ ! -d vendor ]]; then
  echo "vendor/ does not exist" >&2
  exit 1
fi

workdir="target/vendor-prune"
mkdir -p "$workdir"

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
      print name "-" version
    }
  }
' Cargo.lock | sort -u > "$workdir/keep.txt"

find vendor -mindepth 1 -maxdepth 1 -type d -exec basename {} \; \
  | sort > "$workdir/have.txt"

comm -23 "$workdir/have.txt" "$workdir/keep.txt" > "$workdir/remove.txt"

keep_count="$(comm -12 "$workdir/have.txt" "$workdir/keep.txt" | wc -l | tr -d ' ')"
remove_count="$(wc -l < "$workdir/remove.txt" | tr -d ' ')"

echo "Keeping $keep_count vendored packages."
echo "Pruning $remove_count vendored packages."

while IFS= read -r crate; do
  [[ -n "$crate" ]] || continue
  path="vendor/$crate"

  if [[ -n "$(git ls-files -- "$path")" ]]; then
    git rm -r -q -- "$path"
  fi

  # Clear ignored/untracked residue, for example vendored test_data directories
  # matched by this repository's test_*/ ignore rule.
  rm -rf "$path"
done < "$workdir/remove.txt"
