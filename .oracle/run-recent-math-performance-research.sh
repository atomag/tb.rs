#!/usr/bin/env bash
set -euo pipefail

oracle_prompt="$(<.oracle/recent-math-performance-research-prompt.md)"
npx -y @steipete/oracle \
  --engine browser \
  --model gpt-5.5-pro \
  --browser-model-strategy select \
  --browser-attachments always \
  --browser-archive never \
  --chatgpt-url "https://chatgpt.com/g/g-p-68c85554c2448191b5c8a2c53cc9a5ad-xtb/project" \
  --max-file-size-bytes 536870912 \
  --files-report \
  --timeout auto \
  --slug "recent-math-performance-research" \
  --write-output ".oracle/recent-math-performance-research.md" \
  --prompt "$oracle_prompt" \
  --file "release/ctb-rs-offline-oracle-source-2026-08-01.zip" \
  --file ".oracle/gxtb-parallel-overhead-audit.md" \
  --file ".oracle/gxtb-packed-lower-eigensolver.md" \
  --file ".oracle/gxtb-shared-panels-eigen-followup.md"
