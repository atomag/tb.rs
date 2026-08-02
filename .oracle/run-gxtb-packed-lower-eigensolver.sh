#!/usr/bin/env bash
set -euo pipefail

oracle_prompt="$(<.oracle/gxtb-packed-lower-eigensolver-prompt.md)"
npx -y @steipete/oracle \
  --engine browser \
  --model gpt-5.5-pro \
  --browser-model-strategy current \
  --browser-attachments always \
  --browser-archive never \
  --followup "gxtb-parallel-overhead-audit" \
  --max-file-size-bytes 536870912 \
  --files-report \
  --timeout auto \
  --slug "gxtb-packed-lower-eigensolver" \
  --write-output ".oracle/gxtb-packed-lower-eigensolver.md" \
  --prompt "$oracle_prompt"
