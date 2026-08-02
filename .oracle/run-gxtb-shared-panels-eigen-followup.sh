#!/usr/bin/env bash
set -euo pipefail

oracle_prompt="$(<.oracle/gxtb-shared-panels-eigen-followup-prompt.md)"
npx -y @steipete/oracle \
  --engine browser \
  --model gpt-5.5-pro \
  --browser-model-strategy current \
  --browser-attachments always \
  --browser-archive never \
  --followup "gxtb-packed-lower-eigensolve" \
  --max-file-size-bytes 536870912 \
  --files-report \
  --timeout auto \
  --slug "gxtb-shared-panels-eigen" \
  --write-output ".oracle/gxtb-shared-panels-eigen-followup.md" \
  --prompt "$oracle_prompt"
