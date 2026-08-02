#!/usr/bin/env bash
set -euo pipefail

oracle_prompt="$(<.oracle/gxtb-failure-reflection-reduction-prompt.md)"
npx -y @steipete/oracle \
  --engine browser \
  --model gpt-5.5-pro \
  --browser-model-strategy current \
  --browser-attachments always \
  --browser-archive never \
  --followup "gxtb-shared-panels-eigen" \
  --max-file-size-bytes 536870912 \
  --files-report \
  --timeout auto \
  --slug "gxtb-reflection-reduction-retry" \
  --write-output ".oracle/gxtb-failure-reflection-reduction-retry.md" \
  --prompt "$oracle_prompt"
