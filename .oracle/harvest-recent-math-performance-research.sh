#!/usr/bin/env bash
set -euo pipefail

npx -y @steipete/oracle session recent-math-performanc-research \
  --harvest \
  --write-output .oracle/recent-math-performance-research.md
