#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
docker_host="${DOCKER_HOST:-unix:///Users/boyu/.colima/gxtb-x86/docker.sock}"
image_tag="gxtb-alignment-x86:nightly-2026-06-08"
dockerfile="$root/scripts/gxtb_alignment/Dockerfile.x86"

export DOCKER_HOST="$docker_host"
docker build --platform linux/amd64 --pull=false -f "$dockerfile" -t "$image_tag" "$root"
docker run --rm --platform linux/amd64 \
  -v "$root:/work" \
  -w /work \
  "$image_tag" \
  cargo +nightly-2026-06-08 build --locked --release -p tb-cli --bin tb \
    --target-dir /work/target/gxtb-x86

image_id="$(docker image inspect "$image_tag" --format '{{.Id}}')"
printf '%s\n' "$image_id"
