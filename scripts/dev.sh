#!/usr/bin/env sh
# Linux/macOS helper: runs any make target inside the cross-compile container.
# Usage:  ./scripts/dev.sh run-hello
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE=quake-edge-dev
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -t "$IMAGE" "$ROOT/docker"
docker run --rm -v "$ROOT:/work" "$IMAGE" make "${@:-all}"
