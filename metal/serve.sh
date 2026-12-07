#!/bin/bash
# Starts the server on http://127.0.0.1:8080.
# usage: metal/serve.sh [PRESET]
#   vision-mtp-32k   MTP drafting with 1-3 streams, 32k context (default)
#   vision-mtp-128k, vision-mtp-256k, vision-mtp-512k, vision-mtp (1M)   longer contexts
#   vision-metal     no MTP, 64k context
set -euo pipefail
cd "$(dirname "$0")/.."
exec build/metal/loom/src/loom/tools/loom-serve/loom-serve --device=metal --model=metal/qwen4-35b-a3b \
  --preset="${1:-vision-mtp-32k}" --pool_backing=fixed --listen="${LISTEN:-127.0.0.1:8080}"
