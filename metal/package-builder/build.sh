#!/bin/bash
# Rebuilds the Metal package from the original AMD one (huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom).
# usage: build.sh ORIGINAL_PACKAGE OUTPUT_PACKAGE
set -euo pipefail
SOURCE=$(cd "$1" && pwd)
mkdir -p "$(dirname "$2")"
OUT=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
cd "$(dirname "$0")"
exec python3 make_pkg_metal.py "$SOURCE" "$OUT" \
  --metal-moe-rowdot --metal-gemm-1x1 --metal-attn-tensor-ops --metal-moe-stga --metal-shared-tensor-ops \
  --metal-qnr-1x1 --metal-index-tensor-ops --metal-kv-tensor-ops --metal-gdn-recur-r1w8 --metal-dec-tops \
  --metal-hc-up-1x1 --metal-route-split --metal-hc-moe-combine --metal-qsa-partial-split \
  --metal-no-verify-timestamps --metal-stage-seq --metal-hc-down-splitk-r1s8 --metal-ple-device \
  --metal-ple-device-unsplit --metal-shared-splitk --metal-moe-stgh-noq6 --metal-gdn-chunked-tf32 --metal-rows16 \
  --metal-q8-qx-pf2 --metal-route-tops --metal-ba-tops --metal-moe-nocvt --metal-q8-grp-pf2 --metal-attn-b256 \
  --metal-gemm-pf2 --metal-hc-up-pf2 --metal-qsa-pf2 --metal-shared-pf2 --metal-hc-up-kloop --mtp-3-streams \
  --metal-hc-down-one-pf --metal-moe-mg-gate-sb --metal-gdn-slab --metal-gemm-grp --metal-hc-up-stage-reg \
  --metal-moe-mg-down-sb7 --metal-mtp-warm-dp3 --metal-draft-route --metal-head-up-bfly --metal-hc-up-live \
  --metal-vision-tops --metal-qsa-score-tops --metal-moe-mg-m16 --metal-moe-mg-inv --metal-hc-down-i16 \
  --isolate-requests --metal-mtp-project-tops --short-prompts --metal-q8-fine --metal-mtp-propose-dp3 \
  --metal-mtp-head-rows --mtp-5-streams --metal-ffn-overlap
