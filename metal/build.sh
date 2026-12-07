#!/bin/bash
# Builds loom-serve for macOS with the Metal backend.
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in cmake ninja python3 node corepack; do
  command -v "$tool" > /dev/null || { echo "Missing $tool. Run: brew install cmake ninja python node corepack"; exit 1; }
done
export COREPACK_ENABLE_DOWNLOAD_PROMPT=0
cmake -S . -B build/metal -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLIBHRX_BUILD=OFF -DAMDF_BUILD=OFF -DIREE_BUILD_TESTS=OFF \
  -DIREE_HAL_DRIVER_DEFAULTS=OFF -DIREE_HAL_DRIVER_METAL=ON -DIREE_HAL_DRIVER_TASK=ON \
  -DIREE_HAL_DRIVER_AMD=OFF -DIREE_HAL_DRIVER_AMD_GPU=OFF -DIREE_HAL_DRIVER_AMD_XDNA=OFF \
  -DLOOM_SERVE_IMAGE_INPUT=ON -DLOOM_IMPORT_CXX=ON -DLOOM_TARGET_DEFAULT=OFF -DLOOM_TARGET_ALL_METAL=ON -DLOOM_TARGET_ALL_AMD_GPU=ON
cmake --build build/metal --target loom-serve
echo "Built build/metal/loom/src/loom/tools/loom-serve/loom-serve"
