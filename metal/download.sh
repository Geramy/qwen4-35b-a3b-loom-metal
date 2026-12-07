#!/bin/bash
# Downloads the model weights (39 GB) and checks them. Safe to rerun: it resumes.
set -euo pipefail
cd "$(dirname "$0")/qwen4-35b-a3b/parameter"
BASE=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/0813a7b787906bca5b033be7a99fc952497374c5
fetch() {  # remote path, size in bytes, sha256
  local file size
  file=$(basename "$1")
  size=$(stat -f %z "$file" 2> /dev/null || echo 0)
  if [ "$size" != "$2" ]; then
    echo "Downloading $file"
    curl -fL --retry 5 -C - -o "$file" "$BASE/$1"
  fi
  echo "Checking $file"
  echo "$3  $file" | shasum -a 256 -c -
}
fetch UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 24719106144 c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8
fetch UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf 11520258240 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
fetch MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf 2006805984 397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89
fetch mmproj-BF16.gguf 902822144 db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e
echo "All weights are in place."
