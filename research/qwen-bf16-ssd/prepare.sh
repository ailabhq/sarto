#!/usr/bin/env bash
# From the downloaded Source on the project SSD to the two GGUFs the benchmarks run, all on the SSD:
#   1. the drive's read speed, on Source shards read longest ago (readspeed.py);
#   2. the BF16 target without the MTP head, the MTP head at BF16, then the MTP head at Q8_0 — the same commands
#      as ggml-org's convert.log for ggml-org/Qwen3.8-27B-GGUF — each under run_convert.py's Monitor;
#   3. each GGUF compared with ggml-org's published file (compare_published.py).
# Steps already done (marker in results/) are skipped, so the script can be re-run after an interruption.
#
# Environment: MF_SSD (default /Volumes/SSD1/sarto), MF_PY (python with torch, gguf, psutil), MF_ROOT (llama.cpp build)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ssd=${MF_SSD:-/Volumes/SSD1/sarto}
py=${MF_PY:-$HOME/mf-bench/pack-venv/bin/python}
llama=${MF_ROOT:-$HOME/mf-bench}/llama.cpp
src=$ssd/src/qwen3.8-27b
gg=$ssd/gguf
pub=https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/resolve/c1869413dece09109e55b7dcc2c77ef382b0d0bd
res=$here/results
mkdir -p "$res" "$gg"

step() {  # name command...
  local name=$1; shift
  [ -f "$res/.done-$name" ] && return 0
  echo "$(date +%s) $name start"
  if "$@"; then touch "$res/.done-$name"; echo "$(date +%s) $name ok"; else echo "$(date +%s) $name FAILED"; exit 1; fi
}

step readspeed "$py" "$here/readspeed.py" "$res/readspeed.json" "$src"/model-0000{1,2,3,4,5,6}-of-00018.safetensors

step convert-bf16 "$py" "$here/run_convert.py" convert-bf16 7200 "$gg" -- \
  "$py" "$llama/convert_hf_to_gguf.py" "$src" --outtype bf16 --no-mtp --model-name Qwen3.8-27B --outfile "$gg/Qwen3.8-27B-BF16.gguf"
step convert-mtp-bf16 "$py" "$here/run_convert.py" convert-mtp-bf16 1800 "$gg" -- \
  "$py" "$llama/convert_hf_to_gguf.py" "$src" --outtype bf16 --mtp --model-name Qwen3.8-27B --outfile "$gg/mtp-Qwen3.8-27B-BF16.gguf"
step quantize-mtp-q8 "$py" "$here/run_convert.py" quantize-mtp-q8 900 "$gg" -- \
  "$llama/build/bin/llama-quantize" "$gg/mtp-Qwen3.8-27B-BF16.gguf" "$gg/mtp-Qwen3.8-27B-Q8_0.gguf" Q8_0

step compare-bf16 "$py" "$here/compare_published.py" "$gg/Qwen3.8-27B-BF16.gguf" "$pub/Qwen3.8-27B-BF16.gguf" "$res/compare-bf16.json"
step compare-mtp-q8 "$py" "$here/compare_published.py" "$gg/mtp-Qwen3.8-27B-Q8_0.gguf" "$pub/mtp-Qwen3.8-27B-Q8_0.gguf" "$res/compare-mtp-q8.json"
# Whole-file hash, against the published LFS sha256 (ee11e869…); also one full sequential read of the file.
step sha-bf16 bash -c "shasum -a 256 '$gg/Qwen3.8-27B-BF16.gguf' | cut -d' ' -f1 > '$res/sha256-bf16.txt'"
