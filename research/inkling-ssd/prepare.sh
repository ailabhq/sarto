#!/usr/bin/env bash
# From the downloaded Source on the project SSD to the GGUFs the benchmarks run, all on the SSD:
#   1. the exact native target: NVFP4 experts passed through as NVFP4, everything else as in the Source or exactly
#      upcast (`--outtype auto`, no `--fp8-as-q8`; needs llama.cpp >= 4c7344447, #33062). The DSpark head lives in
#      its own mtp.safetensors, which only `--dspark` reads (Inkling's converter rejects `--no-mtp`);
#   2. the DSpark draft head (mtp.safetensors) at BF16, then quantized to Q8_0 (a quantized draft is allowed);
#   3. each file's sha256 and tensor-type summary.
# Each step runs under run_convert.py's Monitor. Steps already done (marker in results/) are skipped.
#
# Environment: MF_SSD (default /Volumes/SSD1/sarto), MF_PY (python with torch, numpy, psutil), MF_LLAMA (llama.cpp tree)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ssd=${MF_SSD:-/Volumes/SSD1/sarto}
py=${MF_PY:-$HOME/mf-bench/pack-venv/bin/python}
llama=${MF_LLAMA:-$HOME/mf-bench/llama.cpp-master}
src=$ssd/src/inkling-2-mini
gg=$ssd/gguf
res=$here/results
mkdir -p "$res" "$gg"

step() {  # name command...
  local name=$1; shift
  [ -f "$res/.done-$name" ] && return 0
  echo "$(date +%s) $name start"
  if "$@"; then touch "$res/.done-$name"; echo "$(date +%s) $name ok"; else echo "$(date +%s) $name FAILED"; exit 1; fi
}

step convert-native "$py" "$here/run_convert.py" convert-native 7200 "$gg" -- \
  "$py" "$llama/convert_hf_to_gguf.py" "$src" --outtype auto --model-name Inkling-2-Mini --outfile "$gg/Inkling-2-Mini-native.gguf"
step convert-dspark-bf16 "$py" "$here/run_convert.py" convert-dspark-bf16 1800 "$gg" -- \
  "$py" "$llama/convert_hf_to_gguf.py" "$src" --outtype bf16 --dspark --model-name Inkling-2-Mini --outfile "$gg/dspark-Inkling-2-Mini-BF16.gguf"
step quantize-dspark-q8 "$py" "$here/run_convert.py" quantize-dspark-q8 900 "$gg" -- \
  "$llama/build/bin/llama-quantize" "$gg/dspark-Inkling-2-Mini-BF16.gguf" "$gg/dspark-Inkling-2-Mini-Q8_0.gguf" Q8_0

for f in Inkling-2-Mini-native dspark-Inkling-2-Mini-Q8_0; do
  step "sha-$f" bash -c "shasum -a 256 '$gg/$f.gguf' | cut -d' ' -f1 > '$res/sha256-$f.txt'"
  step "header-$f" bash -c "PYTHONPATH='$llama/gguf-py' '$py' '$here/gguf_header.py' '$gg/$f.gguf' > '$res/header-$f.json'"
done
echo "$(date +%s) prepare done"
