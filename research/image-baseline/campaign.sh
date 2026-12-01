#!/usr/bin/env bash
# Every text-to-image config, then every editing config, each after the quiet gate and a purge. Configs with a
# result are skipped, so the campaign can be restarted. The editing input is klein-sdcpp-q8's first image.
# Environment: MF_IMG_ROOT (default ~/mf-bench/img), MF_PY (python with psutil, requests, pillow, numpy, gguf).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${MF_PY:-${MF_IMG_ROOT:-$HOME/mf-bench/img}/venv-harness/bin/python}
res=$here/results
run() {
  [ -f "$res/$1.json" ] && return 0
  echo "$(date +%s) $1"
  "$py" "$here/bench_img.py" "$1"
}
configs=(klein-sdcpp-q8 klein-sdcpp-q8-vaetile klein-sdcpp-q4 klein-mflux-q8 klein-mflux-q4 klein-comfy-q8 klein-diffusers-bf16
         qwen-sdcpp-q8 qwen-sdcpp-q8-vaetile qwen-sdcpp-q4 qwen-mflux-4bit qwen-mflux-8bit qwen-comfy-q8 qwen-diffusers-int8)
for c in "${configs[@]}"; do
  run "$c"
done
if [ ! -f "$here/inputs/edit-input.png" ]; then  # the first FLUX.2 [klein] sd.cpp Q8_0 image that exists
  mkdir -p "$here/inputs"
  for src in klein-sdcpp-q8 klein-sdcpp-q8-vaetile; do
    f="${MF_IMG_ROOT:-$HOME/mf-bench/img}/out/$src/1.png"
    [ -f "$f" ] && cp "$f" "$here/inputs/edit-input.png" && break
  done
fi
for c in "${configs[@]}"; do
  run "$c-edit"
done
echo "$(date +%s) campaign done"
