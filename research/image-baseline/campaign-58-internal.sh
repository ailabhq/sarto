#!/usr/bin/env bash
# The remaining runs with the weights on the internal disk: the external USB SSD detached three times under
# sustained --mmap reads (sd-server died with SIGBUS). The internal disk has room for about 15 GB of weights at a
# time, so the runs go in three phases, each staging only the files it needs; everything staged is deleted at the end.
# Environment: MF_IMG_MODELS_SRC (default /Volumes/SSD1/sarto/img/models), MF_IMG_ROOT (default ~/mf-bench/img).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${MF_IMG_MODELS_SRC:-/Volumes/SSD1/sarto/img/models}
export MF_IMG_MODELS=${MF_IMG_ROOT:-$HOME/mf-bench/img}/models-internal
export MF_RESULTS_PREFIX=internal-
Q8=unsloth/Qwen-Image-2.1-Turbo-GGUF/qwen-image-2.1-turbo-Q8_0.gguf
Q4=unsloth/Qwen-Image-2.1-Turbo-GGUF/qwen-image-2.1-turbo-Q4_K_M.gguf
TE=Qwen/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q4_K_M.gguf
TE3=unsloth/Qwen3-VL-8B-Instruct-GGUF/Qwen3-VL-8B-Instruct-Q3_K_M.gguf
VAE=Comfy-Org/Qwen-Image-2.1/vae/qwen_image_2.1_vae_bf16.safetensors
V16=Qwen/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-F16.gguf
V8=Qwen/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf
stage() {  # exactly these files, nothing else
  rm -rf "$MF_IMG_MODELS"
  for f in "$@"; do
    mkdir -p "$MF_IMG_MODELS/$(dirname "$f")"
    cp "$src/$f" "$MF_IMG_MODELS/$f" || exit 1
  done
  echo "$(date +%s) staged $(du -sh "$MF_IMG_MODELS" | cut -f1); internal disk free $(df -h / | awk 'NR==2 {print $4}')"
}
stage $Q8 $TE $VAE $V16 $V8
"$here/campaign-58.sh" patched m58-q8-disk m58-q8-disk-edit m58-q8-disk-nopc-edit m58-q8-disk-nopc-edit-v8 m58-q8-tecpu-disk
"$here/campaign-58.sh" stock m58-q8-disk m58-q8
stage $Q8 $TE3 $VAE
"$here/campaign-58.sh" patched m58-q8-te3-disk
stage $Q4 $TE $VAE $V16 $V8
"$here/campaign-58.sh" patched m58-q4-disk-nopc-edit m58-q4-disk-nopc-edit-v8
rm -rf "$MF_IMG_MODELS"
echo "$(date +%s) removed staged weights; internal disk free $(df -h / | awk 'NR==2 {print $4}')"
