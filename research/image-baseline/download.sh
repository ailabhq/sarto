#!/usr/bin/env bash
# Downloads every build the image baseline runs, pinned to the Hub commits read on 2026-12-01, onto the project SSD.
# Environment: MF_IMG_MODELS (default /Volumes/SSD1/sarto/img/models).
set -euo pipefail
dst=${MF_IMG_MODELS:-/Volumes/SSD1/sarto/img/models}
mkdir -p "$dst"
get() {  # repo revision files...
  local repo=$1 rev=$2; shift 2
  echo "$(date +%s) $repo@$rev $*"
  hf download "$repo" "$@" --revision "$rev" --local-dir "$dst/$repo" > /dev/null
}

# FLUX.2 [klein] 4B
get unsloth/FLUX.2-klein-4B-GGUF a09d5bb51ac4000ccd9643d10e9db3ed14200508 flux-2-klein-4b-Q8_0.gguf flux-2-klein-4b-Q4_K_M.gguf
get unsloth/Qwen3-4B-GGUF 22c9fc8a8c7700b76a1789366280a6a5a1ad1120 Qwen3-4B-Q8_0.gguf Qwen3-4B-Q4_K_M.gguf
get Comfy-Org/flux2-klein-4B 5b3abca5c0dc1ecd4eaf3340868d09063fc1c965 split_files/vae/flux2-vae.safetensors
get mflux-community/flux2-klein-4b-mflux-q8 755dc213d6767d4a4eae9291dd3f6e829454177e
get mflux-community/flux2-klein-4b-mflux-q4 794cd159538149ad9830848508c31f0ea7088e58
get black-forest-labs/FLUX.2-klein-4B e7b7dc27f91deacad38e78976d1f2b499d76a294 --exclude flux-2-klein-4b.safetensors

# Qwen-Image-2.1-Turbo
get unsloth/Qwen-Image-2.1-Turbo-GGUF bd53e520a64472adaff780da0b2f2d7eb1605e30 qwen-image-2.1-turbo-Q8_0.gguf qwen-image-2.1-turbo-Q4_K_M.gguf
get Qwen/Qwen3-VL-8B-Instruct-GGUF f982a07559d4a2f6c8744d840bf6fccab30eea96 Qwen3VL-8B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-8B-Instruct-F16.gguf
get Comfy-Org/Qwen-Image-2.1 aacf31a6d48e707f352ecba714cee0680da3479b vae/qwen_image_2.1_vae_bf16.safetensors text_encoders/qwen3vl_8b_w4a8.safetensors
get OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit 972ad82377ce1190b64256d35966108c500075df
get OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit b03f3e21956b3f492f59f16299ec901c237bbc4e
# The Source, for the diffusers control (optimum-quanto int8 at load). diffusers' GGUF loader can't run unsloth's
# Qwen GGUF: it keeps the BF16 norm weights as raw bytes (4096 BF16 values read as 8192).
get Qwen/Qwen-Image-2.1-Turbo fc13ba1986fcb905854dc8de2f52eee395f49b5b
echo "$(date +%s) done"
