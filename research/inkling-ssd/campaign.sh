#!/usr/bin/env bash
# The Inkling 2 Mini runs at Source precision, in order: single stream (batched-bench and llama-server, with and
# without DSpark drafting), batched decode at several sequence counts, the best predicted point (N = 11, k = 4),
# then the prefill-only scoring pass over the draft Inkling Reference pack.
#
# Placement ($place): every layer on the GPU except the routed experts, which stay memory-mapped from the GGUF
# (--cpu-moe) and reach Metal through llama.cpp's MoE cache. --moe-cache-cpu-share 0 uploads every miss instead of
# computing it on the CPU, whose NVFP4 path quantizes activations to Q8_0; ubatches above the cache's 32 tokens are
# offloaded to Metal whole (op offload, GGML_OP_OFFLOAD_MIN_BATCH 32). So no NVFP4 expert runs on the CPU.
# The op offload's staging takes ~5.9 GiB of Metal memory whatever the ubatch, so -ub 512 (prefill is read-bound
# anyway: one pass over all experts per ubatch). The cache gets 1 GiB (180 NVFP4 slots for 44 layer passes, 15 BF16
# slots for 4 layers; its minimum is 8 slots a group, ~0.5 GiB): with 2 GiB, the DSpark draft's context does not fit
# on Metal. s-n1-k0-c2g is the same single stream with 2 GiB. From N = 4 on, the KV cache is in host memory (-nkvo,
# still F16): N 8K sequences of KV do not fit on Metal beside the staging.
#
# Runs with a result are skipped; a run that lost the volume lands in results/lost/ and the list is walked again.
# Environment: MF_PY, MF_LLAMA (llama.cpp tree, >= 4c7344447), MF_PACKS (research/draft-packs checkout).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${MF_PY:-$HOME/mf-bench/pack-venv/bin/python}
export MF_OUT=$here/results
export MF_LLAMA=${MF_LLAMA:-$HOME/mf-bench/llama.cpp-master}
gguf=/Volumes/SSD1/sarto/gguf/Inkling-2-Mini-native.gguf
export MF_MODEL=$gguf
place=(--cpu-moe --moe-cache-mib 1024 --moe-cache-cpu-share 0)
wait_volume() {
  until [ -f "$gguf" ]; do echo "$(date +%s) waiting for $gguf"; sleep 60; done
}
run() {  # name kind args...
  local name=$1; shift
  [ -f "$MF_OUT/$name.json" ] && return 0
  wait_volume
  echo "$(date +%s) $name"
  "$py" "$here/run_inkling.py" "$1" "$name" --ngl 999 "${@:2}" "${place[@]}"
}

for pass in 1 2 3; do
  run s-n1-k0 server 1 0 64 --ub 512 --planned 1800 --
  run s-n1-k2 server 1 2 64 --ub 512 --planned 1800 --
  run s-n1-k4 server 1 4 64 --ub 512 --planned 1800 --
  run b-n1-nkvo batched 1 64 --ub 512 --planned 1800 -- -nkvo
  run b-n4-nkvo batched 4 64 --ub 512 --planned 2400 -- -nkvo
  run b-n8-nkvo batched 8 64 --ub 512 --planned 2400 -- -nkvo
  if [ ! -f "$MF_OUT/score-native.json" ]; then
    wait_volume
    echo "$(date +%s) score-native"
    "$py" "$here/score.py" "${MF_PACKS:-$HOME/mf-bench/sens/tree/research/draft-packs}" score-native 5400 \
      "$gguf" -b 512 -ub 512 --fit off -ngl 999 "${place[@]}"
    if [ ! -f "$gguf" ]; then
      mkdir -p "$MF_OUT/lost" && mv "$MF_OUT"/score-native.* "$MF_OUT/lost/"
    fi
  fi
  run b-n12-nkvo batched 12 64 --ub 512 --planned 3000 -- -nkvo
  run s-n11-k4-nkvo server 11 4 64 --ub 512 --planned 12000 -- -nkvo
done
echo "$(date +%s) campaign done"
