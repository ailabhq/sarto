#!/usr/bin/env bash
# All Qwen3.8-27B BF16 runs on the M4 16 GB, weights on the project SSD, one after another. A run already in
# results/ is skipped, so the script can be re-run after an interruption.
#
# Placement: every layer memory-mapped on the CPU (-ngl 0). The placement --fit chooses (10 layers on the GPU,
# result b-n1-fit) failed for memory: wiring them squeezed the page cache the mmap stream needs.
# k = 0, N = 1 / 4 / 8 / 14: llama-batched-bench, one shared 8K prefill, GEN decode steps (N = 14 is the batch the
#   cost model in "How much do batched decoding and speculative decoding multiply throughput…" predicts best).
# Real text through llama-server: single stream with k = 0 / 2 / 4, and N = 11 with k = 4 (the predicted best
#   with drafting).
# Last, the prefill-only scoring pass over the draft Qwen Reference pack.
#
# Environment: MF_PY, MF_PACKS (research/draft-packs of a research/draft-reference-packs checkout)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${MF_PY:-$HOME/mf-bench/pack-venv/bin/python}
export MF_OUT=$here/results
gguf=/Volumes/SSD1/sarto/gguf/Qwen3.8-27B-BF16.gguf
wait_volume() {  # the SSD can drop off the bus under load (USB mass-storage resets); wait until it is back
  until [ -f "$gguf" ]; do echo "$(date +%s) waiting for $gguf"; sleep 60; done
}
run() {  # name kind args...
  local name=$1; shift
  [ -f "$MF_OUT/$name.json" ] && return 0
  wait_volume
  echo "$(date +%s) $name"
  "$py" "$here/run_bf16.py" "$1" "$name" --ngl 0 "${@:2}"
}

# The SSD drops off the bus every 20-70 min of sustained reads: the short runs go first, and the list is walked
# again until every run has a result (a run that lost the volume lands in results/lost/ and is run again).
for pass in 1 2 3 4 5 6; do
  run b-n1-ngl0 batched 1 8 --ub 2048 --planned 2400
  run s-n1-k0 server 1 0 8 --ub 2048 --planned 2700
  run s-n1-k2 server 1 2 16 --ub 2048 --planned 2700
  run s-n1-k4 server 1 4 16 --ub 2048 --planned 2700
  run b-n4 batched 4 8 --ub 2048 --planned 2700
  run b-n8 batched 8 8 --ub 2048 --planned 3000
  run b-n14 batched 14 8 --ub 2048 --planned 3300
  # Is the mmap decode bound by how many page faults run at once? Same single stream with 10 threads instead of 4.
  run b-n1-t10 batched 1 8 --ub 2048 --planned 2400 -- -t 10 -tb 10
  run s-n11-k4 server 11 4 16 --ub 2048 --planned 10800
  if [ ! -f "$MF_OUT/score-bf16-b1024.json" ]; then
    wait_volume
    echo "$(date +%s) score-bf16-b1024"
    "$py" "$here/score.py" "${MF_PACKS:-$HOME/mf-bench/sens/tree/research/draft-packs}" score-bf16-b1024 6000 \
      "$gguf" -b 1024 -ub 1024 --fit off -ngl 0
    if [ ! -f "$gguf" ]; then
      mkdir -p "$MF_OUT/lost" && mv "$MF_OUT"/score-bf16-b1024.* "$MF_OUT/lost/"
    fi
  fi
done
echo "$(date +%s) campaign done"
