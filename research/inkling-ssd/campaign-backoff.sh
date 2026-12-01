#!/usr/bin/env bash
# DSpark drafting after its memory failure: s-n1-k2 and s-n1-k4 (1 GiB MoE cache) reached critical pressure with a
# > 500 ms window hang, in prefill and in load. Following "Does a candidate's memory cost add to the desktop's load…"
# (after a memory failure, back off on weights), the same runs with the MoE cache at its ~0.5 GiB minimum (8 slots a
# group), plus k = 0 at that placement so the draft's gain is measured against the same placement. The KV cache stays
# on Metal: the batched-bench runs with it in host memory (-nkvo) failed too, so moving it saves nothing in total.
# Two server slots at the same placement take what the smaller cache frees for a second sequence's KV, the one
# batched point that fits the memory a Responsive single stream used.
# The scoring pass ended as a Stall (one 1,234 ms window hang at t = 1,172 s, pressure never critical), so it runs
# once more with the same placement, as the Stall rule says.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${MF_PY:-$HOME/mf-bench/pack-venv/bin/python}
export MF_OUT=$here/results
export MF_LLAMA=${MF_LLAMA:-$HOME/mf-bench/llama.cpp-master}
gguf=/Volumes/SSD1/sarto/gguf/Inkling-2-Mini-native.gguf
export MF_MODEL=$gguf
place=(--cpu-moe --moe-cache-mib 512 --moe-cache-cpu-share 0)
run() {  # name kind args...
  local name=$1; shift
  [ -f "$MF_OUT/$name.json" ] && return 0
  until [ -f "$gguf" ]; do echo "$(date +%s) waiting for $gguf"; sleep 60; done
  echo "$(date +%s) $name"
  "$py" "$here/run_inkling.py" "$1" "$name" --ngl 999 "${@:2}" "${place[@]}"
}
for pass in 1 2; do
  run s-n1-k0-c512 server 1 0 64 --ub 512 --planned 1800 --
  run s-n1-k2-c512 server 1 2 64 --ub 512 --planned 1800 --
  run s-n1-k4-c512 server 1 4 64 --ub 512 --planned 1800 --
  run s-n2-k0-c512 server 2 0 64 --ub 512 --planned 3000 --
done
if [ ! -f "$MF_OUT/score-native.2.json" ]; then
  echo "$(date +%s) score-native.2"
  "$py" "$here/score.py" "${MF_PACKS:-$HOME/mf-bench/sens/tree/research/draft-packs}" score-native.2 5400 \
    "$gguf" -b 512 -ub 512 --fit off -ngl 999 --cpu-moe --moe-cache-mib 1024 --moe-cache-cpu-share 0
fi
echo "$(date +%s) backoff done"
