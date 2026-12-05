#!/usr/bin/env bash
# The runs for "Can Qwen-Image-2.1-Turbo run Responsive on stable-diffusion.cpp on the M4 16 GB, with a per-component
# mix chosen by hand and the memory check fixed?". Before each config it waits for a quieter Mac than bench.py's own
# gate asks for: no other process above 1.5 GiB resident (other sessions' test runs, runtimes), held for 120 s.
# Then bench_img.py purges the file cache and applies the usual quiet gate (6 GiB available, no download or other
# runtime), kill-switch and Stall rule.
# Configs with a result are skipped, so the campaign can be restarted.
# Usage: campaign-58.sh patched|stock CONFIG...
# Environment: MF_IMG_ROOT (default ~/mf-bench/img), MF_SDCPP (patched sd.cpp tree), MF_IMG_MODELS (weights),
# MF_RESULTS_PREFIX (prefixed to the results folder name, e.g. "internal-" for weights on the internal disk).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
img=${MF_IMG_ROOT:-$HOME/mf-bench/img}
py=$img/venv-harness/bin/python
build=$1; shift
export MF_SDCPP=${MF_SDCPP:-$HOME/checkouts/sdcpp-58}
export MF_SDCPP_BIN=$img/sdcpp-58-bin/sd-server-$build
export MF_OUT=$here/../qwen-sdcpp/results/${MF_RESULTS_PREFIX:-}$build
if [ "$build" = patched ]; then export MF_SDCPP_PATCH=$img/sdcpp-58-bin/memcheck.patch; else unset MF_SDCPP_PATCH; fi
mkdir -p "$MF_OUT"
for c in "$@"; do
  [ -f "$MF_OUT/$c.json" ] && continue
  echo "$(date +%s) waiting for a quiet Mac before $c"
  "$py" - <<'EOF'
import os, time, psutil
GiB, me, held, last_log = 2 ** 30, os.getpid(), 0.0, 0.0
while held < 120:
    big = {p.info["name"]: round(p.info["memory_info"].rss / GiB, 1) for p in psutil.process_iter(["name", "memory_info"])
           if p.pid != me and p.info["memory_info"] and p.info["memory_info"].rss > 1.5 * GiB}
    held = held + 10 if not big else 0
    if time.time() - last_log > 300:
        print(f"{int(time.time())} big processes {big}", flush=True)
        last_log = time.time()
    time.sleep(10)
EOF
  echo "$(date +%s) $c"
  "$py" "$here/bench_img.py" "$c"
done
echo "$(date +%s) campaign done"
