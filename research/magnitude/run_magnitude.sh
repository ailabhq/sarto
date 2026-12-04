#!/usr/bin/env bash
# Run the Magnitude configs one after another on a quiet machine, then score Quality loss for the Inkling builds.
# Each config's kernel cache is removed after its run (the internal disk is nearly full).
#
# Usage: run_magnitude.sh bench CONFIG... | run_magnitude.sh score LABEL:PACK:GGUF...
# Needs MAG_ENGINE, MAG_HARNESS, MAG_ENGINE_VERSION, MAG_CACHE, MF_ROOT, MF_OUT; PY (bench Python).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mode=$1; shift
for job in "$@"; do
  case $mode in
    bench) "$PY" "$here/bench_magnitude.py" "$job"; rm -rf "${MAG_CACHE:?}/$job" ;;
    score) IFS=: read -r label pack gguf <<< "$job"; "$PY" "$here/score_magnitude.py" "$label" "$pack" "$gguf"; rm -rf "${MAG_CACHE:?}/$label" ;;
  esac
done
