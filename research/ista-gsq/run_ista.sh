#!/usr/bin/env bash
# For each label, in order: wait for the NAS download to finish, copy the file to the external SSD and check its
# sha256 against the Hugging Face LFS id, score it on this Mac against the draft Reference pack at -b 128
# (score_fit.py behind bench.py's quiet gate, response tokens decide), then run the 8K benchmark (bench_ista.py).
# Unsloth labels (*-ud-*) are copied from the table-mix ticket's NAS copies and only benchmarked: their scores are
# the ones already measured. Each step is skipped when its output exists; a failed step is logged and the queue
# moves on. Both gates use a 6 GiB floor, as table-mix did: today's desktop leaves 6–7 GiB, and the 8 GiB floor
# held the first scoring run at the gate for 4 hours.
#
# Usage: run_ista.sh LABEL [LABEL ...]   (labels as in bench_ista.py, without -ssd-llamacpp-fit)
# Needs: $SCRATCH_MAC (mount of the NAS scratch dir), $SSD_DIR (models dir on the external SSD, linked as
# $MF_ROOT/models/ista), $MF_ROOT as in bench.py, $MF_TREE holding research/{baseline,draft-packs} from their
# research branches.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MF_ROOT=${MF_ROOT:-$HOME/mf-bench}
MF_TREE=${MF_TREE:-$MF_ROOT/sens/tree}
SCRATCH_MAC=${SCRATCH_MAC:?mount of the NAS scratch dir}
SSD_DIR=${SSD_DIR:?models dir on the external SSD}
PY=$MF_ROOT/omlx-venv/bin/python
R=$HERE/results
mkdir -p "$R/files" "$MF_TREE/research/ista-gsq"
cp "$HERE/bench_ista.py" "$MF_TREE/research/ista-gsq/"
[ -L "$MF_ROOT/models/ista" ] || ln -s "$SSD_DIR" "$MF_ROOT/models/ista"
export MF_OUT=$R MF_ROOT

for label in "$@"; do
  file=$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); import bench_ista as b; print(b.FILES[sys.argv[2]][1])' \
    "$MF_TREE/research/ista-gsq" "$label")
  case $label in
  qwen-gsq-*) src=$SCRATCH_MAC/src/ista-qwen/$file manifest=$SCRATCH_MAC/src/ista-qwen.manifest.tsv pack=qwen ;;
  ink-gsq-*) src=$SCRATCH_MAC/src/ista-inkling/$file manifest=$SCRATCH_MAC/src/ista-inkling.manifest.tsv pack=inkling ;;
  qwen-ud-*|ink-ud-*) src=$SCRATCH_MAC/src/mix47/$file manifest= pack= ;;
  esac
  dst=$SSD_DIR/$file
  if [ ! -f "$R/files/$label.json" ]; then
    if [ -n "$manifest" ]; then
      want_size=$(awk -F'\t' -v f="$file" '$1 == f {print $2}' "$manifest")
      want_sha=$(awk -F'\t' -v f="$file" '$1 == f {print $3}' "$manifest")
      until [ -f "$src" ] && [ "$(stat -f %z "$src")" = "$want_size" ]; do sleep 60; done
    fi
    if ! { [ -f "$dst" ] && [ "$(stat -f %z "$dst")" = "$(stat -f %z "$src")" ]; }; then
      cp "$src" "$dst.part"
      mv "$dst.part" "$dst"
    fi
    sha=$(shasum -a 256 "$dst" | cut -d' ' -f1)
    if [ -n "$manifest" ] && [ "$sha" != "$want_sha" ]; then echo "$label: sha256 $sha != $want_sha" >&2; rm -f "$dst"; exit 1; fi
    echo "{\"file\": \"$file\", \"file_bytes\": $(stat -f %z "$dst"), \"sha256\": \"$sha\"}" > "$R/files/$label.json"
  fi
  if [ -n "$pack" ] && [ ! -f "$R/$label-llamacpp-fit-b128.json" ]; then
    MF_GATE_AVAILABLE_GIB=${MF_GATE_AVAILABLE_GIB:-6} "$PY" -c 'import os, runpy, sys
sys.path.insert(0, os.path.join(sys.argv[1], "research/baseline/harness"))
import bench
bench.QUIET["available_gib_min"] = float(os.environ["MF_GATE_AVAILABLE_GIB"])
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")' "$MF_TREE" "$MF_TREE/research/draft-packs/score/score_fit.py" llamacpp \
      "$label-llamacpp-fit-b128" "$MF_ROOT/packs/$pack" "$MF_ROOT/models/ista/$file" -b 128 -ub 128 2>&1 | tail -n 3 \
      || echo "$label: scoring failed" >&2
  fi
  if [ ! -f "$R/$label-ssd-llamacpp-fit.json" ]; then
    "$PY" "$MF_TREE/research/ista-gsq/bench_ista.py" "$label-ssd-llamacpp-fit" 2>&1 | tail -n 2 || echo "$label: benchmark failed" >&2
  fi
done
