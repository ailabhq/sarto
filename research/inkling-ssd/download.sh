#!/usr/bin/env bash
# Download a Hugging Face repo at a fixed revision straight onto the project SSD with plain curl, several files at
# a time (resumable, retried), then check every file's size and, for LFS files, its sha256.
# curl instead of `hf download`: on the exFAT SSD, huggingface_hub's file locks never acquire
# ("Still waiting to acquire lock on …/.cache/huggingface/.gitignore.lock").
#
# Usage: download.sh REPO REVISION DEST [PARALLEL]
# Needs DEST.manifest.tsv (path, size, sha256 or "-"). HF_TOKEN is sent if set.
set -uo pipefail
repo=$1 rev=$2 dest=$3 par=${4:-6}
manifest=$dest.manifest.tsv
mkdir -p "$dest"

fetch() {  # path size
  local path=$1 size=$2 out=$dest/$1 auth=()
  [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  mkdir -p "$(dirname "$out")"
  [ -f "$out" ] && [ "$(stat -f %z "$out")" = "$size" ] && return 0
  for attempt in 1 2 3 4 5 6 7 8; do
    curl -fsSL -C - --retry 10 --retry-delay 5 "${auth[@]}" -o "$out" "https://huggingface.co/$repo/resolve/$rev/$path" && break
    echo "$(date +%s) retry $attempt $path"; sleep 10
  done
  echo "$(date +%s) got $path $(stat -f %z "$out")/$size"
}
export -f fetch
export dest repo rev HF_TOKEN

echo "$(date +%s) start $repo@$rev parallel=$par"
# Largest files first, so the parallel slots stay busy to the end.
sort -t$'\t' -k2,2nr "$manifest" | cut -f1,2 | tr '\t' '\n' | xargs -n 2 -P "$par" bash -c 'fetch "$0" "$1"'
echo "$(date +%s) verify"
bad=0
while IFS=$'\t' read -r path size sha; do
  out=$dest/$path
  [ "$(stat -f %z "$out" 2>/dev/null)" = "$size" ] || { echo "SIZE MISMATCH $path"; bad=1; continue; }
  if [ "$sha" != "-" ]; then
    [ "$(shasum -a 256 "$out" | cut -d' ' -f1)" = "$sha" ] || { echo "SHA MISMATCH $path"; bad=1; }
  fi
done < "$manifest"
echo "$(date +%s) done bad=$bad"
