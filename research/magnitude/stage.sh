#!/usr/bin/env bash
# Stage the drafters and the ISTA-DASLab -mtp builds onto the external SSD beside the files the GSQ-RCO ticket left
# there, once each NAS download has finished, and record every staged file's sha256 against its Hugging Face LFS id.
#
# Usage: stage.sh   Needs $SCRATCH_MAC (mount of the NAS scratch dir), $SSD_DIR (the models dir on the SSD), $OUT.
set -euo pipefail
src=$SCRATCH_MAC/src
mkdir -p "$OUT/files"
stage() {  # NAS_DIR MANIFEST_PATH DEST_NAME
  local dir=$1 path=$2 name=$3 manifest=$src/$1.manifest.tsv
  local size sha
  size=$(awk -F'\t' -v f="$path" '$1 == f {print $2}' "$manifest")
  sha=$(awk -F'\t' -v f="$path" '$1 == f {print $3}' "$manifest")
  until [ -f "$src/$dir/$path" ] && [ "$(stat -f %z "$src/$dir/$path")" = "$size" ]; do sleep 60; done
  if ! { [ -f "$SSD_DIR/$name" ] && [ "$(stat -f %z "$SSD_DIR/$name")" = "$size" ]; }; then
    cp "$src/$dir/$path" "$SSD_DIR/$name.part"
    mv "$SSD_DIR/$name.part" "$SSD_DIR/$name"
  fi
  local got
  got=$(shasum -a 256 "$SSD_DIR/$name" | cut -d' ' -f1)
  [ "$got" = "$sha" ] || { echo "$name: sha256 $got != $sha" >&2; rm -f "$SSD_DIR/$name"; exit 1; }
  echo "{\"file\": \"$name\", \"source\": \"$dir/$path\", \"file_bytes\": $size, \"sha256\": \"$got\"}" > "$OUT/files/$name.json"
}
stage magnitude-inkling Inkling-2-Mini-NVFP4.gguf Inkling-2-Mini-NVFP4.gguf
stage magnitude-inkling Inkling-2-Mini-DSpark.gguf Inkling-2-Mini-DSpark.gguf
stage unsloth-inkling-dspark Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file unsloth-dspark-Inkling-2-Mini-Q8_0.gguf
stage mag-inkling-dflash2 Inkling-2-Mini-DFlash2-BF16.gguf Inkling-2-Mini-DFlash2-BF16.gguf
stage mag-qwen-dflash2 Qwen3.8-27B-DFlash2-Q8_0.gguf Qwen3.8-27B-DFlash2-Q8_0.gguf
