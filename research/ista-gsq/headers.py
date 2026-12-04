#!/usr/bin/env python3
"""Per-tensor type, shape and stored bytes of each compared GGUF, read from its header only (HTTP byte range).

A tensor's bytes are the gap to the next tensor's offset (the last one runs to the end of the file), so they are
exactly what the file stores, alignment padding included (< 32 B per tensor).

Usage: headers.py OUT_DIR   (public repos; ISTA-DASLab at the revisions below, Unsloth at main, resolved and recorded)
"""
import json
import sys
from pathlib import Path

import requests
from gguf.constants import GGMLQuantizationType as T

from gguf_header import read_header

ISTA_QWEN = ("ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF", "d562806dbafae37109975e970aae91b43e73b440")
ISTA_INK = ("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF", "f0da1097633dd7c2f5733e4077cff861be122245")
UNS_QWEN = ("unsloth/Qwen3.8-27B-GGUF", "main")
UNS_INK = ("unsloth/Inkling-2-Mini-GGUF", "main")

FILES = {
    "qwen-gsq-iq2xs": (*ISTA_QWEN, "Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf"),
    "qwen-gsq-iq2s": (*ISTA_QWEN, "Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf"),
    "qwen-gsq-iq3xxs": (*ISTA_QWEN, "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.gguf"),
    "qwen-gsq-iq3s": (*ISTA_QWEN, "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf"),
    "qwen-ud-iq3xxs": (*UNS_QWEN, "Qwen3.8-27B-UD-IQ3_XXS.gguf"),
    "ink-gsq-iq2s": (*ISTA_INK, "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"),
    "ink-gsq-q2kxl": (*ISTA_INK, "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"),
    "ink-gsq-iq3xxs": (*ISTA_INK, "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"),
    "ink-gsq-iq3s": (*ISTA_INK, "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"),
    "ink-ud-iq3xxs": (*UNS_INK, "Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file"),
    "ink-ud-q2kxl": (*UNS_INK, "Mainline_Support/Inkling-2-Mini-UD-Q2_K_XL.gguf_file"),
}


# Types newer than the gguf package in the pack venv, as numbered in the pinned llama.cpp's ggml.h (22b99122e).
NEWER = {42: "Q2_0", 43: "F8_E4M3"}


def type_name(t: int) -> str:
    try:
        return T(t).name
    except ValueError:
        return NEWER[t]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for label, (repo, rev, path) in FILES.items():
        dest = out / f"{label}.json"
        if dest.exists():
            continue
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{path}"
        head = requests.head(url, allow_redirects=True)
        head.raise_for_status()
        size = int(head.headers["Content-Length"])
        info = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{rev}").json()
        h = read_header(url)
        align = h["kv"].get("general.alignment", 32)
        data_start = -(-h["header_bytes"] // align) * align
        ts = sorted(h["tensors"], key=lambda t: t["offset"])
        tensors = {}
        for i, t in enumerate(ts):
            end = ts[i + 1]["offset"] if i + 1 < len(ts) else size - data_start
            nelem = 1
            for d in t["shape"]:
                nelem *= d
            tensors[t["name"]] = {"type": type_name(t["type"]), "shape": t["shape"], "nelem": nelem, "nbytes": end - t["offset"]}
        kv = {k: v for k, v in h["kv"].items() if not isinstance(v, list)}
        json.dump({"repo": repo, "revision": info["sha"], "file": path, "file_bytes": size, "header_bytes": h["header_bytes"],
                   "kv": kv, "tensors": tensors}, open(dest, "w"), indent=0)
        print(label, size, len(tensors), flush=True)


if __name__ == "__main__":
    main()
