"""Header of the Magnitude NVFP4 GGUF and the Source's safetensors index, by HTTP range reads only (a few MB).

Prints, as JSON: the GGUF's metadata keys, its tensors (name, ggml type, shape, bytes), per-type totals, and the
Source's safetensors tensors (name, dtype, shape, bytes) with per-dtype totals. No weights are downloaded.
"""
import json
import struct
import sys

import requests

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gguf_header import read_header  # noqa: E402

GGUF_REV = "8cba23b1a0854924e711de3192001c9cf1976f6a"
GGUF = f"https://huggingface.co/magnitudedev/Inkling-2-Mini-GGUF/resolve/{GGUF_REV}/Inkling-2-Mini-NVFP4.gguf"
SRC_REV = sys.argv[1] if len(sys.argv) > 1 else "ed40e7da625f594fc9c4990f5f66be24873c22d7"
SRC = f"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/{SRC_REV}/model-00001-of-00001.safetensors"

# ggml_type id -> (name, block elements, bytes per block), ids as in ggml.h at the pin (22b99122e); only those that occur
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 24: ("I8", 1, 1), 30: ("BF16", 1, 2),
        40: ("NVFP4", 64, 36), 43: ("F8_E4M3", 1, 1)}


def get(url, off, n):
    r = requests.get(url, headers={"Range": f"bytes={off}-{off + n - 1}"}, allow_redirects=True)
    r.raise_for_status()
    return r.content


def gguf_report():
    h = read_header(GGUF)
    out = {"url": GGUF, "version": h["version"], "header_bytes": h["header_bytes"], "kv": {}, "tensors": []}
    for k, v in h["kv"].items():
        out["kv"][k] = v if not isinstance(v, list) or len(v) <= 8 else f"<list of {len(v)}>"
    for t in h["tensors"]:
        name, blk, size = GGML.get(t["type"], (f"type{t['type']}", 1, 0))
        n = 1
        for d in t["shape"]:
            n *= d
        out["tensors"].append({"name": t["name"], "type": name, "shape": t["shape"], "bytes": n // blk * size})
    return out


def safetensors_report():
    n = struct.unpack("<Q", get(SRC, 0, 8))[0]
    hdr = json.loads(get(SRC, 8, n))
    meta = hdr.pop("__metadata__", {})
    sizes = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "U8": 1, "F16": 2, "I8": 1}
    tens = []
    for name, t in hdr.items():
        cnt = 1
        for d in t["shape"]:
            cnt *= d
        tens.append({"name": name, "dtype": t["dtype"], "shape": t["shape"], "bytes": t["data_offsets"][1] - t["data_offsets"][0]})
    return {"url": SRC, "metadata": meta, "tensors": tens}


if __name__ == "__main__":
    json.dump({"gguf": gguf_report(), "source": safetensors_report()}, sys.stdout)
