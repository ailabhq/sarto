"""Where the bytes of the 18.9 GB Magnitude NVFP4 GGUF and the 22.9 GB exact file of #26 differ, from headers only.

Reads results/headers.json (inspect_gguf.py: Magnitude's GGUF tensors and the Source's safetensors index) and the header
of the exact native GGUF of #26 (convert_hf_to_gguf.py --outtype auto at the pin; $MF_NATIVE_GGUF), then sums bytes by
class and lists the tensors present in only one GGUF.
"""
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gguf_header import read_header  # noqa: E402

GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 24: ("I8", 1, 1), 30: ("BF16", 1, 2), 40: ("NVFP4", 64, 36), 43: ("F8_E4M3", 1, 1)}
d = json.loads((HERE / "results" / "headers.json").read_text())
mag = {t["name"]: t for t in d["gguf"]["tensors"]}
nat = {}
for t in read_header(os.environ["MF_NATIVE_GGUF"])["tensors"]:
    name, blk, size = GGML[t["type"]]
    n = 1
    for x in t["shape"]:
        n *= x
    nat[t["name"]] = {"type": name, "shape": t["shape"], "bytes": n // blk * size}


def klass(name):
    m = re.match(r"(?:model\.llm\.layers\.(\d+)\.mlp\.experts\.|blk\.(\d+)\.ffn_(?:gate_up|down)_exps\.)", name)
    if m:
        return "routed experts, layers 0-19 (NVFP4)" if int(m.group(1) or m.group(2)) < 20 else "routed experts, layers 20-23 (MXFP8)"
    return "vision tower (in mmproj)" if name.startswith("model.visual") else "everything else"


def total(tensors):
    c = Counter()
    for t in tensors:
        c[klass(t["name"])] += t["bytes"]
    return c


src, g1, g2 = total(d["source"]["tensors"]), total(mag.values()), total([{"name": n, **t} for n, t in nat.items()])
print(f"{'class':45s} {'Source':>15s} {'Magnitude GGUF':>15s} {'exact GGUF (#26)':>17s}")
for k in sorted(set(src) | set(g1) | set(g2)):
    print(f"{k:45s} {src[k]:15,d} {g1[k]:15,d} {g2[k]:17,d}")
print(f"{'total':45s} {sum(src.values()):15,d} {sum(g1.values()):15,d} {sum(g2.values()):17,d}")
print(f"\ntensors: Magnitude {len(mag)}, exact GGUF {len(nat)}, Source {len(d['source']['tensors'])}")
print("types, Magnitude:", dict(Counter(t["type"] for t in mag.values())))
print("types, exact GGUF:", dict(Counter(t["type"] for t in nat.values())))
a, b = set(nat) - set(mag), set(mag) - set(nat)
role = lambda n: re.sub(r"blk\.\d+\.", "blk.N.", n)
print("\nonly in the exact GGUF:", dict(Counter(role(n) for n in a)))
print("only in Magnitude's:", dict(Counter(role(n) for n in b)))
common = set(nat) & set(mag)
diff = Counter()
for n in common:
    if nat[n]["type"] != mag[n]["type"]:
        diff[(role(n), nat[n]["type"], mag[n]["type"])] += nat[n]["bytes"] - mag[n]["bytes"]
print("\nsame name, different type (role, exact GGUF type, Magnitude type): bytes saved by Magnitude")
for k, v in sorted(diff.items(), key=lambda x: -x[1])[:6]:
    print(" ", k, f"{v:,d}")
print(f"  ... {sum(diff.values()):,d} in all")
