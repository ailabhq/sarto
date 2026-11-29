#!/usr/bin/env python3
"""Is a local GGUF the same as a published one? Compares the headers (metadata keys and values, tensor names,
types and shapes), then the bytes of sampled tensors, read from the published file by HTTP range.

Usage: compare_published.py LOCAL.gguf URL OUT.json [SAMPLES]
SAMPLES tensors are spread evenly over the tensor list (default 24); of each, the first and last MiB are compared.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_header import read_header  # noqa: E402

MiB = 1 << 20
TYPE_SIZE = {0: (4, 1), 1: (2, 1), 30: (2, 1), 8: (34, 32)}  # F32, F16, BF16, Q8_0: (bytes per block, block size)


def nbytes(t: dict) -> int:
    bs, blk = TYPE_SIZE[t["type"]]
    n = 1
    for d in t["shape"]:
        n *= d
    return n // blk * bs


def data_start(h: dict) -> int:
    align = h["kv"].get("general.alignment", 32)
    return (h["header_bytes"] + align - 1) // align * align


def main():
    local, url, out = sys.argv[1], sys.argv[2], sys.argv[3]
    samples = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    token = os.environ.get("HF_TOKEN")
    hl, hr = read_header(local), read_header(url, token)
    res = {"local_bytes": os.path.getsize(local), "header_bytes": {"local": hl["header_bytes"], "published": hr["header_bytes"]}}
    kl, kr = hl["kv"], hr["kv"]
    res["kv_only_local"] = sorted(set(kl) - set(kr))
    res["kv_only_published"] = sorted(set(kr) - set(kl))
    res["kv_differ"] = {k: {"local": str(kl[k])[:200], "published": str(kr[k])[:200]} for k in sorted(set(kl) & set(kr)) if kl[k] != kr[k]}
    tl = {t["name"]: t for t in hl["tensors"]}
    tr = {t["name"]: t for t in hr["tensors"]}
    res["tensors"] = {"local": len(tl), "published": len(tr)}
    res["tensors_only_local"] = sorted(set(tl) - set(tr))
    res["tensors_only_published"] = sorted(set(tr) - set(tl))
    res["tensors_type_or_shape_differ"] = [n for n in tl if n in tr and (tl[n]["type"], tl[n]["shape"]) != (tr[n]["type"], tr[n]["shape"])]
    common = [t["name"] for t in hr["tensors"] if t["name"] in tl]
    pick = [common[i * (len(common) - 1) // (samples - 1)] for i in range(samples)]
    ds_l, ds_r = data_start(hl), data_start(hr)
    s = requests.Session()
    if token:
        s.headers["Authorization"] = f"Bearer {token}"
    checks = []
    with open(local, "rb") as f:
        for name in pick:
            t_l, t_r = tl[name], tr[name]
            size = nbytes(t_r)
            ok = True
            for off in sorted({0, max(0, size - MiB)}):
                n = min(MiB, size - off)
                f.seek(ds_l + t_l["offset"] + off)
                a = f.read(n)
                r = s.get(url, headers={"Range": f"bytes={ds_r + t_r['offset'] + off}-{ds_r + t_r['offset'] + off + n - 1}"})
                r.raise_for_status()
                ok &= hashlib.sha256(a).digest() == hashlib.sha256(r.content).digest()
            checks.append({"tensor": name, "type": t_r["type"], "bytes": size, "first_last_mib_equal": ok})
    res["sampled_tensors"] = checks
    res["sampled_all_equal"] = all(c["first_last_mib_equal"] for c in checks)
    Path(out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("tensors", "kv_only_local", "kv_only_published", "tensors_only_local",
                                          "tensors_only_published", "tensors_type_or_shape_differ", "sampled_all_equal")}))
    print(json.dumps({"kv_differ": res["kv_differ"]}))


if __name__ == "__main__":
    main()
