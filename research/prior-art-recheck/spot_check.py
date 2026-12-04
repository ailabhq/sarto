"""Spot-check that magnitudedev/Inkling-2-Mini-GGUF's NVFP4 file holds the Source's bytes, by HTTP range reads only.

For a few experts (a few MB each) of layers 0 and 19 (NVFP4) and 20 and 23 (MXFP8), and a few BF16 tensors, it reads the
Source's safetensors bytes and the GGUF's bytes and compares them:
  NVFP4  : Source packed E2M1 + E4M3 block scales, repacked into ggml block_nvfp4 (the mapping of #49's copy_check.py:
           nibbles re-paired inside each 16-group, 4 scales + 32 bytes per 36-byte block, gate rows then up rows for
           w13) against the GGUF's bytes; fp32(amax / outer_scale_denominator) against the GGUF's .scale.
  MXFP8  : Source F8_E4M3 codes against the GGUF's F8_E4M3 bytes, and Source UE8M0 block-scale bytes against the GGUF's
           I8 .scale bytes (gate and up rows interleaved or not, both tried for w13).
  and, for the whole file: every NVFP4 .scale (40) and every MXFP8 UE8M0 scale tensor (8, 127 MB).
  BF16   : Source bytes against the GGUF's, for the tensors named in BF16_PAIRS (first 4 MB, or the whole tensor if smaller).
"""
import json
import struct
import sys

import numpy as np
import requests

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gguf_header import read_header  # noqa: E402

GGUF = "https://huggingface.co/magnitudedev/Inkling-2-Mini-GGUF/resolve/8cba23b1a0854924e711de3192001c9cf1976f6a/Inkling-2-Mini-NVFP4.gguf"
SRC_REV = "ed40e7da625f594fc9c4990f5f66be24873c22d7"  # the revision the GGUF's metadata names
SRC = f"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/{SRC_REV}/model-00001-of-00001.safetensors"
HIDDEN, INTER, EXPERTS = 2304, 1152, 128
http = requests.Session()


def get(url, off, n):
    r = http.get(url, headers={"Range": f"bytes={off}-{off + n - 1}"}, allow_redirects=True)
    r.raise_for_status()
    assert len(r.content) == n, (len(r.content), n)
    return r.content


def to_ggml(packed, scales):
    """#49's mapping: packed uint8 [n, k/2], E4M3 scale bytes [n, k/16] -> [n, k/64*36]."""
    n, nb = scales.shape
    nib = np.stack([packed & 15, packed >> 4], axis=-1).reshape(n, nb, 16)
    qs = (nib[:, :, :8] | (nib[:, :, 8:] << 4)).astype(np.uint8)
    return np.concatenate([scales.reshape(n, nb // 4, 4), qs.reshape(n, nb // 4, 32)], axis=-1).reshape(n, -1)


def main():
    n = struct.unpack("<Q", get(SRC, 0, 8))[0]
    base, st = 8 + n, json.loads(get(SRC, 8, n))
    gg = read_header(GGUF)
    gt = {t["name"]: t for t in gg["tensors"]}
    align = gg["kv"].get("general.alignment", 32)
    data0 = (gg["header_bytes"] + align - 1) // align * align
    types = {40: "NVFP4", 43: "F8_E4M3", 24: "I8", 0: "F32", 30: "BF16"}
    results = []

    def src(name, off=0, nbytes=None):
        t = st[name]
        size = t["data_offsets"][1] - t["data_offsets"][0]
        return get(SRC, base + t["data_offsets"][0] + off, size if nbytes is None else nbytes)

    def dst(name, off, nbytes):
        return get(GGUF, data0 + gt[name]["offset"] + off, nbytes)

    def row(**kw):
        results.append(kw)
        print(json.dumps(kw))

    for layer, kind, e in [(0, "w2", 0), (0, "w13", 77), (19, "w2", 5), (19, "w13", 127)]:
        pre = f"model.llm.layers.{layer}.mlp.experts.{kind}_weight"
        rows, cols = (2 * INTER, HIDDEN) if kind == "w13" else (HIDDEN, INTER)
        packed = np.frombuffer(src(pre, e * rows * (cols // 2), rows * (cols // 2)), np.uint8).reshape(rows, cols // 2)
        scales = np.frombuffer(src(pre + "_scale", e * rows * (cols // 16), rows * (cols // 16)), np.uint8).reshape(rows, cols // 16)
        order = np.concatenate([np.arange(0, rows, 2), np.arange(1, rows, 2)]) if kind == "w13" else np.arange(rows)
        mine = to_ggml(packed[order], scales[order])
        gname = f"blk.{layer}." + ("ffn_gate_up_exps" if kind == "w13" else "ffn_down_exps")
        ex_bytes = rows * cols // 64 * 36
        theirs = np.frombuffer(dst(gname + ".weight", e * ex_bytes, ex_bytes), np.uint8).reshape(rows, -1)
        amax = np.frombuffer(src(pre + "_amax"), np.float32)
        den = np.frombuffer(src(pre + "_outer_scale_denominator"), np.float32)
        their_scale = np.frombuffer(dst(gname + ".scale", 0, 4 * EXPERTS), np.float32)
        row(check="NVFP4", layer=layer, tensor=kind, expert=e, ggml_type=types[gt[gname + ".weight"]["type"]],
            bytes_compared=int(theirs.nbytes), weight_bytes_equal=bool(np.array_equal(mine, theirs)),
            scale_equal=bool(np.array_equal((amax / den).astype(np.float32).view(np.uint32), their_scale.view(np.uint32))),
            scale_dtype=types[gt[gname + ".scale"]["type"]])

    for layer, kind, e in [(20, "w2", 3), (20, "w13", 100), (23, "w2", 64), (23, "w13", 0)]:
        pre = f"model.llm.layers.{layer}.mlp.experts.{kind}_weight"
        rows, cols = (2 * INTER, HIDDEN) if kind == "w13" else (HIDDEN, INTER)
        codes = np.frombuffer(src(pre, e * rows * cols, rows * cols), np.uint8).reshape(rows, cols)
        sc = np.frombuffer(src(pre + "_scale", e * rows * (cols // 32), rows * (cols // 32)), np.uint8).reshape(rows, cols // 32)
        gname = f"blk.{layer}." + ("ffn_gate_up_exps" if kind == "w13" else "ffn_down_exps")
        theirs = np.frombuffer(dst(gname + ".weight", e * rows * cols, rows * cols), np.uint8).reshape(rows, cols)
        their_sc = np.frombuffer(dst(gname + ".scale", e * rows * (cols // 32), rows * (cols // 32)), np.uint8).reshape(rows, cols // 32)
        out = dict(check="MXFP8", layer=layer, tensor=kind, expert=e, ggml_type=types[gt[gname + ".weight"]["type"]],
                   scale_dtype=types[gt[gname + ".scale"]["type"]], bytes_compared=int(theirs.nbytes + their_sc.nbytes))
        if kind == "w13":
            order = np.concatenate([np.arange(0, rows, 2), np.arange(1, rows, 2)])
            out["weights_equal_source_order"] = bool(np.array_equal(codes, theirs))
            out["weights_equal_gate_then_up"] = bool(np.array_equal(codes[order], theirs))
            out["scales_equal_source_order"] = bool(np.array_equal(sc, their_sc))
            out["scales_equal_gate_then_up"] = bool(np.array_equal(sc[order], their_sc))
        else:
            out["weights_equal"] = bool(np.array_equal(codes, theirs))
            out["scales_equal"] = bool(np.array_equal(sc, their_sc))
        row(**out)

    for sname, gname in [("model.llm.embed.weight", "token_embd.weight"), ("model.llm.unembed.weight", "output.weight"),
                         ("model.llm.layers.7.attn.wq_du.weight", "blk.7.attn_q.weight"),
                         ("model.llm.layers.21.attn.wo_ud.weight", "blk.21.attn_output.weight"),
                         ("model.llm.layers.3.mlp.gate.weight", "blk.3.ffn_gate_inp.weight")]:
        nb = min(4 << 20, st[sname]["data_offsets"][1] - st[sname]["data_offsets"][0])  # whole tensor if smaller
        a = src(sname, 0, nb)
        b = dst(gname, 0, nb)
        row(check="BF16", source=sname, gguf=gname, ggml_type=types[gt[gname]["type"]], bytes_compared=nb, equal=a == b)
    # every NVFP4 tensor's .scale, and every MXFP8 tensor's whole UE8M0 scale tensor (127 MB in all)
    same = 0
    for layer in range(20):
        for kind, g in (("w2", "ffn_down_exps"), ("w13", "ffn_gate_up_exps")):
            pre = f"model.llm.layers.{layer}.mlp.experts.{kind}_weight"
            amax = np.frombuffer(src(pre + "_amax"), np.float32)
            den = np.frombuffer(src(pre + "_outer_scale_denominator"), np.float32)
            theirs = np.frombuffer(dst(f"blk.{layer}.{g}.scale", 0, 4 * EXPERTS), np.float32)
            same += bool(np.array_equal((amax / den).astype(np.float32).view(np.uint32), theirs.view(np.uint32)))
    row(check="NVFP4 .scale, all tensors", layers="0-19", tensors=40, equal=same)
    equal = 0
    for layer in range(20, 24):
        for kind, g in (("w2", "ffn_down_exps"), ("w13", "ffn_gate_up_exps")):
            pre = f"model.llm.layers.{layer}.mlp.experts.{kind}_weight_scale"
            t = st[pre]
            a = np.frombuffer(src(pre), np.uint8).reshape(t["shape"])
            if kind == "w13":
                a = a[:, np.concatenate([np.arange(0, t["shape"][1], 2), np.arange(1, t["shape"][1], 2)]), :]
            b = np.frombuffer(dst(f"blk.{layer}.{g}.scale", 0, a.size), np.uint8).reshape(a.shape)
            equal += bool(np.array_equal(a, b))
    row(check="MXFP8 UE8M0 scale tensors, whole", layers="20-23", tensors=8, equal=equal)
    json.dump(results, open(__file__.rsplit(".", 1)[0] + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
