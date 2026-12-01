"""Minimal GGUF header reader: KV pairs and tensor infos, from a local file or an HTTP byte range.

Only the header is read, so a remote GGUF's per-tensor types cost a few MB, not the whole file.
"""
import struct

import requests

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Buf:
    def __init__(self, fetch):
        self.fetch, self.data, self.pos = fetch, b"", 0

    def take(self, n):
        while self.pos + n > len(self.data):
            self.data += self.fetch(len(self.data), max(1 << 22, n))
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return b

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.unpack("<I"), self.unpack("<Q")
            return [self.value(et) for _ in range(n)]
        return self.unpack(SCALAR[t])


def read_header(src: str, token: str | None = None) -> dict:
    """{'kv': {key: value}, 'tensors': [{'name', 'shape' (ggml order), 'type', 'offset'}], 'header_bytes'}."""
    if src.startswith("http"):
        s = requests.Session()
        if token:
            s.headers["Authorization"] = f"Bearer {token}"

        def fetch(off, n):
            r = s.get(src, headers={"Range": f"bytes={off}-{off + n - 1}"}, allow_redirects=True)
            r.raise_for_status()
            return r.content
    else:
        f = open(src, "rb")

        def fetch(off, n):
            f.seek(off)
            return f.read(n)
    b = _Buf(fetch)
    assert b.take(4) == b"GGUF"
    version, n_tensors, n_kv = b.unpack("<I"), b.unpack("<Q"), b.unpack("<Q")
    kv = {}
    for _ in range(n_kv):
        k = b.string()
        kv[k] = b.value(b.unpack("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = b.string()
        nd = b.unpack("<I")
        shape = [b.unpack("<Q") for _ in range(nd)]
        tensors.append({"name": name, "shape": shape, "type": b.unpack("<I"), "offset": b.unpack("<Q")})
    return {"version": version, "kv": kv, "tensors": tensors, "header_bytes": b.pos}


def summary(path: str) -> dict:
    """Architecture, tensor count, and per ggml type the tensor count and bytes (from the gaps between offsets);
    type names from the gguf package when it is importable (llama.cpp's gguf-py on sys.path)."""
    import os
    h = read_header(path)
    try:
        from gguf import GGMLQuantizationType
        name = lambda t: GGMLQuantizationType(t).name
    except (ImportError, ValueError):
        name = str
    align = h["kv"].get("general.alignment", 32)
    data = -(-h["header_bytes"] // align) * align
    ts = sorted(h["tensors"], key=lambda t: t["offset"])
    ends = [t["offset"] for t in ts[1:]] + [os.path.getsize(path) - data]
    types = {}
    for t, end in zip(ts, ends):
        e = types.setdefault(name(t["type"]), {"tensors": 0, "bytes": 0})
        e["tensors"] += 1
        e["bytes"] += end - t["offset"]
    return {"architecture": h["kv"].get("general.architecture"), "n_tensors": len(ts), "file_bytes": os.path.getsize(path),
            "types": types, "expert_types": sorted({name(t["type"]) for t in ts if "_exps" in t["name"]})}


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(summary(sys.argv[1]), indent=2))
