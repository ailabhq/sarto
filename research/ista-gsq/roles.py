#!/usr/bin/env python3
"""Where each compared file spends its bytes: per role, per eighth of depth, and (Qwen) against the group
sensitivities measured in the group-sensitivity-mix ticket.

A role is a tensor name without its layer number. Bytes are the file's own (headers.py). Qwen's MTP layer
(blk.64, Unsloth only) is reported as the role `mtp`, apart from the trunk.

For Qwen, each probed group of the group-sensitivity-mix ticket (role x eighth of depth, pinned-converter names)
is matched to the files' tensors: `attn_qkv_gate` = `attn_qkv` + `attn_gate`, `ssm_beta_alpha` = `ssm_alpha` +
`ssm_beta`. A group's measured cost per weight is its excess KLD over the noise control (whole group at IQ3_XXS
in BF16) divided by its weights. The Spearman rank correlation between that and the group's bits per weight says
how far a file's allocation follows what was measured.

Usage: roles.py HEADERS_DIR qwen|ink OUT_JSON [GROUPS_JSONL SENS_JSONL]
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

FILES = {
    "qwen": ["qwen-gsq-iq2xs", "qwen-gsq-iq2s", "qwen-gsq-iq3xxs", "qwen-gsq-iq3s", "qwen-ud-iq3xxs"],
    "ink": ["ink-gsq-iq2s", "ink-gsq-q2kxl", "ink-ud-q2kxl", "ink-gsq-iq3xxs", "ink-gsq-iq3s", "ink-ud-iq3xxs"],
}
SPLIT = {"attn_qkv_gate.weight": ["attn_qkv.weight", "attn_gate.weight"], "ssm_beta_alpha.weight": ["ssm_alpha.weight", "ssm_beta.weight"]}


def role_of(name: str, n_layers: int) -> tuple[str, int | None]:
    m = re.match(r"^blk\.(\d+)\.(.*)$", name)
    if not m:
        return name, None
    layer = int(m.group(1))
    return ("mtp" if layer >= n_layers else m.group(2)), layer


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(a, b) -> float:
    return float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1])


def main():
    hdir, model, out_p = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    heads = {f: json.load(open(hdir / f"{f}.json")) for f in FILES[model]}
    arch = heads[FILES[model][0]]["kv"]["general.architecture"]
    n_layers = heads[FILES[model][0]]["kv"][f"{arch}.block_count"]
    out = {"files": {}, "roles": {}, "eighths": {}}
    roles = defaultdict(dict)
    eighths = defaultdict(dict)
    for f, h in heads.items():
        out["files"][f] = {"file_bytes": h["file_bytes"], "revision": h["revision"], "tensor_bytes": sum(t["nbytes"] for t in h["tensors"].values())}
        acc = defaultdict(lambda: [0, 0])
        acc8 = defaultdict(lambda: [0, 0])
        for name, t in h["tensors"].items():
            role, layer = role_of(name, n_layers)
            acc[role][0] += t["nbytes"]
            acc[role][1] += t["nelem"]
            if layer is not None and role != "mtp":
                k = f"{role}@{layer * 8 // n_layers}"
                acc8[k][0] += t["nbytes"]
                acc8[k][1] += t["nelem"]
        for r, (b, n) in acc.items():
            roles[r][f] = {"gib": b / 2**30, "bpw": b * 8 / n}
        for k, (b, n) in acc8.items():
            eighths[k][f] = b * 8 / n
    out["roles"] = dict(sorted(roles.items(), key=lambda kv: -max(v["gib"] for v in kv[1].values())))
    out["eighths"] = dict(sorted(eighths.items()))

    if len(sys.argv) > 5:
        groups = [json.loads(line) for line in open(sys.argv[4])]
        sens = {}
        for line in open(sys.argv[5]):
            s = json.loads(line)
            sens.setdefault(s["group"], s)
        rows = []
        for g in groups:
            names = []
            for m in g["members"]:
                pre, role = re.match(r"^(blk\.\d+\.)?(.*)$", m).groups()
                names += [(pre or "") + r for r in SPLIT.get(role, [role])]
            s = sens[g["group"]]
            row = {"group": g["group"], "nelem": g["nelem"], "excess_kld": s["excess_kld"], "resolved": s["resolved"],
                   "kld_per_gweight": s["excess_kld"] / g["nelem"] * 1e9}
            for f, h in heads.items():
                b = sum(h["tensors"][n]["nbytes"] for n in names)
                n = sum(h["tensors"][n]["nelem"] for n in names)
                assert n == g["nelem"], (g["group"], f, n, g["nelem"])
                row[f] = b * 8 / n
            rows.append(row)
        cost = [r["kld_per_gweight"] for r in rows]
        out["groups"] = rows
        out["spearman_bpw_vs_cost"] = {f: spearman(cost, [r[f] for r in rows]) for f in heads}
        # Within a role, across its eighths of depth: does the depth ramp follow the measured cost?
        by_role = defaultdict(list)
        for r in rows:
            by_role[r["group"].split("@")[0]].append(r)
        out["spearman_depth_within_role"] = {
            f: float(np.mean([spearman([r["kld_per_gweight"] for r in rs], [r[f] for r in rs])
                              for rs in by_role.values() if len(rs) > 2 and len({r[f] for r in rs}) > 1]))
            for f in heads}

    json.dump(out, open(out_p, "w"), indent=1)
    fs = FILES[model]
    print("| Role | " + " | ".join(fs) + " |")
    print("|---|" + "---|" * len(fs))
    for r, v in out["roles"].items():
        if max(x["gib"] for x in v.values()) < 0.01:
            continue
        cells = [f"{v[f]['gib']:.3f} GiB / {v[f]['bpw']:.2f}" if f in v else "-" for f in fs]
        print(f"| `{r}` | " + " | ".join(cells) + " |")
    print("| file bytes | " + " | ".join(f"{out['files'][f]['file_bytes']:,}" for f in fs) + " |")
    print()
    print("| Role @ eighth of depth (bpw) | " + " | ".join(fs) + " |")
    print("|---|" + "---|" * len(fs))
    for k, v in out["eighths"].items():
        if k.split("@")[0] in out["roles"] and max(out["roles"][k.split("@")[0]][f]["gib"] for f in v) >= 0.05:
            print(f"| `{k}` | " + " | ".join(f"{v.get(f, float('nan')):.2f}" for f in fs) + " |")
    if "groups" in out:
        print()
        print("| | " + " | ".join(fs) + " |")
        print("|---|" + "---|" * len(fs))
        print("| Spearman(group bpw, measured KLD per weight) | " + " | ".join(f"{out['spearman_bpw_vs_cost'][f]:.2f}" for f in fs) + " |")
        print("| Same, within a role across depth (mean over roles) | " + " | ".join(f"{out['spearman_depth_within_role'][f]:.2f}" for f in fs) + " |")


if __name__ == "__main__":
    main()
