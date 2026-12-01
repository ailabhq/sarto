#!/usr/bin/env python3
"""Markdown tables from results/*.json (bench_img.py). Usage: summarize.py [results dir]"""
import json
import sys
from pathlib import Path

res = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results")


def gb(b):
    return f"{b / 1e9:.2f}"


def build(r):
    parts = []
    for role, d in r["build"].items():
        if "components" in d:
            parts += [f"{k} {gb(v['bytes'])}" for k, v in d["components"].items()]
        else:
            top = next(iter(d.get("bytes_by_type_gb") or d.get("bytes_by_dtype_gb") or {"?": 0}))
            parts.append(f"{role} {top} {gb(d['bytes'])}")
    return "; ".join(parts)


def total(r):
    t = 0
    for d in r["build"].values():
        t += sum(v["bytes"] for v in d["components"].values()) if "components" in d else d["bytes"]
    return t


rows = []
for p in sorted(res.glob("*.json")):
    if ".stall1." in p.name:
        continue
    r = json.loads(p.read_text())
    if "config" not in r:
        continue
    m, pr = r.get("memory", {}), r.get("memory", {}).get("pressure", {})
    imgs = r.get("images", [])
    rows.append("| " + " | ".join(str(x) for x in [
        r["config"], gb(total(r)), r.get("load_s"), r.get("cold_s"), r.get("warm_s_mean"), r.get("images_per_hour_warm"),
        r.get("images_per_hour_run"), m.get("peak_footprint_gib"), m.get("peak_swap_used_gib"), m.get("swapouts_gib"),
        f"{pr.get('critical_s')}/{pr.get('critical_longest_s')}", (m.get("window_ms") or {}).get("max"),
        (m.get("spawn_ms") or {}).get("max"), "yes" if r.get("responsive") else "**no**",
        {True: "yes", False: "no", None: "–"}[r.get("same_seed_identical")],
        (r.get("aborted") or r.get("error") or "")[:80].replace("|", "/"), len(imgs)]) + " |")
print("| config | weights GB | load s | cold s | warm s/img | img/h warm | img/h run | peak footprint GiB | peak swap GiB | swapped out GiB | critical s total/longest | window max ms | spawn max ms | Responsive | same seed identical | aborted / error | images |")
print("|" + "---|" * 17)
print("\n".join(rows))
print()
for p in sorted(res.glob("*.json")):
    if ".stall1." in p.name:
        continue
    r = json.loads(p.read_text())
    if "config" in r:
        print(f"- {r['config']}: {build(r)}; seconds per request {[x['seconds'] for x in r.get('images', [])]}")
