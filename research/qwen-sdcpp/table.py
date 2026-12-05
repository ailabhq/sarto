#!/usr/bin/env python3
"""Prints the results table of qwen-sdcpp.md from results/*/*.json (one row per run, Stall first attempts included)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLS = ["run", "weights on", "sd.cpp", "images", "warm s/img", "img/h warm", "peak footprint GiB", "peak wired GiB",
        "swapped out GiB", "critical s total/longest", "warning s", "Responsive", "same seed identical", "stopped by"]


PATH_FLAGS = {"--listen-port", "--diffusion-model", "--llm", "--vae", "--llm_vision"}


def args(r):
    toks, out = (r.get("cmdline") or "").split(), []
    i = 0
    while i < len(toks):
        if toks[i] in PATH_FLAGS:
            i += 2
            continue
        if toks[i] != "-v":
            out.append(toks[i])
        i += 1
    return " ".join(out).replace("--model-args qwen_image_2_1_prefix_cache=false", "no prefix cache") or "(defaults)"


def row(folder, path):
    r = json.loads(path.read_text())
    m, p = r["memory"], r["memory"]["pressure"]
    n_req = len(r["requests"])
    stopped = r.get("aborted") or r.get("error") or ""
    return [path.stem, "USB SSD" if "internal" not in folder else "internal",
            "patched" if r["runtime_version"].get("local_patch") else "stock",
            f"{len(r['images'])}/{n_req}", r.get("warm_s_mean"), r.get("images_per_hour_warm"), m["peak_footprint_gib"],
            m["peak_wired_gib"], m["swapouts_gib"], f"{p['critical_s']}/{p['critical_longest_s']}", p["warning_s"],
            "yes" if r["responsive"] else "**no**", {True: "yes", False: "no"}.get(r.get("same_seed_identical"), "–"),
            stopped[:90].replace("|", "/")]


def main():
    print("| " + " | ".join(COLS) + " |")
    print("|" + "---|" * len(COLS))
    builds = {}
    for folder in ("patched", "internal-patched", "internal-repeat-patched", "stock", "internal-stock", "internal-repeat-stock"):
        for path in sorted((HERE / "results" / folder).glob("*.json")):
            if path.name.endswith(".samples.json"):
                continue
            cells = row(folder, path)
            if "repeat" in folder:
                cells[0] += " (repeat)"
            print("| " + " | ".join("–" if c is None else str(c) for c in cells) + " |")
            r = json.loads(path.read_text())
            builds.setdefault(cells[0].split(".")[0].split(" ")[0], (args(r), r["build"]))
    print()
    for name, (flags, build) in builds.items():
        parts = "; ".join(f"{role} {Path(b.get('file') or b.get('repo')).name}" for role, b in build.items())
        print(f"- `{name}`: {parts}; `{flags}`")


if __name__ == "__main__":
    main()
