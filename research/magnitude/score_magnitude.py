#!/usr/bin/env python3
"""Score a build on Magnitude against a draft Reference pack: response tokens only, as score_fit.py scores llama.cpp.

The scorer is `magnitude-harness mf-score` (mf-score.patch on Magnitude's evaluation harness): teacher-forced over
the pack's own token ids, it returns, for every row predicting a response token, the log-probabilities at the pack's
top-k ids and the argmax, then the engine tokenizer's ids for each item's text (the pack's tokenizer check). It runs
under bench.py's quiet gate and Monitor (Responsive, kill-switch, contamination; a contaminated run is retried), and
writes $MF_OUT/LABEL.json with score_fit.py's `quality_response_only` report.

Usage: score_magnitude.py LABEL PACK_DIR GGUF
Needs $MAG_HARNESS (the patched magnitude-harness) and $MAG_CACHE (kernel caches, one per label, emptied first).
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "draft-packs" / "pack"))
sys.path.insert(0, str(HERE.parent / "baseline" / "harness"))
import bench  # noqa: E402
from metrics import item_rows, kld_topk, load_pack, report, top1_agree  # noqa: E402

bench.QUIET["available_gib_min"] = float(os.environ.get("MF_GATE_AVAILABLE_GIB", 6))
HARNESS = Path(os.environ["MAG_HARNESS"])
CACHE = Path(os.environ["MAG_CACHE"])
# Scored rows per teacher-forced forward. Each forward streams the experts its rows route to from disk, so narrow
# forwards re-read the expert bank: on one 179-row item, width 8 ran 1.8 tok/s, width 256 5.2 tok/s. llama.cpp's
# scorer runs batches of 128 for the same reason.
WIDTH = int(os.environ.get("MAG_SCORE_WIDTH", 256))


def write_in(pack: dict, path: Path):
    k = pack["topk_ids"].shape[1]
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(pack["items"])))
        for i, it in enumerate(pack["items"]):
            ids, rows = item_rows(pack, i)
            n, n_prompt = len(ids), pack["manifest"]["items"][i]["n_prompt"]
            f.write(struct.pack("<iii", n, k, n_prompt))
            f.write(ids.astype(np.int32).tobytes())
            f.write(pack["topk_ids"][rows][n_prompt - 1:].astype(np.int32).tobytes())
            b = it["text"].encode()
            f.write(struct.pack("<i", len(b)) + b + b"\0" * ((4 - len(b) % 4) % 4))


def read_out(pack: dict, path: Path) -> dict:
    k, raw, off, out = pack["topk_ids"].shape[1], path.read_bytes(), 0, {}
    for i, it in enumerate(pack["items"]):
        m = pack["manifest"]["items"][i]
        r = m["n_tokens"] - m["n_prompt"]
        lq = np.frombuffer(raw, np.float32, r * k, off).reshape(r, k)
        off += 4 * r * k
        am = np.frombuffer(raw, np.int32, r, off)
        off += 4 * r
        (nt,) = struct.unpack_from("<i", raw, off)
        toks = np.frombuffer(raw, np.int32, nt, off + 4)
        off += 4 + 4 * nt
        out[it["id"]] = (lq, am, toks)
    return out


def run_once(label: str, pack: dict, gguf: str, out_dir: Path) -> dict:
    work = CACHE / label
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    in_p, out_p, log_p = work / "mf.in", work / "mf.out", out_dir / f"{label}.log"
    write_in(pack, in_p)
    cmd = [str(HARNESS), "mf-score", "--model", gguf, "--mf-in", str(in_p), "--mf-out", str(out_p), "--cache-dir", str(work / "kernels"),
           "--tuning-trace", str(out_dir / f"{label}.tuning.jsonl"), "--verify-width", str(WIDTH)]
    res = {"config": label, "runtime": "magnitude", "runtime_version": os.environ["MAG_ENGINE_VERSION"],
           "pack": {k: pack["manifest"][k] for k in ("source", "prompt_set", "k", "positions")},
           "args": [bench.clean(a) for a in cmd[1:] if not a.startswith(str(work))], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "quiet_criteria": bench.QUIET}
    res["start_gate"] = bench.start_gate()
    baseline = bench.snapshot()
    lines = []
    env = {**os.environ, "XDG_CACHE_HOME": str(work / "xdg")}
    n_items, attempts, codes = len(pack["items"]), 0, []
    with open(log_p, "w") as log, bench.Monitor() as mon:
        mon.phase = "score"
        t0 = time.perf_counter()
        # Under desktop memory the engine can shrink its state room mid-run and refuse the next item's state
        # ("RequestState requires … available"). A fresh load resumes from the first unscored item, while each
        # load makes progress.
        while True:
            done = sum(1 for l in lines if "item" in l)
            attempts += 1
            p = subprocess.Popen(cmd + ["--skip", str(done)], stdout=subprocess.PIPE, stderr=log, text=True, env=env)
            mon.pids_fn = lambda: [p.pid]
            for line in p.stdout:
                line = line.strip()
                if line.startswith("{"):
                    lines.append(json.loads(line))
                    print(line, flush=True)
            codes.append(p.wait())
            progressed = sum(1 for l in lines if "item" in l) > done
            if codes[-1] == 0 or not progressed or mon.contaminated or mon.tripped:
                break
        res["wall_s"] = round(time.perf_counter() - t0, 1)
        mon.phase = "idle"
    scored = sum(1 for l in lines if "item" in l)
    res |= {"returncode": codes[-1], "loads": attempts, "returncodes": codes, "memory": mon.summary(baseline),
            "contaminated": mon.contaminated, "aborted": mon.tripped}
    res["responsive"] = bench.responsive(res["memory"], mon.tripped)
    res["worker"] = {"ready": [l for l in lines if l.get("ready")], "done": [l for l in lines if l.get("done")],
                     "items": [l for l in lines if "item" in l]}
    log_p.write_text(bench.clean(log_p.read_text(errors="ignore")))
    if codes[-1] != 0 or scored != n_items or mon.contaminated or mon.tripped:
        return res
    out = read_out(pack, out_p)
    per, tokcheck = {}, {}
    for i, it in enumerate(pack["items"]):
        _, rows = item_rows(pack, i)
        c = pack["manifest"]["items"][i]["n_prompt"] - 1
        lq, am, toks = out[it["id"]]
        ref_lp, ref_ids = pack["topk_lp"][rows][c:], pack["topk_ids"][rows][c:]
        per[it["id"]] = (kld_topk(ref_lp, lq), top1_agree(ref_ids, ref_lp, am))
        tokcheck[it["id"]] = bool(np.array_equal(toks, np.array(it["text_ids"], np.int32)))
    res["quality_response_only"] = report(pack, per)
    res["quality_response_only"]["items"] = {k: {"mean_kld": float(v[0].mean()), "top1": float(v[1].mean())} for k, v in per.items()}
    res["tokenizer_check"] = {"pass": all(tokcheck.values()), "mismatched_items": [k for k, v in tokcheck.items() if not v]}
    return res


def main():
    label, pack_dir, gguf = sys.argv[1:]
    pack = load_pack(Path(pack_dir))
    out_dir = Path(os.environ.get("MF_OUT", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(bench.QUIET["retries"] + 1):
        res = run_once(label, pack, gguf, out_dir)
        if not res["contaminated"]:
            break
        cdir = out_dir / "contaminated"
        cdir.mkdir(exist_ok=True)
        (cdir / f"{label}.{int(time.time())}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"contaminated": res["contaminated"], "retry": attempt < bench.QUIET["retries"]}), flush=True)
    res["machine"] = {"chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
                      "mem_gib": round(bench.psutil.virtual_memory().total / bench.GiB)}
    (out_dir / f"{label}.json").write_text(json.dumps(res, indent=1))
    r = res.get("quality_response_only") or {}
    print(json.dumps({"config": label, "band_response_only": r.get("band"), "response_only": r.get("whole"),
                      "8k_response_only": (r.get("domains") or {}).get("long_8k"), "tokenizer_check": res.get("tokenizer_check"),
                      "wall_s": res.get("wall_s"), "responsive": res["responsive"], "aborted": res["aborted"],
                      "returncode": res["returncode"]}), flush=True)


if __name__ == "__main__":
    main()
