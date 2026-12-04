#!/usr/bin/env python3
"""bench.py's 8K benchmark (llama.cpp `--fit`, the Baseline's arguments) for ISTA-DASLab's GSQ-RCO GGUFs and, as a
same-disk control, Unsloth's UD-IQ3_XXS of both models, all read from $MF_ROOT/models/ista/ (the external SSD).
table-mix/bench_mix.py, with these files.

Usage: bench_ista.py CONFIG [CONFIG ...]   (`bench_ista.py list`)
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline" / "harness"))
import bench  # noqa: E402

bench.QUIET["available_gib_min"] = float(os.environ.get("MF_GATE_AVAILABLE_GIB", 6))

ISTA_QWEN = "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"
ISTA_INK = "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
FILES = {
    "qwen-gsq-iq2xs": (ISTA_QWEN, "Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf"),
    "qwen-gsq-iq2s": (ISTA_QWEN, "Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf"),
    "qwen-gsq-iq3xxs": (ISTA_QWEN, "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.gguf"),
    "qwen-gsq-iq3s": (ISTA_QWEN, "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf"),
    "ink-gsq-iq2s": (ISTA_INK, "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"),
    "ink-gsq-q2kxl": (ISTA_INK, "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"),
    "ink-gsq-iq3xxs": (ISTA_INK, "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf"),
    "ink-gsq-iq3s": (ISTA_INK, "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"),
    "qwen-ud-iq3xxs": (bench.QWEN_GGUF, "Qwen3.8-27B-UD-IQ3_XXS.gguf"),
    "ink-ud-iq3xxs": (bench.INK_GGUF, "Inkling-2-Mini-UD-IQ3_XXS.gguf"),
}
CONFIGS = {f"{k}-ssd-llamacpp-fit": dict(runtime="llamacpp", model={"repo": repo, "file": file, "local": f"ista/{file}"}, args=[])
           for k, (repo, file) in FILES.items()}
bench.CONFIGS |= CONFIGS

if __name__ == "__main__":
    if sys.argv[1:] == ["list"]:
        sys.exit(print("\n".join(CONFIGS)))
    for n in sys.argv[1:]:
        for attempt in range(bench.QUIET["retries"] + 1):
            r = bench.run(n)
            if not r.get("contaminated"):
                break
            print(json.dumps({"config": n, "contaminated": r["contaminated"], "retry": attempt < bench.QUIET["retries"]}), flush=True)
        m = r["memory"]
        print(json.dumps({**{k: r.get(k) for k in ("config", "load_s", "gen_tps_at_8k", "responsive", "usable", "aborted", "error")},
                          **{k: m[k] for k in ("peak_proc_rss_gib", "peak_wired_gib", "swapouts_gib", "pressure", "window_ms")}}), flush=True)
