#!/usr/bin/env python3
"""Does the pinned llama.cpp (22b99122e) load magnitudedev/Inkling-2-Mini-GGUF's NVFP4 file?

The Baseline harness's own run (cold load behind the quiet gate, memory sampler, kill-switch, Responsive rule) with
llama-server on that one file, the same arguments as every other llama.cpp run of these tickets. If the load fails, the
run ends there and the result records the runtime's error; if it loads, the harness goes on to its 8K benchmark.

Environment: MF_ROOT as in the harness (models/ista/Inkling-2-Mini-NVFP4.gguf, llama.cpp/build/bin at the pin),
MF_HARNESS = the harness directory (research/baseline/harness of the baseline-benchmarks branch).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["MF_HARNESS"])
import bench  # noqa: E402

bench.QUIET["available_gib_min"] = float(os.environ.get("MF_GATE_AVAILABLE_GIB", 6))
NAME = "ink-magnitude-nvfp4-llamacpp-fit"
bench.CONFIGS[NAME] = dict(
    runtime="llamacpp",
    model={"repo": "magnitudedev/Inkling-2-Mini-GGUF", "file": "Inkling-2-Mini-NVFP4.gguf", "local": "ista/Inkling-2-Mini-NVFP4.gguf",
           "revision": "8cba23b1a0854924e711de3192001c9cf1976f6a"},
    args=[])

if __name__ == "__main__":
    r = bench.run(NAME)
    m = r["memory"]
    print(json.dumps({**{k: r.get(k) for k in ("config", "load_s", "gen_tps_at_8k", "responsive", "usable", "aborted", "error")},
                      **{k: m[k] for k in ("peak_proc_rss_gib", "peak_wired_gib", "swapouts_gib")}}), flush=True)
