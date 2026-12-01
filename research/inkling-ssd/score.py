#!/usr/bin/env python3
"""Prefill-only scoring pass of a GGUF against the draft Inkling Reference pack, with the draft-packs scorer
(score_fit.py and llama-mf-score from the research/draft-reference-packs branch), under its quiet gate, Monitor and
kill-switch. Settings that differ from that branch: the kill-switch's critical-time budget is scaled to the planned
length of the pass, the quiet gate uses the 6 GiB floor of the later runs, other processes' CPU is recorded but
neither holds the start nor stops the run (the same policy as run_inkling.py), and llama-mf-score comes from the
llama.cpp tree in MF_LLAMA (Inkling's native NVFP4 needs >= 4c7344447).

Usage: score.py DRAFT_PACKS_DIR LABEL PLANNED_S GGUF [extra llama.cpp args]
  DRAFT_PACKS_DIR: research/draft-packs of a research/draft-reference-packs checkout (score/, pack/, packs/inkling)
"""
import os
import sys
from pathlib import Path

packs_dir, label, planned, gguf, *extra = sys.argv[1:]
score_dir = Path(packs_dir) / "score"
sys.path.insert(0, str(score_dir))
import score_fit  # noqa: E402  (puts its own bench.py on the path)

if "MF_LLAMA" in os.environ:
    score_fit.bench.LLAMA = Path(os.environ["MF_LLAMA"]) / "build" / "bin"
score_fit.bench.PLANNED_S = int(planned)
score_fit.bench.QUIET["available_gib_min"] = 6
score_fit.bench.QUIET["busy_checks"] = 10 ** 9
score_fit.bench.QUIET["cpu_percent_max"] = 100
sys.argv = ["score_fit.py", "llamacpp", label, str(Path(packs_dir) / "packs" / "inkling"), gguf, *extra]
score_fit.main()
