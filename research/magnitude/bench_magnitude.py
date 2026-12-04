#!/usr/bin/env python3
"""bench.py's 8K benchmark (cold load, memory sampled every 0.5 s, latency probes, kill-switch, Responsive) with
Magnitude's headless `magnitude-engine` as the runtime, one build at a time, with and without its drafter.

The engine is built from source at a pinned commit ($MAG_ENGINE). Every config starts from an empty kernel cache and
an empty user program store, so `load_s` includes the first-load kernel tuning, and `--tuning-trace` records it.
The prompt is the exact 8,000-token text the llama.cpp runs used for the same Source (prompts/), sent as one user
message, since the engine serves chat only; context is 8,704 tokens, as llama.cpp's CTX.

Usage: bench_magnitude.py CONFIG [CONFIG ...]   (`bench_magnitude.py list`)
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "baseline" / "harness"))
import bench  # noqa: E402

bench.QUIET["available_gib_min"] = float(os.environ.get("MF_GATE_AVAILABLE_GIB", 6))
ENGINE = Path(os.environ["MAG_ENGINE"])
ENGINE_VERSION = os.environ["MAG_ENGINE_VERSION"]
CACHE = Path(os.environ["MAG_CACHE"])
_is_runtime = bench.is_runtime
bench.is_runtime = lambda argv: _is_runtime(argv) or (bool(argv) and os.path.basename(argv[0]) == "magnitude-engine")

QWEN_PROMPT = HERE / "prompts" / "qwen.txt"
INK_PROMPT = HERE / "prompts" / "inkling.txt"


class Magnitude:
    name = "magnitude"

    def __init__(self, cfg, log):
        self.cfg, self.log = cfg, log
        self.path = bench.MODELS / cfg["model"]["local"]
        self.url = f"http://127.0.0.1:{bench.PORT}"

    def version(self):
        return ENGINE_VERSION

    def start(self) -> float:
        label = self.cfg["label"]
        cache = CACHE / label
        shutil.rmtree(cache, ignore_errors=True)
        (cache / "xdg").mkdir(parents=True)
        cmd = [str(ENGINE), "--model", str(self.path), "--no-projector", "--port", str(bench.PORT),
               "--cache-dir", str(cache / "kernels"), "--tuning-trace", str(bench.OUT / f"{label}.tuning.json"),
               "--telemetry", "http://127.0.0.1:9/v1/traces", "--method", self.cfg["method"]]
        if self.cfg.get("context") is not None:
            cmd += ["--context-tokens", str(self.cfg["context"])]
        if self.cfg.get("draft"):
            cmd += ["--draft", str(bench.MODELS / self.cfg["draft"])]
        self.cmdline = bench.clean(" ".join(cmd))
        bench.port_free()
        env = {**os.environ, "XDG_CACHE_HOME": str(cache / "xdg")}
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        load_s = bench.wait_http(self.url + "/health", self.proc, 3600, ok=lambda r: r.status_code == 200 and r.json().get("ready", True))
        self.served = requests.get(self.url + "/health", timeout=10).json()["model"]
        return load_s

    def pids(self):
        return [self.proc.pid] if hasattr(self, "proc") else []

    def prompt(self, _corpus):
        return (QWEN_PROMPT if self.cfg["source"] == "qwen" else INK_PROMPT).read_text()

    def generate(self, prompt, n, cache):
        t = time.perf_counter()
        r = requests.post(self.url + "/v1/chat/completions", json={
            "model": self.served, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0, "ignore_eos": True,
            "cache_prompt": cache}, timeout=3600)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        d = r.json()
        tm, msg = d["timings"], d["choices"][0]["message"]
        rnd = lambda v: round(v, 2) if isinstance(v, (int, float)) else v
        return {"wall_s": rnd(time.perf_counter() - t), "prompt_n": tm["prompt_n"], "cached_n": tm["cache_n"],
                "prompt_tps": rnd(tm["prompt_per_second"]), "prompt_s": rnd(tm["prompt_ms"] / 1e3),
                "ttft_s": rnd(tm["time_to_first_token_ms"] / 1e3), "gen_n": tm["predicted_n"], "gen_tps": rnd(tm["predicted_per_second"]),
                "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                "sample": ((msg.get("reasoning_content") or "") + (msg.get("content") or ""))[:300]}

    def derive_decode(self, _prompt, res):
        """Not a decode derivation: bench.py's post-run hook, used to record what the engine reports about itself."""
        for k, path in (("engine_health", "/health"), ("engine_memory", "/v1/memory")):
            try:
                res[k] = requests.get(self.url + path, timeout=10).json()
            except Exception as e:  # recorded, not fatal
                res[k] = {"error": bench.clean(str(e))}

    def stop(self):
        self.proc.send_signal(signal.SIGINT)
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()


bench.RUNTIMES["magnitude"] = Magnitude
# The engine's own lines (load stages, placement, refusals) belong in each result's log excerpt.
bench.interesting = lambda text: [bench.clean(l) for l in text.splitlines()
                                  if re.search(r"magnitude-engine:|experts are placed|WARN|ERROR", l)][:80]

DFLASH2_INK = {"method": "dflash2", "draft": "Inkling-2-Mini-DFlash2-BF16.gguf"}  # Magnitude's catalog drafter
DFLASH2_QWEN = {"method": "dflash2", "draft": "Qwen3.8-27B-DFlash2-Q8_0.gguf"}
BUILDS = {
    # label: (source, model file under $MF_ROOT/models/ista, {variant: drafter config}); every build also runs plain.
    # Catalog rungs: Qwen GSQ-RCO IQ2_S and IQ3_S; Inkling GSQ-RCO Q2_K_XL, IQ3_S and Magnitude's NVFP4, each with the
    # catalog's DFlash2 drafter. Unsloth UD-IQ3_XXS is sarto's bar, with its own drafter (built-in MTP; Unsloth DSpark).
    "qwen-ud-iq3xxs": ("qwen", "Qwen3.8-27B-UD-IQ3_XXS.gguf", {"mtp": {"method": "mtp"}}),
    "qwen-gsq-iq2s": ("qwen", "Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf", {"dflash2": DFLASH2_QWEN}),
    "qwen-gsq-iq3xxs": ("qwen", "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.gguf", {"dflash2": DFLASH2_QWEN}),  # the ticket's rung
    "qwen-gsq-iq3s": ("qwen", "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf", {"dflash2": DFLASH2_QWEN}),
    "ink-ud-iq3xxs": ("inkling", "Inkling-2-Mini-UD-IQ3_XXS.gguf",
                      {"dspark": {"method": "dspark", "draft": "unsloth-dspark-Inkling-2-Mini-Q8_0.gguf"}}),
    "ink-gsq-q2kxl": ("inkling", "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf", {"dflash2": DFLASH2_INK}),
    "ink-gsq-iq3s": ("inkling", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", {"dflash2": DFLASH2_INK}),
    "ink-mag-nvfp4": ("inkling", "Inkling-2-Mini-NVFP4.gguf",
                      {"dflash2": DFLASH2_INK, "dspark": {"method": "dspark", "draft": "Inkling-2-Mini-DSpark.gguf"}}),
}
CONFIGS = {}
for b, (source, file, drafters) in BUILDS.items():
    for variant, drafter in {"plain": {"method": "plain"}, **drafters}.items():
        label = f"{b}-mag-{variant}"
        cfg = {"runtime": "magnitude", "label": label, "source": source, "context": bench.CTX, "method": drafter["method"],
               "model": {"file": file, "local": f"ista/{file}"}}
        if "draft" in drafter:
            cfg["draft"] = f"ista/{drafter['draft']}"
        CONFIGS[label] = cfg
# Builds at Magnitude's default context (the GGUF's declared maximum, as the catalog serves it) and default method.
for name in ("ink-mag-nvfp4-mag-dflash2", "qwen-gsq-iq2s-mag-dflash2"):
    label = name.rsplit("-mag-", 1)[0] + "-mag-default"
    CONFIGS[label] = {**CONFIGS[name], "label": label, "context": None, "method": "auto"}
# Internal-disk controls: the same file read from the Mac's internal disk ($MF_ROOT/models/internal/, copied there
# for the run and removed after), since streamed experts make decode bound by the disk's read speed.
for name in ("ink-gsq-q2kxl-mag-plain", "ink-gsq-q2kxl-mag-dflash2", "ink-ud-iq3xxs-mag-plain", "ink-mag-nvfp4-mag-plain",
             "ink-mag-nvfp4-mag-dflash2", "ink-mag-nvfp4-mag-dspark", "ink-mag-nvfp4-mag-default"):
    cfg = CONFIGS[name]
    base, variant = name.rsplit("-mag-", 1)
    label = f"{base}-internal-mag-{variant}"
    CONFIGS[label] = {**cfg, "label": label, "model": {**cfg["model"], "local": f"internal/{cfg['model']['file']}"}}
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
