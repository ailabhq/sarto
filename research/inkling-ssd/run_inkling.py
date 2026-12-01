#!/usr/bin/env python3
"""Inkling 2 Mini at Source precision (experts in native NVFP4, the rest as in the Source or exactly upcast),
single-stream and batched decode at 8K context, with and without DSpark drafting. Every run goes through bench.py's
quiet gate and Monitor (Responsive probes and SIGKILL kill-switch), so each result says whether the machine stayed
Responsive.

Two runners:
  batched  llama-batched-bench: one 8,000-token prompt shared by N sequences (-pps, unified KV -kvu), then GEN
           decode steps for all N at once. No drafting.
  server   llama-server, N slots, optional DSpark drafting of up to K tokens: N distinct 8,000-token prompts
           (consecutive slices of llama.cpp's docs, as in the Baseline), prefilled first, then streamed together.

Usage:
  run_inkling.py batched NAME N GEN [--ub U] [--ngl L] [--planned S] [-- extra llama.cpp args]
  run_inkling.py server  NAME N K GEN [--ub U] [--ngl L] [--planned S] [-- extra llama.cpp args]
  --ngl L: L layers on the GPU (--fit off); default: what --fit chooses. The expert placement (--cpu-moe, the MoE
  cache) goes in the extra args.
  --planned S: planned run length; the kill-switch allows critical pressure for 5 % of it.

Environment: MF_MODEL (target GGUF), MF_DRAFT (DSpark draft GGUF), MF_OUT (results dir), MF_ROOT (llama.cpp build).
"""
import json
import os
import pty
import shlex
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import gate  # noqa: E402,F401  (6 GiB quiet-gate floor and scorer/converter processes counted as runtimes)

# Another session on the Mac loads 1.5-6 cores in bursts for hours, and these runs last 30 min to hours: other
# processes' CPU is recorded (memory.foreign_cores, foreign_procs_over_quarter_core) but neither stops a run (as in
# run_convert.py) nor holds its start. The start gate keeps its memory conditions (normal pressure, 6 GiB available,
# no other runtime), held for 60 s.
bench.QUIET["busy_checks"] = 10 ** 9
bench.QUIET["cpu_percent_max"] = 100

MODEL = Path(os.environ.get("MF_MODEL", "/Volumes/SSD1/sarto/gguf/Inkling-2-Mini-native.gguf"))
DRAFT = Path(os.environ.get("MF_DRAFT", "/Volumes/SSD1/sarto/gguf/dspark-Inkling-2-Mini-Q8_0.gguf"))
PROMPT = 8000
CTX_PER_SEQ = 8704
REPLAY_COMMIT = "d35dc4d"  # ggml-org/llama.cpp#31669, "GDN: use replay instead of rollback"
NVFP4_COMMIT = "4c7344447"  # ggml-org/llama.cpp#33062, "[Inkling 2] Support nvfp4 pass-through"


def spawn_logged(cmd: list, log) -> tuple:
    """Start cmd on a pseudo-terminal, so llama.cpp line-buffers its log, and copy every line to log with the
    seconds since start: a run killed by the kill-switch still shows how far it got."""
    master, slave = pty.openpty()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=slave, stderr=slave, close_fds=True)
    os.close(slave)
    t0 = time.time()

    def pump():
        buf = b""
        while True:
            try:
                data = os.read(master, 65536)
            except OSError:
                data = b""
            if not data:
                break
            buf += data
            *lines, buf = buf.split(b"\n")
            for line in lines:
                log.write(f"[{time.time() - t0:8.1f}] {line.decode(errors='replace').rstrip()}\n")
            log.flush()
        os.close(master)

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    return proc, th


def llama_commit() -> dict:
    src = bench.LLAMA.parent.parent
    head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    has = lambda c: subprocess.run(["git", "-C", src, "merge-base", "--is-ancestor", c, "HEAD"]).returncode == 0
    return {"commit": head, "has_gdn_replay_31669": has(REPLAY_COMMIT), "has_inkling_nvfp4_33062": has(NVFP4_COMMIT)}


def moe_cache_stats(log_text: str) -> list:
    """llama.cpp's MoE cache prints its totals when the context is freed: per device the hits, the misses (and how
    many of those the CPU computed) and the bytes uploaded, then the experts large batches copied from the cache."""
    return [l.split("llama_moe_cache: ", 1)[1].strip() for l in log_text.splitlines() if "llama_moe_cache: " in l
            and ("hit rate" in l or "large batches" in l or "MoE cache size" in l or "slots (" in l)]


def cold_cache() -> bool:
    """Purge the file cache when sudo allows it without a password; otherwise say the load was not cold."""
    return subprocess.run(["sudo", "-n", "/usr/sbin/purge"], capture_output=True).returncode == 0


# ---------------------------------------------------------------- batched-bench runner

def fit_placement(ctx: int, n: int, ub: int, extra: list) -> list:
    """The -ngl / -ot that --fit chooses for this context, sequence count and batch (llama-fit-params)."""
    cmd = [str(bench.LLAMA / "llama-fit-params"), "-m", str(MODEL), "-c", str(ctx), "-np", str(n),
           "-b", str(ub), "-ub", str(ub), "-fa", "on", *extra]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    args = shlex.split(out)
    return args[args.index("-ngl"):]  # drop "-c N": the context stays the one asked for


def run_batched(name: str, n: int, gen: int, ub: int, ngl, extra: list, log, mon, res):
    ctx = n * (PROMPT + gen + 256)
    res["placement"] = ["-ngl", str(ngl)] if ngl is not None else fit_placement(ctx, n, ub, extra)
    res["placement_from"] = "fixed" if ngl is not None else "llama-fit-params (--fit)"
    cmd = [str(bench.LLAMA / "llama-batched-bench"), "-m", str(MODEL), "-c", str(ctx), "-b", str(ub), "-ub", str(ub),
           "-npp", str(PROMPT), "-ntg", str(gen), "-npl", str(n), "-pps", "-kvu", "-fa", "on", "--output-format", "jsonl", "-lv", "4",
           *res["placement"], *extra]
    res["cmdline"] = bench.clean(" ".join(cmd))
    proc, pump = spawn_logged(cmd, log)
    mon.pids_fn = lambda: [proc.pid]
    mon.phase = "run"
    t = time.perf_counter()
    proc.wait()
    pump.join(10)
    res["wall_s"] = round(time.perf_counter() - t, 1)
    res["exit_code"] = proc.returncode
    log.flush()
    rows = [json.loads(l.split("] ", 1)[1]) for l in Path(log.name).read_text(errors="ignore").splitlines() if "] {" in l]
    if rows:
        r = rows[-1]
        res["batched_bench"] = r
        tg_tps = r.get("speed_tg")
        res["prefill_s"] = r.get("t_pp")
        res["prefill_tps"] = r.get("speed_pp")
        res["decode_tps"] = tg_tps
        res["decode_tok_per_h"] = round(tg_tps * 3600) if tg_tps else None
        res["per_stream_tps"] = round(tg_tps / n, 5) if tg_tps else None


# ---------------------------------------------------------------- server runner

class Stream:
    """One streamed /completion request: arrival time and token count of every chunk, then the final timings."""

    def __init__(self, url: str, tokens: list, gen: int):
        self.url, self.tokens, self.gen = url, tokens, gen
        self.chunks, self.timings, self.error = [], None, None
        self.t_start = None

    def __call__(self):
        self.t_start = time.time()
        body = {"prompt": self.tokens, "n_predict": self.gen, "temperature": 0, "ignore_eos": True, "cache_prompt": True,
                "stream": True, "return_tokens": True}
        try:
            with requests.post(self.url + "/completion", json=body, stream=True, timeout=(10, 6 * 3600)) as r:
                for line in r.iter_lines():
                    if not line.startswith(b"data: "):
                        continue
                    d = json.loads(line[6:])
                    if d.get("tokens"):
                        self.chunks.append((time.time(), len(d["tokens"])))
                    if d.get("stop"):
                        self.timings = d.get("timings")
        except Exception as e:  # a killed server ends the stream; the chunks so far are a result
            self.error = bench.clean(f"{type(e).__name__}: {e}")


def window(streams: list) -> dict:
    """Decode throughput while every stream was decoding: from the last stream's first token to the first
    stream's last token. Tokens counted are those arriving inside that window (first tokens excluded)."""
    firsts = [s.chunks[0][0] for s in streams if s.chunks]
    if len(firsts) < len(streams):
        return {}
    t0, t1 = max(firsts), min(s.chunks[-1][0] for s in streams)
    toks = sum(c for s in streams for t, c in s.chunks[1:] if t0 < t <= t1)
    steps = [b[0] - a[0] for s in streams for a, b in zip(s.chunks, s.chunks[1:]) if t0 <= a[0] and b[0] <= t1]
    if t1 <= t0 or not toks:
        return {"all_decoding_s": round(t1 - t0, 1), "tokens": toks}
    return {"all_decoding_s": round(t1 - t0, 1), "tokens": toks, "tps": round(toks / (t1 - t0), 5),
            "tok_per_h": round(toks / (t1 - t0) * 3600), "chunk_gap_s_median": round(statistics.median(steps), 1) if steps else None}


def tokens_per_step(requests_: list):
    """Mean tokens per target step from the server's timings: each step yields its own token plus the drafts
    accepted in it, so steps = predicted - accepted."""
    per = [r["predicted_n"] / (r["predicted_n"] - (r["draft_n_accepted"] or 0)) for r in requests_
           if r["predicted_n"] and r["predicted_n"] > (r["draft_n_accepted"] or 0)]
    return round(statistics.mean(per), 2) if per else None


def prefill(url: str, tokens: list, out: list, i: int):
    """Prefill one slot only (n_predict 0); its prompt stays cached in the slot, with a context checkpoint
    just before its end, so the decode request after it re-evaluates only the last few tokens."""
    try:
        r = requests.post(url + "/completion", json={"prompt": tokens, "n_predict": 0, "temperature": 0, "cache_prompt": True},
                          timeout=(10, 6 * 3600)).json()
        out[i] = {"end": time.time(), **{k: r["timings"].get(k) for k in ("prompt_n", "prompt_ms")}}
    except Exception as e:
        out[i] = {"end": time.time(), "error": bench.clean(f"{type(e).__name__}: {e}")}


def run_server(name: str, n: int, k: int, gen: int, ub: int, ngl, extra: list, log, mon, res):
    """Two phases, so that all N slots start decoding together: the server otherwise decodes the slots whose
    prompt is done alongside the others' prefill, and they can finish before the last slot starts. Phase 1
    prefills all N prompts at once (n_predict 0); phase 2 sends the same prompts streamed, cached in their slots
    (one context checkpoint per slot, -ctxcp 1), and decodes GEN tokens each."""
    rt = bench.LlamaCpp({"model": {"local": str(MODEL)}, "args": []}, log)
    rt.path = MODEL
    spec = ["--spec-type", "draft-dspark", "-md", str(DRAFT), "--spec-draft-n-max", str(k)] if k else []
    res["placement"] = ["--fit", "off", "-ngl", str(ngl)] if ngl is not None else ["--fit", "on"]
    cmd = [str(bench.LLAMA / "llama-server"), "-m", str(MODEL), "-c", str(CTX_PER_SEQ * n), "-np", str(n), "-fa", "on",
           "-b", str(ub), "-ub", str(ub), "--cache-ram", "0", "-ctxcp", "1", "--port", str(bench.PORT), "--no-webui", "-lv", "4",
           *res["placement"], *spec, *extra]
    res["cmdline"] = bench.clean(" ".join(cmd))
    bench.port_free()
    rt.proc, _ = spawn_logged(cmd, log)
    mon.pids_fn = rt.pids
    mon.phase = "load"
    try:
        res["load_s"] = round(bench.wait_http(rt.url + "/health", rt.proc, 3600), 1)
        text = bench.corpus()
        toks = requests.post(rt.url + "/tokenize", json={"content": text}).json()["tokens"]
        if len(toks) < n * PROMPT:
            raise RuntimeError(f"corpus has {len(toks)} tokens, {n * PROMPT} needed")
        prompts = [toks[i * PROMPT:(i + 1) * PROMPT] for i in range(n)]
        mon.phase = "prefill@8k"
        pre, t = [None] * n, time.time()
        ths = [threading.Thread(target=prefill, args=(rt.url, p, pre, i), daemon=True) for i, p in enumerate(prompts)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        res["prefill"] = [{**p, "end": round(p["end"] - t, 1)} for p in pre]
        if any("error" in p for p in pre):
            raise RuntimeError("prefill failed")
        res["prefill_all_s"] = max(p["end"] for p in res["prefill"])
        res["prefill_tps"] = round(n * PROMPT / res["prefill_all_s"], 2)
        streams = [Stream(rt.url, p, gen) for p in prompts]
        mon.phase = "gen@8k"
        t = time.time()
        ths = [threading.Thread(target=s, daemon=True) for s in streams]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        res["requests"] = []
        for s in streams:
            tm = s.timings or {}
            res["requests"].append({
                "first_token_s": round(s.chunks[0][0] - t, 1) if s.chunks else None,
                "tokens": sum(c for _, c in s.chunks), "error": s.error,
                "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "predicted_n": tm.get("predicted_n"),
                "predicted_ms": tm.get("predicted_ms"), "predicted_per_second": tm.get("predicted_per_second"),
                "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
                "chunks": [[round(ct - t, 2), c] for ct, c in s.chunks]})
        res["decode"] = window(streams)
        res["decode_tps"] = res["decode"].get("tps")
        res["decode_tok_per_h"] = res["decode"].get("tok_per_h")
        dn = sum(r["draft_n"] or 0 for r in res["requests"])
        if dn:
            res["draft_acceptance"] = round(sum(r["draft_n_accepted"] or 0 for r in res["requests"]) / dn, 3)
        res["tokens_per_step"] = tokens_per_step(res["requests"])
    finally:
        mon.phase = "unload"
        rt.stop()


def usb_storage_resets(since: str) -> list:
    """Times the kernel reset a USB mass-storage device since `since` (the project SSD reset under sustained reads;
    the third reset of the first night's campaign never re-enumerated and unmounted the volume mid-run)."""
    out = subprocess.run(["log", "show", "--start", since, "--style", "compact", "--predicate",
                          'process == "kernel" AND eventMessage CONTAINS "will be reset"'],
                         capture_output=True, text=True).stdout
    return [l[:23] for l in out.splitlines() if "will be reset" in l]


# ---------------------------------------------------------------- one run

def once(kind: str, name: str, label: str, n: int, k: int, gen: int, ub: int, ngl, planned: int, extra: list) -> dict:
    log_path = bench.OUT / f"{label}.log"
    res = {"config": label, "runner": kind, "n_seq": n, "draft_k": k, "gen_tokens": gen, "prompt_tokens": PROMPT, "ubatch": ub,
           "model": MODEL.name, "model_bytes": MODEL.stat().st_size, "draft": DRAFT.name if k else None,
           "volume": bench.clean(str(MODEL.parent)), "llama_cpp": llama_commit(), "extra_args": extra,
           "responsive_criteria": {**bench.RESPONSIVE, "planned_s": planned}, "quiet_criteria": bench.QUIET,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    log_since = time.strftime("%Y-%m-%d %H:%M:%S")
    res["cold_cache"] = cold_cache()
    res["start_gate"] = bench.start_gate()
    baseline = bench.snapshot()
    res["file_backed_at_start_gib"] = round(baseline["file_backed"] / bench.GiB, 2)
    with open(log_path, "w") as log, bench.Monitor() as mon:
        try:
            if kind == "batched":
                run_batched(name, n, gen, ub, ngl, extra, log, mon, res)
            else:
                run_server(name, n, k, gen, ub, ngl, extra, log, mon, res)
        except Exception as e:  # a failure is a result too
            res["error"] = bench.clean(f"{type(e).__name__}: {e}")
        time.sleep(3)
    res["memory"] = mon.summary(baseline)
    res["contaminated"] = mon.contaminated
    res["aborted"] = mon.tripped
    res["responsive"] = bench.responsive(res["memory"], mon.tripped)
    res["usb_storage_resets"] = usb_storage_resets(log_since)
    res["volume_lost"] = not MODEL.exists()
    # "Does one >= 500 ms pause with memory pressure never critical fail Responsive, or is the run retried?":
    # a kill on a hang with pressure never critical is a Stall, run once more; reaching critical is a memory failure.
    res["stall"] = bool(mon.tripped and res["memory"]["max_pressure_level"] < 4 and not mon.contaminated)
    log_text = log_path.read_text(errors="ignore")
    res["log_excerpt"] = bench.interesting(log_text)
    res["moe_cache"] = moe_cache_stats(log_text)
    log_path.write_text(bench.clean(log_path.read_text(errors="ignore")))
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    # A run whose weights' volume disappeared measured the disconnect, not the model: kept apart, so the campaign
    # runs it again once the volume is back.
    out = bench.OUT / "lost" if res["volume_lost"] else bench.OUT
    out.mkdir(exist_ok=True)
    if res["volume_lost"]:
        log_path = log_path.rename(out / log_path.name)
    (out / f"{label}.json").write_text(json.dumps(res, indent=2))
    (out / f"{label}.samples.json").write_text(json.dumps({"samples": mon.samples}, separators=(",", ":")))
    brief = {k: res.get(k) for k in ("config", "load_s", "prefill_tps", "decode_tps", "decode_tok_per_h", "draft_acceptance",
                                     "tokens_per_step", "responsive", "stall", "aborted", "contaminated", "error")}
    brief |= {k: res["memory"][k] for k in ("peak_wired_gib", "swapouts_gib", "pageins_gib", "pressure", "window_ms", "timer_late_ms", "spawn_ms")}
    print(json.dumps(brief), flush=True)
    return res


def main(argv: list):
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    opts = {"--ub": "512", "--planned": "3600", "--ngl": None}
    for o in list(opts):
        if o in argv:
            i = argv.index(o)
            opts[o] = argv[i + 1]
            del argv[i:i + 2]
    kind, name = argv[0], argv[1]
    ub, planned = int(opts["--ub"]), int(opts["--planned"])
    ngl = int(opts["--ngl"]) if opts["--ngl"] is not None else None  # None: the placement --fit chooses
    if kind == "batched":
        n, k, gen = int(argv[2]), 0, int(argv[3])
    else:
        n, k, gen = int(argv[2]), int(argv[3]), int(argv[4])
    bench.PLANNED_S = planned  # the kill-switch's critical-time budget is a share of the planned run length
    bench.OUT.mkdir(parents=True, exist_ok=True)
    runs, stalls, contaminated = 0, 0, 0
    while True:
        runs += 1
        res = once(kind, name, name if runs == 1 else f"{name}.{runs}", n, k, gen, ub, ngl, planned, extra)
        if res["volume_lost"]:
            break
        elif res["contaminated"] and contaminated < bench.QUIET["retries"]:
            contaminated += 1
        elif res["stall"] and stalls == 0:
            stalls += 1
        else:
            break


if __name__ == "__main__":
    main(sys.argv[1:])
