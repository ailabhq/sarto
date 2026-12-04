#!/usr/bin/env python3
"""Tables of the Magnitude runs: results/compare.{json,md}. Usage: compare_magnitude.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def gib(v):
    return None if v is None else round(v, 2)


def bench_row(d: dict) -> dict:
    m, cold = d.get("memory") or {}, d.get("req_8k_cold") or {}
    err = d.get("error") or d.get("aborted")
    if err and "runtime exited" in err:  # the engine's own last line says why
        err = next((l for l in reversed(d.get("log_excerpt") or []) if l.startswith("magnitude-engine:")), err)
    census = (d.get("engine_memory") or {}).get("census") or {}
    ram = next((s for s in census.get("stores", []) if s["store"] == "HostRam"), {})
    experts = (census.get("serving") or {}).get("experts") or {}
    return {"config": d["config"], "disk": "internal" if "-internal-" in d["config"] else "USB SSD",
            # Placement after the run (/v1/memory): unified memory is one store, HostRam; experts not in the bank stay on disk.
            "weights_ram_gib": gib(ram.get("model_bytes", 0) / 2**30) if ram else None,
            "expert_slots": f"{experts['slots']}/{experts['experts']}" if experts else None,
            "experts_disk_gib": gib(experts["disk_bytes"] / 2**30) if experts else None,
            "load_s": d.get("load_s"), "tok_s_8k": d.get("gen_tps_at_8k"),
            "short_tok_s": (d.get("req_short") or {}).get("gen_tps"), "prefill_8k_s": cold.get("prompt_s"),
            "accepted": f"{cold['draft_n_accepted']}/{cold['draft_n']}" if cold.get("draft_n") else None,
            "peak_wired_gib": gib(m.get("peak_wired_gib")), "swap_gib": gib(m.get("swapouts_gib")),
            "responsive": d.get("responsive"), "usable": d.get("usable"),
            "note": (err.split(": ", 1)[-1][:140] if err else None)}


def main():
    benches = [bench_row(json.loads(p.read_text())) for p in sorted(R.glob("*-mag-*.json"))
               if not p.name.endswith((".samples.json", ".tuning.json")) and "-mag-fit" not in p.name]
    scores = []
    for p in sorted(R.glob("*-mag-fit.json")):
        d = json.loads(p.read_text())
        q = d.get("quality_response_only") or {}
        scores.append({"config": d["config"], "band": q.get("band"), **{f"whole_{k}": (q.get("whole") or {}).get(k)
                       for k in ("mean_kld", "p99_kld", "top1")}, "kld_8k": ((q.get("domains") or {}).get("long_8k") or {}).get("mean_kld"),
                       "top1_8k": ((q.get("domains") or {}).get("long_8k") or {}).get("top1"),
                       "tokenizer_check": (d.get("tokenizer_check") or {}).get("pass"), "loads": d.get("loads"),
                       "wall_s": d.get("wall_s"), "responsive": d.get("responsive")})
    (R / "compare.json").write_text(json.dumps({"benchmarks": benches, "scores": scores}, indent=1))
    cols = list(benches[0])
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |" for r in benches]
    if scores:
        sc = list(scores[0])
        md += ["", "| " + " | ".join(sc) + " |", "|" + "---|" * len(sc)]
        md += ["| " + " | ".join("" if r[c] is None else (f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])) for c in sc) + " |"
               for r in scores]
    (R / "compare.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
