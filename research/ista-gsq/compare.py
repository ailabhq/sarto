#!/usr/bin/env python3
"""One table per model: every scored file's size, response-token Quality loss, band and 8K benchmark.

Trunk bytes leave out Qwen's MTP layer (blk.64, only in Unsloth's file), which scoring and serving never use.
Unsloth's scores are the ones already measured (results/unsloth-scores/, copied from the draft-reference-packs and
table-mix branches); their benchmarks are this ticket's same-disk controls.

Usage: compare.py RESULTS_DIR > results/compare.md
"""
import json
import sys
from pathlib import Path

ORDER = {
    "qwen": ["qwen-gsq-iq2xs", "qwen-gsq-iq2s", "qwen-gsq-iq3xxs", "qwen-ud-iq3xxs", "qwen-gsq-iq3s"],
    "ink": ["ink-gsq-iq2s", "ink-ud-q2kxl", "ink-gsq-q2kxl", "ink-gsq-iq3xxs", "ink-gsq-iq3s", "ink-ud-iq3xxs"],
}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    r = Path(sys.argv[1])
    out = {}
    for model, labels in ORDER.items():
        print(f"\n### {model}\n")
        print("| File | GB (trunk GB) | Mean KLD | p99 KLD | Top-1 | 8K slice KLD / top-1 | Band | 8K tok/s | Responsive | Tokenizer check |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for label in labels:
            h = load(r / "headers" / f"{label}.json")
            mtp = sum(t["nbytes"] for n, t in h["tensors"].items() if n.startswith("blk.64.")) if model == "qwen" else 0
            size = f"{h['file_bytes'] / 1e9:.2f}" + (f" ({(h['file_bytes'] - mtp) / 1e9:.2f})" if mtp else "")
            s = load(r / "unsloth-scores" / f"{label}.json") if "-ud-" in label else load(r / f"{label}-llamacpp-fit-b128.json")
            b = load(r / f"{label}-ssd-llamacpp-fit.json")
            row = {"file_bytes": h["file_bytes"]}
            cells = [f"`{h['file'].split('/')[-1].replace('.gguf_file', '.gguf')}`", size]
            if s and s.get("quality_response_only"):
                q = s["quality_response_only"]
                w, k = q["whole"], q["domains"]["long_8k"]
                row |= {"mean_kld": w["mean_kld"], "p99_kld": w["p99_kld"], "top1": w["top1"], "kld_8k": k["mean_kld"], "top1_8k": k["top1"],
                        "band": q["band"], "tokenizer_pass": s["tokenizer_check"]["pass"], "scorer_responsive": s.get("responsive")}
                cells += [f"{w['mean_kld']:.4f}", f"{w['p99_kld']:.3f}", f"{w['top1']:.1%}", f"{k['mean_kld']:.4f} / {k['top1']:.1%}", q["band"]]
            else:
                cells += ["-"] * 5
            if b:
                row |= {"gen_tps_at_8k": b.get("gen_tps_at_8k"), "responsive": b.get("responsive"), "usable": b.get("usable")}
                cells += [f"{b.get('gen_tps_at_8k')}", "yes" if b.get("responsive") else "no"]
            else:
                cells += ["-", "-"]
            cells.append("pass" if row.get("tokenizer_pass") else ("-" if "tokenizer_pass" not in row else "FAIL"))
            out[label] = row
            print("| " + " | ".join(cells) + " |")
    (r / "compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
