# ISTA-DASLab GSQ-RCO builds against Unsloth's UD builds on the M4 16 GB

Ticket: [Do ISTA-DASLab's GSQ-RCO builds of both reference models lose less than Unsloth's UD builds at the same size on the M4 16 GB?](https://github.com/ailabhq/sarto/issues/57)

## Answer

**No.** At the same size, GSQ-RCO roughly ties Unsloth for Qwen and loses more for Inkling. This is measured on the Source's response tokens against the draft Reference packs. GSQ-RCO's Inkling builds run 13–33% faster, but speed above 5 tok/s doesn't choose between Usable candidates.

| Comparison (response tokens, mean KLD) | Unsloth | GSQ-RCO at the same size |
|---|---|---|
| Qwen, 10.58 GB without the MTP layer (UD-IQ3_XXS) | 0.060 | ≈ 0.057–0.060 (between IQ3_XXS at 10.09 GB, 0.072, and IQ3_S at 11.77 GB, 0.033) |
| Inkling, 11.66 GB (UD-IQ3_XXS) | **0.020** | ≈ 0.024–0.025 (IQ3_S at 11.43 GB: 0.027) |
| Inkling, 9.14 GB (UD-Q2_K_XL) | **0.049** | ≈ 0.079–0.081 (between IQ2_S at 8.98 GB, 0.087, and Q2_K_XL at 9.79 GB, 0.056) |

The "same size" values are interpolated between the two GSQ-RCO files around each Unsloth size, linearly and in log KLD (the two bounds shown). For the Inkling row at 11.66 GB they are extrapolated from IQ3_XXS and IQ3_S. Unsloth's Qwen file carries the 0.35 GB MTP layer, which scoring and serving never use, and sarto's mixes drop it ([How does sarto's converter choose a type for each tensor to hit a target file size?](https://github.com/ailabhq/sarto/issues/35)). So Qwen is compared on the bytes outside it. On whole-file bytes (10.93 GB), GSQ-RCO would be ≈ 0.049–0.052, about 15% better.

## Scores and benchmarks

Pinned llama.cpp `22b99122e`, `--fit`, f16 KV. Scoring: `llama-mf-score` at `-c 8704 -fa on -b 128 -ub 128`, response tokens decide (whole corpus, 11,273 Qwen / 12,408 Inkling positions; the 8K slice is 512 positions). Bands use the provisional thresholds (KLD 0.02 / 0.10, top-1 97% / 88%). Benchmark: `bench.py` at 8K under `--fit`, every model read from the same external USB SSD. Every file passed the tokenizer check and matched its Hugging Face sha256 (`results/files/`).

### Qwen3.8-27B

| File | GB (without MTP) | Mean KLD | p99 KLD | Top-1 | 8K slice KLD / top-1 | Band | 8K tok/s | Responsive |
|---|---|---|---|---|---|---|---|---|
| GSQ-RCO IQ2_XS | 8.42 | 0.168 | 1.67 | 86.3% | 0.033 / 95.3% | Rejected | 7.75 | yes |
| GSQ-RCO IQ2_S | 9.26 | 0.110 | 1.11 | 88.9% | 0.024 / 97.1% | Rejected | 7.56 | yes |
| GSQ-RCO IQ3_XXS | 10.09 | 0.072 | 0.73 | 91.2% | 0.013 / 97.9% | Lossy | 7.33 | yes |
| **Unsloth UD-IQ3_XXS** | 10.93 (10.58) | **0.060** | 0.53 | 91.8% | 0.019 / 97.7% | Lossy | 7.04 | yes |
| GSQ-RCO IQ3_S | 11.77 | 0.033 | 0.33 | 94.2% | 0.007 / 97.9% | Lossy | **4.55** | yes |

- **GSQ-RCO IQ3_S is the best Qwen build measured so far, but it isn't Usable on this Mac.** It decodes at 4.3–5.0 tok/s with 18.9 GiB swapped out and peak wired memory at 12.7 GiB. Scoring it took 13.6 min with 21 GiB swapped, against about 7 min for the other files. `[INFERENCE]` On a Device profile with more memory it would be the Qwen Fit.
- **GSQ-RCO's 8K slice is better at every size,** even where the whole corpus is worse (IQ3_XXS: 0.013 against Unsloth's 0.019).

### Inkling 2 Mini

| File | GB | Mean KLD | p99 KLD | Top-1 | 8K slice KLD / top-1 | Band | 8K tok/s | Responsive |
|---|---|---|---|---|---|---|---|---|
| GSQ-RCO IQ2_S | 8.98 | 0.087 | 0.92 | 90.5% | 0.010 / 98.0% | Lossy | 19.24 | yes |
| **Unsloth UD-Q2_K_XL** | 9.14 | **0.049** | 0.50 | 92.7% | 0.009 / 98.4% | Lossy | (15.3 in #18) | (yes) |
| GSQ-RCO Q2_K_XL | 9.79 | 0.056 | 0.62 | 92.3% | 0.008 / 97.7% | Lossy | 18.35 | yes |
| GSQ-RCO IQ3_XXS | 10.61 | 0.039 | 0.41 | 93.9% | 0.006 / 98.6% | Lossy | 18.07 | yes |
| GSQ-RCO IQ3_S | 11.43 | 0.027 | 0.29 | 94.9% | 0.004 / 98.6% | Lossy | 16.33 | yes |
| **Unsloth UD-IQ3_XXS** | 11.66 | **0.020** | 0.20 | 95.4% | 0.004 / 99.6% | Lossy | 14.43 | yes (2nd run) |

- **Unsloth wins at both sizes.** GSQ-RCO Q2_K_XL is 0.65 GB larger than Unsloth's UD-Q2_K_XL and still loses more.
- **GSQ-RCO's Inkling builds are faster.** They decode at 16.3–19.2 tok/s against 14.4 for Unsloth's UD-IQ3_XXS, with less swap (0.3–7.8 GiB against 14.0). They carry no NVFP4. `[INFERENCE]` Their experts are Q2_0 / IQ-quants / IQ4_NL, which take the faster Metal paths.
- **Unsloth's UD-IQ3_XXS control failed Responsive on its first run.** A ≥ 500 ms pause hit at 8K generation, with 9.1 GiB swapped and 2.1 s of critical pressure. Under the Stall rule, critical pressure makes that a memory failure ([Does one ≥ 500 ms pause with memory pressure never critical fail Responsive, or is the run retried?](https://github.com/ailabhq/sarto/issues/32)). It ran once more at the end of the queue as a second measurement of the day's conditions, not as a retry. It passed at 14.43 tok/s. Both runs are kept (`results/ink-ud-control-run1/`).
- **Unsloth UD-Q2_K_XL wasn't benchmarked again;** its 15.3 tok/s is from [How fast is Inkling 2 Mini on llama.cpp with Metal NVFP4…?](https://github.com/ailabhq/sarto/issues/18), read from the internal disk.

### Same-disk controls

Every model ran from a USB SSD: the internal disk had 11 GB free. Unsloth Qwen UD-IQ3_XXS ran at 7.04 tok/s from the SSD, against 7.07 from the internal disk ([Does sarto's table-allocated mix lose less quality…?](https://github.com/ailabhq/sarto/issues/47)). Unsloth Inkling UD-IQ3_XXS ran at 14.43, against 11.36 and 13.1 in earlier tickets.

## Where the bytes go

From each file's header (`results/headers/`, `roles.py`; full per-role and per-eighth tables in `results/roles-{qwen,ink}.md`).

- **Qwen: GSQ-RCO's allocation has Unsloth's shape.** Bits rise with depth in the same roles (`ffn_down`, `ffn_gate`/`ffn_up`, `ssm_out`). `output` stays at 4.25–4.5 bpw and `token_embd` near 2.6. GSQ-RCO keeps `ssm_alpha`/`ssm_beta` at BF16, where Unsloth uses Q8_0 (0.02 GiB more). Its files drop the MTP layer.
- **Against the group sensitivities measured for Qwen** ([Does a group-probed sensitivity-weighted mix lose no more than Unsloth's UD-IQ3_XXS…?](https://github.com/ailabhq/sarto/issues/52)), as the Spearman correlation between a group's bits per weight and its measured KLD per weight (82 groups):

  | | GSQ IQ2_XS | GSQ IQ2_S | GSQ IQ3_XXS | GSQ IQ3_S | Unsloth UD-IQ3_XXS |
  |---|---|---|---|---|---|
  | All groups | 0.77 | 0.76 | 0.78 | 0.79 | **0.91** |
  | Within a role, across depth (mean) | 0.51 | 0.61 | 0.61 | **0.78** | 0.62 |

  Unsloth's role priorities follow the measurement more closely. GSQ-RCO's search, run on the task loss, gets to a similar result at similar size.
- **Inkling: GSQ-RCO spends differently from Unsloth.**
  - `token_embd` stays BF16 (0.86 GiB against Unsloth's 0.23–0.24).
  - Attention gets 4.3–6.3 bpw against Unsloth's 6.4–8.2.
  - The NVFP4 experts are requantized (`ffn_down_exps` IQ4_NL or Q2_0 per layer, `ffn_gate_up_exps` IQ1_S–IQ3_S), never kept at 4.5 bpw NVFP4 with scale.
  - `[INFERENCE]` The BF16 embedding (0.6 GiB that Unsloth spends on experts and attention instead) and the lossy requantization of NVFP4 experts are the likely reasons it loses more at the same size. Keeping NVFP4 bit-exact adds no error ([Can sarto's converter keep a Source's NVFP4 tensors bit-exact…?](https://github.com/ailabhq/sarto/issues/49)).
- **GSQ is a different quantizer, not only a different allocation.** Each tensor's grid and scales are learned (Gumbel-Softmax), and RCO picks the type mix by gradient on the task loss (card: [arXiv 2604.18556](https://arxiv.org/abs/2604.18556), [arXiv 2605.00649](https://arxiv.org/abs/2605.00649)). sarto's converter quantizes with ggml, so copying GSQ-RCO's allocation wouldn't reproduce these files.
- **The card's claims are on other baselines and other measures.** It compares against UD-IQ2_S, UD-Q2_K_XL and UD-IQ3_S on task benchmarks and perplexity, never against UD-IQ3_XXS, and never on KLD against the Source's own responses.

## Consequences

- **ISTA-DASLab joins the Community build allowlist.** Candidates are tried and measurement decides ([Does v1 convert Source models itself, or start from published quantized builds?](https://github.com/ailabhq/sarto/issues/13)), and here measurement keeps Unsloth on this Mac. Under the Fit plan ([When a Source model is not Usable at 4-bit, what does the Fit plan try, and in what order?](https://github.com/ailabhq/sarto/issues/9)), the M4 16 GB Fits don't change:
  - Qwen: GSQ IQ3_S fails Usable, then Unsloth UD-IQ3_XXS passes, and GSQ IQ3_XXS within 1 GB below loses more.
  - Inkling: Unsloth's builds lose less at every size measured.

  The cost is one more failing Qwen candidate. On a larger Device profile, GSQ IQ3_S (0.033) beats every Unsloth Qwen build measured so far.
- **The bar stays Unsloth's.** For [Does a group-probed sensitivity-weighted mix lose no more than Unsloth's UD-IQ3_XXS…?](https://github.com/ailabhq/sarto/issues/52), GSQ-RCO at Unsloth's size (without MTP) ties it, so UD-IQ3_XXS remains the bar. "The best Community build of its size" in [How does sarto's allocator weigh one tensor's quantization error against another's…?](https://github.com/ailabhq/sarto/issues/48) now covers ISTA-DASLab's files too. At no size measured here do they beat Unsloth on equal bytes. Unsloth's Qwen UD-IQ3_S (12.04 GB), the nearest rival to GSQ IQ3_S (11.77 GB), wasn't measured.

## Method

- **Files:** ISTA-DASLab repos at `d562806d` (Qwen) and `f0da1097` (Inkling), non-MTP GGUFs only. Each was downloaded with curl on the NAS, sha256-checked against the LFS id, copied to the external SSD and checked again (`run_ista.sh`). Unsloth's files are the NAS copies from the table-mix ticket (same sizes as Unsloth `main` today).
- **Scoring:** `score_fit.py` (draft-reference-packs branch) behind bench.py's quiet gate at a 6 GiB available-memory floor, as table-mix did. The 8 GiB floor of the group-sensitivity-mix ticket held the first scoring run at the gate for 4 hours (available memory stayed at 6.8 GiB). One scoring run and two benchmarks were contaminated by other workloads and rerun by the harness (`results/contaminated/`).
- **Benchmarks:** `bench_ista.py`: the Baseline's 8K `--fit` benchmark with Responsive. The quiet gate uses the same 6 GiB floor.
- **Allocation:** `headers.py` reads every tensor's type and bytes from the GGUF headers. `roles.py` sums them per role and per eighth of depth, and for Qwen matches #52's probed groups (`attn_qkv_gate` = `attn_qkv` + `attn_gate`, `ssm_beta_alpha` = `ssm_alpha` + `ssm_beta`).
- **Tables:** `compare.py`. Unsloth's scores are copied unchanged into `results/unsloth-scores/` from the draft-reference-packs and table-mix branches.
- **Cost:** no GPU time. About 9 h of wall time on the Mac, mostly copies over SMB (≈ 17 min per file) and quiet-gate waits.

## Files

- `ista-gsq/headers.py`, `gguf_header.py`, `roles.py`, `run_ista.sh`, `bench_ista.py`, `compare.py`.
- `ista-gsq/results/*-llamacpp-fit-b128.{json,log}`: scores (the raw per-position `.scores.bin` files are `*.bin`, ignored by the repo). `*-ssd-llamacpp-fit.{json,log,samples.json}`: benchmarks.
- `ista-gsq/results/files/`: file sizes and sha256. `headers/`: per-tensor headers. `roles-*.{json,md}`, `compare.{json,md}`.
