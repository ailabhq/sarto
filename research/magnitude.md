# Magnitude on the M4 16 GB: speed, Responsive and Quality loss of both reference models at 8K

Ticket: [How fast is Magnitude with both reference models at 8K context on the M4 16 GB, does it stay Responsive, and what Quality loss do its builds have?](https://github.com/ailabhq/sarto/issues/56)

## Answer

- **Qwen3.8-27B doesn't run on Magnitude on this Mac.** Every build stops at load planning: Magnitude holds a dense model resident and needs 11.9–17.1 GB of host RAM, against 8.0–11.2 GB available. Magnitude's own assessment for this Mac rates every Qwen rung of its catalog "DoesNotFit".
- **Inkling 2 Mini runs and stays Responsive, but slower than on llama.cpp:**
  - from the internal disk, GSQ-RCO Q2_K_XL is Usable at 8.8 tok/s, against 18.4 on llama.cpp;
  - Unsloth UD-IQ3_XXS isn't Usable, at 4.3 tok/s against 14.4.
  - Magnitude streams the experts that don't fit with uncached reads, so speed follows the disk. From the external USB SSD (≈ 470 MB/s) every Inkling build ran at 0.65–1.7 tok/s.
  - It never swapped (≤ 0.25 GiB) and kept peak wired memory at 8.1–10.6 GiB, where llama.cpp swapped 1–14 GiB at 11.7–12.7 GiB wired.
- **Magnitude's own NVFP4 build is the fastest Source-precision Inkling measured on this Mac, but not Usable:** 3.0 tok/s from the internal disk (≈ 10,900 tok/h), 15× [How fast is Inkling 2 Mini at Source precision on the M4 16 GB, single-stream and batched, and does it stay Responsive?](https://github.com/ailabhq/sarto/issues/26)'s best of 723 tok/h. From the USB SSD it ran 0.65 tok/s.
- **Drafters don't help here.** Magnitude's catalog drafter (DFlash2) slowed every build it loaded with (Q2_K_XL 8.8 → 7.9 tok/s; NVFP4 3.0 → 2.35). Unsloth's DSpark file for Inkling doesn't load in Magnitude. Magnitude's own DSpark for NVFP4 didn't fit in memory.
- **Quality loss: Magnitude adds none, and its NVFP4 build is Near-lossless.** Teacher-forced through Magnitude's evaluation harness, with a patch that exports the Reference pack's top-k log-probabilities, Unsloth Inkling UD-IQ3_XXS scores 0.0204 mean KLD and 95.4% top-1 on response tokens, against 0.020 and 95.4% on llama.cpp. Magnitude's NVFP4 scores 0.0026 and 98.5% top-1: the reference noise between transformers and vLLM (98.5% top-1), so it's the Source's own precision.

## Speed at 8K

`bench.py`'s Baseline benchmark (cold load, memory sampled every 0.5 s, latency probes, kill-switch, Responsive) with `magnitude-engine` as the runtime, one build at a time (`bench_magnitude.py`). Every run starts from an empty kernel cache, so load time includes Magnitude's first-load kernel tuning. llama.cpp numbers are the same files from the same USB SSD in [Do ISTA-DASLab's GSQ-RCO builds of both reference models lose less than Unsloth's UD builds at the same size on the M4 16 GB?](https://github.com/ailabhq/sarto/issues/57).

### Inkling 2 Mini, generation tok/s at 8K

| Build | GB | Magnitude, USB SSD | Magnitude, internal disk | llama.cpp `--fit`, USB SSD |
|---|---|---|---|---|
| GSQ-RCO Q2_K_XL | 9.79 | 1.27 | **8.82** (Usable) | 18.35 |
| GSQ-RCO Q2_K_XL + DFlash2 | | 0.86 | 7.88 (Usable) | |
| GSQ-RCO IQ3_S | 11.43 | 1.10 | | 16.33 |
| GSQ-RCO IQ3_S + DFlash2 | | 0.74 (2nd run) | | |
| Unsloth UD-IQ3_XXS | 11.66 | 1.70 | 4.25 | 14.43 |
| Unsloth UD-IQ3_XXS + Unsloth DSpark | | doesn't load | | |
| Magnitude NVFP4 | 18.90 | 0.65 | 3.02 | (Source precision: 723 tok/h in #26) |
| Magnitude NVFP4 + DFlash2 | | | 2.35 | |
| Magnitude NVFP4 + Magnitude DSpark | | | doesn't load | |

Every run that loaded stayed Responsive. Details per run, from `results/compare.md`:

| Run | 8K prefill (s) | Load (s) | Peak wired (GiB) | Swap (GiB) | Weights in RAM (GiB) | Expert bank slots | Experts left on disk (GiB) | Drafts accepted |
|---|---|---|---|---|---|---|---|---|
| Q2_K_XL, internal | 76 | 238 | 8.06 | 0 | 3.98 | 25 of 128 | 4.72 | |
| Q2_K_XL + DFlash2, internal | 89 | 244 | 8.63 | 0.15 | 4.54 | 25 | 4.52 | 146 / 305 |
| UD-IQ3_XXS, internal | 71 | 223 | 8.38 | 0.21 | 3.58 | 14 | 7.33 | |
| NVFP4, internal | 90 | 158 | 10.55 | 0 | 6.51 | 34 | 10.72 | |
| NVFP4 + DFlash2, internal | 116 | 181 | 10.59 | 0 | 5.73 | 19 | 12.02 | 36 / 106 |
| Q2_K_XL, USB | 239 | 255 | 9.04 | 0 | 3.91 | 25 | 4.75 | |
| Q2_K_XL + DFlash2, USB | 262 | 285 | 9.31 | 0 | 4.54 | 25 | 4.51 | 107 / 241 |
| IQ3_S, USB | 299 | 251 | 9.50 | 0 | 4.30 | 25 | 6.00 | |
| IQ3_S + DFlash2, USB (2nd run) | 308 | 257 | 8.88 | 0 | | | | 151 / 300 |
| UD-IQ3_XXS, USB | 171 | 234 | 9.81 | 0 | 3.51 | 14 | 7.39 | |
| NVFP4, USB | 269 | 213 | 9.72 | 0.25 | 5.20 | 19 | 12.03 | |

- **Placement.** On Apple silicon Magnitude sees one memory store (unified memory, `HostRam`). It keeps the dense weights and a bank of expert slots per layer there, sized to what the machine has free, and streams every other expert from the GGUF on disk with uncached reads (`/v1/memory` after each run). Under this desktop the bank held 14–34 of 128 experts per layer. In the UD-IQ3_XXS run from the USB SSD the drive was 88–96% busy per request and read 46–119 GB per request (the engine's own expert-engagement counters).
- **The disk decides the speed.** The same Q2_K_XL file decodes 7× faster from the internal disk (8.82 against 1.27 tok/s). Its USB SSD reads ≈ 470 MB/s (Magnitude's own storage probe: 64 MiB in 0.143 s).
- **First load takes 2.6–4.8 min.** The kernel-tuning search takes 40–80 s of it (`*.tuning.json.gz`, 60 s budget plus settling); the rest is the engine's first measurement of this machine, compiling and importing weights. A second load with the same kernel cache reuses the tuning (2–4 s). llama.cpp loads the same files in 33–49 s.
- **Magnitude turns requests away rather than swap.** In the second GSQ IQ3_S + DFlash2 run the repeated 8K request was refused: "the request's context needs 671088640 bytes of memory, past the 641688929 the loaded model can give it" (HTTP 400, `context_exceeds_memory`). Its first run hit a 967 ms pause at 8K generation with no critical pressure, so it was rerun once under the Stall rule ([Does one ≥ 500 ms pause with memory pressure never critical fail Responsive, or is the run retried?](https://github.com/ailabhq/sarto/issues/32)); the stalled run is kept in `results/stall-run1/`.
- **The prompt cache didn't hit.** The repeated 8K request prefilled all 8,015 tokens again (`cached_n` 0) in every run, with `cache_prompt: true`.
- **Drafters.** DFlash2 had 34–50% of its proposals accepted. Each proposal costs a verify forward whose rows route to more experts, which a streamed load reads from disk, so drafting lost speed in every run. Unsloth's DSpark file is rejected at load: "draft weight `mask_embd.weight`: expected [2304], received [7, 2304]". Magnitude's DSpark for NVFP4 needed 390 MB more host RAM than was free.

### Qwen3.8-27B

| Build | Host RAM needed (GB) | Available (GB) |
|---|---|---|
| GSQ-RCO IQ2_S | 11.89 | 8.21 |
| GSQ-RCO IQ2_S + DFlash2 | 14.81 | 8.15 |
| GSQ-RCO IQ2_S, default context and method | 22.37 | 10.96 |
| GSQ-RCO IQ3_XXS | 12.70 | 11.21 |
| GSQ-RCO IQ3_XXS + DFlash2 | 15.62 | 11.05 |
| Unsloth UD-IQ3_XXS | 13.24 | 7.96 |
| Unsloth UD-IQ3_XXS + built-in MTP | 14.48 | 8.17 |
| GSQ-RCO IQ3_S | 14.37 | 8.14 |
| GSQ-RCO IQ3_S + DFlash2 | 17.11 | 8.23 |

Each run ended in 40 s with "execution planning in host-ram: N bytes are required but M are available". A dense model has no experts to stream, so Magnitude must hold all of it. llama.cpp runs Unsloth UD-IQ3_XXS at 7.04 tok/s on the same Mac by letting the OS page it ([#57](https://github.com/ailabhq/sarto/issues/57)). Magnitude's ceiling for this machine is 12.11 GB however idle it is (its assessment's capacity, `results/catalog/`). Only GSQ IQ2_S at 8K, without a drafter, needs less (11.89 GB); `[INFERENCE]` it would load only with nearly everything else closed. Magnitude's catalog never serves below 32K, where it needs 12.43 GB.

## Magnitude's own recommendation for this Mac

Magnitude's release service (`magnitude-inference serve`, 0.3.15, run standalone against the release's catalog) assessed its catalog rungs for this machine (`results/catalog/model-assessments.json`, `explore.json`):

| Catalog rung | Assessment | Served context | Estimated tok/s at 25K | Experts on disk (GB) |
|---|---|---|---|---|
| Qwen GSQ-RCO IQ2_S / IQ3_S, Unsloth UD-Q4_K_XL / UD-Q6_K_XL | DoesNotFit (needs 12.43–27.46 GB of 12.11) | | | |
| Inkling GSQ-RCO Q2_K_XL | Fits, experts streamed | 64K | 7.9 | 3.79 |
| Inkling GSQ-RCO IQ3_S | Fits, experts streamed | 64K | 5.6 | 5.80 |
| Inkling Magnitude NVFP4 | Fits, experts streamed | 32K | 1.9 | 13.71 |

- `magnitude models recommend` and `models show` need the managed app install, which wasn't installed on this Mac. Applying the documented rule (`magnitude docs recommendations`) to these estimates, it recommends Inkling GSQ-RCO Q2_K_XL, marked "below 10 tok/s on this computer", and no Qwen. `[INFERENCE]` from the documented rule, not the CLI's output.
- **The estimates match the internal-disk runs.** Its model store and estimates are on the internal disk: Q2_K_XL 7.9 tok/s at 25K against 8.82 measured at 8K; NVFP4 1.9 at 25K against 3.02 at 8K. They don't hold for a model read from a slower external disk.
- **Every catalog drafter for both models is DFlash2,** from `magnitudedev/*-DFlash2-GGUF`. The catalog's Inkling rungs are ISTA-DASLab's GSQ-RCO Q2_K_XL and IQ3_S and Magnitude's NVFP4; its Qwen rungs are GSQ-RCO IQ2_S and IQ3_S and Unsloth UD-Q4_K_XL and UD-Q6_K_XL.

## Quality loss

Magnitude's HTTP API returns no log-probabilities, and `magnitude-engine` hard-codes `exported_logits_rows` to 0. Its evaluation harness (`magnitude-harness logits`) exports full-vocabulary logits, but over its own templated lanes. `mf-score.patch` (on Magnitude's 0.3.15 source) adds `magnitude-harness mf-score`:
- it reads a Reference pack's own token ids and runs them through the model teacher-forced, through the harness's own walk (`logits::score`, generalized to call back per row);
- for each row predicting a response token it writes the log-probabilities at the pack's top-k ids and the argmax, and it writes the engine tokenizer's ids for each item's text for the pack's tokenizer check;
- `--skip N` resumes from item N in a fresh load: under desktop memory the engine sometimes gives up state room mid-run and refuses the next item ("RequestState requires … available"), and `score_magnitude.py` restarts it from the first unscored item.

`score_magnitude.py` runs it behind bench.py's quiet gate and Monitor and reports `score_fit.py`'s `quality_response_only`. Forwards carry 256 scored rows: each forward streams the experts its rows route to, and narrower forwards re-read the bank (one 179-row item scored at 1.8 tok/s with 8 rows, 5.2 with 256; llama.cpp's scorer runs batches of 128 for the same reason). On that item the KLD moved with the width (0.0185 at 8, 0.0208 at 64, 0.0161 at 256), so a single item's score carries about ±15% of kernel-shape noise.

| Inkling build (response tokens, 12,408 positions) | Mean KLD | p99 KLD | Top-1 | 8K slice KLD / top-1 | Band | Tokenizer check |
|---|---|---|---|---|---|---|
| Unsloth UD-IQ3_XXS on Magnitude | 0.0204 | 0.213 | 95.4% | 0.0025 / 99.6% | Lossy | pass |
| Unsloth UD-IQ3_XXS on llama.cpp (#57) | 0.020 | 0.20 | 95.4% | 0.004 / 99.6% | Lossy | pass |
| Magnitude NVFP4 | 0.0026 | 0.031 | 98.5% | 0.0016 / 99.6% | Near-lossless | pass |

- **The two runtimes agree on the same file,** so Magnitude's kernels and its KV codec (its serving default) add no measurable loss, and the GSQ-RCO scores measured on llama.cpp in #57 stand for Magnitude too (Q2_K_XL 0.056, IQ3_S 0.027). They weren't rescored here.
- **NVFP4 is at the noise floor.** Inkling's Source is NVFP4, and the GGUF keeps its experts NVFP4. Its 98.5% top-1 equals the reference noise measured between transformers and vLLM on the same pack (map, "Fits for the two reference models"). Scored in one load in 16 min (≈ 23 tok/s from the internal disk).
- **Qwen wasn't scored:** no build loads.

## Consequences

- **[Which runtimes does v1 build Fits for?](https://github.com/ailabhq/sarto/issues/8) stays llama.cpp on the M4 16 GB.** Magnitude can't load either Qwen Fit and runs the Inkling Fits 2–3× slower. Its one strength here is memory behaviour: no swap and lower wired memory, at the cost of disk-bound speed and refused requests under pressure.
- **[Which runtime and read path run each reference model's Source-precision Fit, and is a kimi-k3-in-c-style streaming engine needed?](https://github.com/ailabhq/sarto/issues/27): uncached streaming beats mmap by 15× for Inkling's Source precision, but stays below Usable.** Magnitude's NVFP4 runs 3.0 tok/s from the internal disk against #26's 723 tok/h, Responsive and without swap. The streaming engine is real and works here; on this Device profile it still needs a faster disk or more memory to reach 5 tok/s. `[INFERENCE]` With the internal disk's speed (≈ 7× the USB SSD's) as the ceiling, NVFP4 is disk-bound, not compute-bound.
- **A Fit run from an external disk under Magnitude is a different Fit.** Speed with streamed experts depends on the disk the GGUF lives on. A Device profile for a streaming runtime has to record the model disk's read speed ([Capturing a Device profile](https://github.com/ailabhq/sarto/issues/1) fog).

## Method

- **Engine:** `magnitude-engine`, built from source at the 0.3.15 release commit `910072b14f6a524e1e3a5acb7827af63a0fa1d62` (`cargo build --release --locked -p magnitude-engine-cli`, Rust 1.91.1). The release ships only the managed service (`magnitude-inference`), not the headless engine.
- **Context 8,704, not 8,192:** the 8,000-token prompt (8,015 with the chat template) plus 256 generated tokens doesn't fit in 8,192. 8,704 is the llama.cpp benchmark's context. Prompts are the exact texts of the llama.cpp runs (`magnitude/prompts/`), sent as one chat message (the engine serves chat only), with `ignore_eos`.
- **Kernel cache on the internal disk:** on the exFAT SSD, macOS's `._` metadata files in the cache's request directory broke the first load ("the plan's prices are pending, and the outstanding point requests: …/._….json").
- **Disks:** every model ran from the external USB SSD, as in #57. Q2_K_XL, UD-IQ3_XXS and NVFP4 also ran from the internal disk, each copied there for its runs, sha256-checked and removed after.
- **Quiet gate:** 6 GiB available for benchmarks, 7 GiB for scoring (the scorer's load needs ≈ 6.7 GiB). Contaminated runs were rerun by the harness (`results/contaminated/`).
- **Files:** every file's sha256 matches its Hugging Face LFS id (`results/files/`). Repos: `magnitudedev/Inkling-2-Mini-GGUF` @ `8cba23b1` (NVFP4, DSpark), `magnitudedev/Inkling-2-Mini-DFlash2-GGUF` @ `4f46d779`, `magnitudedev/Qwen3.8-27B-DFlash2-GGUF` @ `ead2a051`, ISTA-DASLab GSQ-RCO @ `d562806d` (Qwen) and `f0da1097` (Inkling), Unsloth's Inkling DSpark @ `8078d149`; the Unsloth UD files are #57's.
- **Service:** `magnitude-inference serve --installation …/installation.json` with the release tarball (`magnitude-icn-base-darwin-arm64`), a hand-written declaration naming the binary's build identity, and empty model store and cache on the internal disk.

## Files

- `magnitude/bench_magnitude.py`: the Magnitude runtime for bench.py and the configs. `magnitude/run_magnitude.sh`, `magnitude/stage.sh`.
- `magnitude/mf-score.patch`, `magnitude/score_magnitude.py`: the Quality loss scorer.
- `magnitude/compare_magnitude.py` → `magnitude/results/compare.{json,md}`.
- `magnitude/results/*-mag-*.{json,log,samples.json}` and `*.tuning.json.gz`: runs; `*-mag-fit.{json,log}`: scores; `compare.{json,md}`; `failed-run*/`: scorer runs that ended on memory before the resume fix and the logits-buffer fix; `stall-run1/`; `catalog/`; `files/`.
