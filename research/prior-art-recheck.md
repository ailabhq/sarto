# Prior art, re-checked: Magnitude and ISTA-DASLab's GSQ-RCO against sarto's Fit plan

Ticket: [What do Magnitude and ISTA-DASLab's GSQ-RCO already do of sarto's Fit plan, and which of sarto's gaps remains?](https://github.com/ailabhq/sarto/issues/55) · Researched 2026-12-04 · Terms as in [GLOSSARY.md](../GLOSSARY.md)

Re-checks the two claims of [What existing tools already fit models to hardware automatically, and what gap remains?](https://github.com/ailabhq/sarto/issues/5) ([note](https://github.com/ailabhq/sarto/blob/research/fit-prior-art/research/fit-prior-art.md)): "no tool starts from a new Source model and chooses precision per part" and "none plans disk streaming". Sources are the projects' code at the commits named below, their model cards and papers, the Hugging Face API, and the measurements of [#56](https://github.com/ailabhq/sarto/issues/56) and [#57](https://github.com/ailabhq/sarto/issues/57), which are not re-run. Anything not read from a primary source is marked `[INFERENCE]`.

## Answer in brief

**Neither project does sarto's Fit plan, and neither fills the gap #5 found. Both choose among builds that already exist; both added a real capability that #5 predates.** Of #5's two claims, the first stands; the second needs a qualifier (below).

- **Magnitude** ([Apache-2.0](#licences)) is a second inference engine, not a fitter. It picks one rung of a curated ladder of published GGUFs for the machine, from a metadata-only speed and placement estimate that held on this Mac's internal disk for its Q2_K_XL rung and ran low for NVFP4 ([#56](https://github.com/ailabhq/sarto/issues/56): estimated at 25K against measured at 8K, 7.9 against 8.82 tok/s, and 1.9 against 3.02). It streams experts from SSD at run time. It chooses no precision, shows no Quality loss, guarantees no Responsive, and needed 9.9 days from Inkling 2 Mini's release to ship a release that runs it.
- **GSQ-RCO** (IST-DASLab, Apache-2.0) is a quantizer plus an allocator, run offline on a GPU cluster. RCO chooses one GGUF type per tensor under an exact size budget by gradient on KL divergence. It has no device, speed, disk or Responsive input, reports task scores and not Quality loss, and its Inkling builds came 5.7 days after release. **The released code cannot produce these GGUFs**: it quantizes to integer bit widths (2–8) with GPTQ and writes Hugging Face checkpoints, and has no GGUF, ggml or Inkling code.
- **#5's "none plans disk streaming" needs a qualifier:** Magnitude streams from disk *at run time* and plans the placement from headers. Nobody plans disk *within a conversion* (peak disk ≈ output), which is what #34 does.
- **What remains of sarto's gaps:** per-tensor precision chosen from a Source on day 0, with a speed and context floor, Quality loss measured on the result and shown, and a Responsive result for the Fit as served. Magnitude covers pre-download speed and placement estimates for its own engine only; GSQ-RCO covers per-tensor allocation for its own GPU-built files only.
- **Reuse:** no code. Magnitude's cost model can't price llama.cpp (it prices Magnitude's own kernels, measured on the machine, and its own expert bank). Take its structure for #29 and keep llama.cpp-measured rates. RCO's allocator needs every type's dequantized weights for the whole model resident (hundreds of GB for 27B at 11 types `[INFERENCE]`), and #57 found its output tracks the measured group sensitivities worse than Unsloth's. GSQ costs 80–544 H200-hours per model in its paper (≈ $350–2,400), 30–240× the Reference pack's ≈ $8–12.
- **Closed decisions:** none reopens. #8: no. #13: no. #48: no. #23: its "nobody ships a native-NVFP4 GGUF" needs a qualifier, not a new decision (below).
- **The 18.9 GB NVFP4 file ([#23](https://github.com/ailabhq/sarto/issues/23)):** it is value-exact to the Source (every checked byte equal, payload within 160 bytes of the Source's), 4.0 GB smaller than #26's file only because it keeps layers 20–23's MXFP8 experts at 8 bits where #26's upcasts them to BF16, and **the pinned llama.cpp does not load it** (tested in the harness: `tensor 'blk.24.attn_q.weight' not found`).

## When each one first ran Inkling 2 Mini

Release: the weights were uploaded to `thinkingmachines/Inkling-2-Mini` at 2026-11-20 22:02 UTC (first commit, [HF API][hf-ink-commits]), on the day of [the announcement](https://thinkingmachines.ai/news/inkling-2-mini/) and of the model card's "Date of release: November 20, 2026" ([card](https://thinkingmachines.ai/model-card/inkling-2-mini/)). The repo was created 2026-11-17 ([HF API][hf-ink]). Days below count from the upload.

| Event | UTC | Days after release | Source |
|---|---|---|---|
| llama.cpp merges Inkling 2 support (#32217) | 2026-11-14 23:51 | −5.9 | [GitHub API][ll-32217] |
| ggml-org's Inkling GGUF repo, first commit | 2026-11-20 13:33 | −0.4 (day 0) | [HF API][hf-ggml] |
| Unsloth's Inkling GGUF repo (history squashed) | 2026-11-21 00:46 | +0.1 | [HF API][hf-unsloth] |
| **Magnitude**: `Inkling-2-Mini-GGUF` first upload (NVFP4 + DSpark + mmproj), "converted from revision `ed40e7d`" | 2026-11-22 01:12 | **+1.1** | [HF commits][hf-mag-commits], [README][hf-mag-readme] |
| **GSQ-RCO**: `Inkling-2-Mini-GSQ-RCO-GGUF` created / the four builds added | 2026-11-26 13:01 / 15:30 | **+5.6 / +5.7** | [HF commits][hf-ista-commits] |
| **Magnitude**: first public engine code (PR #311, branch `inkling2`: `a90547156` "support Inkling 2 family, looped-core streaming…", with `560d4eb28` kernels and templates, `a79f80576` catalog, `3e695327b` converter, all authored in one minute) | 2026-11-27 15:45 | **+6.7** | [PR commits][mag-pr-commits] |
| Magnitude: PR #311 merged to `main` (as `3aaec70eb` and its siblings) | 2026-11-30 05:10 | +9.3 | [PR][mag-pr] |
| **Magnitude**: first release containing it, `@magnitudedev/cli@0.3.10` | 2026-11-30 19:29 | **+9.9** | [release][mag-rel] (the first tag containing `dacf2dbcb`, the merged kernels commit) |

- **Magnitude's 11-22 upload predates its engine code by 5 days.** The upload is a converted, byte-verified file, and its README says Magnitude "applies both natively as it reads", so `[INFERENCE]` Magnitude ran it privately by then; the first public evidence of a run is PR #311's performance table (opened 11-27). I read it as +1.1 days for a file, +6.7 for public code and +9.9 for a release a user can install.
- **GSQ-RCO's date is a quantization date, not an engine date.** Its card needs llama.cpp b12611 (2026-11-21) or newer ([card][hf-ista-readme]); the model architecture was already in llama.cpp.
- **For Qwen3.8-27B** the ISTA repo was created 2026-08-28 ([HF API][hf-ista-qwen]), 23 days after the Source's 08-05 creation (Source date from [#13](https://github.com/ailabhq/sarto/issues/13), not re-checked).
- **Against Community builds:** ggml-org and Unsloth were at day 0–0.1 ([#13](https://github.com/ailabhq/sarto/issues/13)'s "1–4 days" holds as an upper bound). Both new projects are slower than the allowlisted publishers.

## Magnitude: what it does of the Fit plan

Repo: [magnitudedev/magnitude](https://github.com/magnitudedev/magnitude) (created 2026-06-12, GitHub API) at the 0.3.15 release commit `910072b1` (the build #56 measured), Apache-2.0.

| Fit plan capability | Does it? | Evidence |
|---|---|---|
| **Per-tensor precision chosen from a Source** | **No.** Picks one rung of a curated per-model ladder of already-published GGUFs. Its own converter keeps the Source's precision exactly; it never chooses one. | [Catalog README L38–39][m-catalog]: "A model's variants are its tested ladder, which recommendations choose a rung from." Converter: `inference/conversion` (`inkling2.py`, `deepseek41.py`, `glm5next.py`, `llama.py`, with `verify`/`check`), no quantizer. Inkling's rungs in #56: ISTA's Q2_K_XL and IQ3_S, its own NVFP4. |
| **Speed or context floor** | **Yes, as a recommendation rule, not a user setting.** Largest quant that fits memory and disk and is estimated at ≥ 10 tok/s "in a long agent conversation"; else the largest within 90% of the fastest; context never below 32K ("Below 32K a model is reported as not fitting"). | [recommendations.md L6, L10, L33][m-recs]. The estimate is not measured on the result: ±15% typical error by its own account ([estimate.rs L41][m-est]). |
| **Speed and placement estimated before conversion or download** | **Yes, for its own engine.** "Metadata-only": from GGUF headers and the execution plan, no model loaded; decode tok/s per context depth, and residency (`Resident` or `Streamed` with bank slots, device/host/disk bytes). | [assessment/mod.rs L1–16][m-mod], [service contract L1576–1620][m-contract]. #56: estimates held on the internal disk (7.9 est. vs 8.82 measured; NVFP4 1.9 vs 3.02), not on an external one. |
| **Quality loss measured on the result, shown to users** | **No.** "Intelligence" is the *model's* Epoch ECI score: "Quantized variants of the same source model share this model-level score". Kernel admission is α = 8× storage-resolution noise and "does not state a ceiling on model-level quality change". KLD tooling exists in `inference/evaluation` for development. No `logprobs` in the engine API. | [recommendations.md L37–40][m-recs], [precision.md L5, L26][m-prec]; `grep -ri logprobs` over `inference/` finds only evaluation adapters. #56 had to patch the harness to score it (NVFP4: KLD 0.0026, Near-lossless; UD-IQ3_XXS: 0.0204, equal to llama.cpp's 0.020). |
| **Disk streaming** | **Yes at run time; not in conversion.** Experts that don't fit stream from SSD with prefetch and direct uncached reads. It checks "room on disk" for a download. | [README L63–69, L85][m-readme]. #56: bank held 14–34 of 128 experts per layer; the same Q2_K_XL file runs 7× faster from the internal disk than from a USB SSD, so speed follows the disk. |
| **Responsive guarantee** | **No guarantee measured by the tool.** README: it "dynamically shrinks KV memory when sessions go idle so your computer stays responsive". #56: every loaded run was Responsive with no swap, but it refuses requests under pressure (HTTP 400 `context_exceeds_memory`) and loads no Qwen build (needs 11.9–22.4 GB host RAM against 8–11 available; its own assessment says "DoesNotFit"). | [README L85][m-readme]; #56. |
| **New architecture on day 0** | **No.** Each family needs engine code; unsupported families are "coming soon". Inkling: +6.7 days to public code, +9.9 to a release. | [Catalog README][m-catalog] (`families`, `status`); dates above. |
| **Runs a Fit built by someone else** | **Yes for supported families.** "Any GGUF model … in a supported family, including fine-tunes and other people's quants". #56 ran Unsloth's and ISTA's llama.cpp-layout GGUFs. | [README L77][m-readme]. |

Where this leaves #5: Magnitude is a runtime with a recommender. Its estimate is the nearest thing to sarto's "speed before converting", but only for Magnitude's kernels and expert bank.

## GSQ-RCO: what it does of the Fit plan

Code: [IST-DASLab/GSQ](https://github.com/IST-DASLab/GSQ) `03fc164` (last commit 2026-07-05) and [IST-DASLab/RCO](https://github.com/IST-DASLab/RCO) `9a1e09c` (2026-06-13), both Apache-2.0. Papers: [GSQ, arXiv 2604.18556](https://arxiv.org/abs/2604.18556) (2026-04-20) and [RCO, arXiv 2605.00649](https://arxiv.org/abs/2605.00649) (2026-05-01). Cards: [Inkling][hf-ista-readme], [Qwen3.8-27B][hf-ista-qwen-readme].

| Fit plan capability | Does it? | Evidence |
|---|---|---|
| **Per-tensor precision chosen from a Source** | **Yes, offline on a GPU cluster, for four fixed sizes.** One GGUF type per tensor under an exact whole-file bpw budget. Inkling: 169 tensors searched (48 routed-expert stacks, one `gate_up` and one `down` per layer, 120 attention matrices, the output head), `token_embd` fixed at BF16, dense types from IQ4_XS–Q8_0, `gate_up` from IQ1_S–IQ3_S, `down` between Q2_0 and IQ4_NL. | [Card "Quantization procedure"][hf-ista-readme], per-tensor [allocation dumps][hf-ista-alloc]. No device input anywhere in the search. |
| **Speed or context floor** | **No.** The target is whole-file bpw (2.75/3.00/3.25/3.50). | Card. |
| **Quality loss measured on the result, shown to users** | **Partly, and on other terms.** The card reports AIME25, GPQA-Diamond and LiveCodeBench v6 at reasoning effort `xhigh` against the base (IQ3_S: 99.2% of the base task average). Not KLD on the Source's own responses, and not against UD-IQ3_XXS ([#57](https://github.com/ailabhq/sarto/issues/57)). Its *search* loss is KL divergence to the released checkpoint on calibration text the model generated; it is a training signal, not a reported number. | [Card "Results"][hf-ista-readme]; RCO [App. B, Eq. 6][rco-pdf]. #57 measured: IQ3_S 0.027 KLD at 11.43 GB; Unsloth's UD-IQ3_XXS 0.020 at 11.66 GB. |
| **Disk streaming** | **No.** Stock llama.cpp mmap; the card only notes llama.cpp keeps the embedding in system memory. | Card "Why the token embedding is BF16". |
| **Responsive guarantee** | **No.** | – (#57 measured Qwen IQ3_S: 18.9 GiB swapped, not Usable). |
| **New architecture on day 0** | **No.** +5.7 days (Inkling), +23 days (Qwen3.8-27B). | Dates above. |
| **Code to reproduce the GGUFs** | **No.** GSQ's repo writes compressed-tensors `pack-quantized` checkpoints for vLLM and has wrappers for Llama, Qwen3, Qwen3.5/3.6 (dense and MoE), Gemma-4, Kimi K2/K2.5, none for Inkling. RCO's repo builds a GPTQ database for integer bit widths 2–8 and writes Hugging Face checkpoints. `grep -i gguf` over both source trees (excluding `uv.lock`) finds only README text. The paper's GGUF K-quant refinement of Unsloth's Qwen3-8B files (§4.4, App. E) has no code in the repo. | [GSQ README "Supported Models"][gsq-readme], [RCO README L41, L82, L123][rco-readme]; `git ls-files` of both repos. |

## What sarto can reuse, and under which licence

### Magnitude's cost model, for #29 (speed and Batch throughput before converting)

**Verdict: don't depend on it, and don't port it. Borrow its structure; keep llama.cpp-measured rates.**

- **What it is.** `inference/engine/cost-model` (`magnitude-cost-model`, 10,149 lines of Rust in 15 files) prices a *census*: one decode launch's calls by kind, each with its work (bytes per format, FLOPs) and launch counts. The census comes from the executor's plan for Magnitude's own graph, so producing it is "not the cost model's" ([census.rs L1–7][m-census]). The assessment path derives the census from GGUF headers plus "a few hundred bytes of its early normalization weights" and prices it ([assessment/mod.rs L1–16][m-mod], [catalog README][m-catalog]).
- **Inputs.**
  - The census (above).
  - Per-format weight rates, matrix throughput and per-call fixed costs, all **measured on the machine** by running Magnitude's own Seismic kernels: "the costs derive from measurements the measurement job recorded" ([mod.rs L8–10][m-mod]). `MEASUREMENT_SECONDS = 10` of sampling per standing point ([executor_costs.rs L223][m-costs]). Until that job has run the estimate is `Pending` ([contract L1592][m-contract]).
  - The model volume's read line (`--storage`) and the device's memory topology (`--device-room`/`--weight-cap` can bound it) ([magnitude-assess.rs L158–200][m-assess]).
  - Context depths, and `sequences` ([estimate.rs L1–60][m-est]).
- **Outputs.** Decode tokens per second per conversation at each depth, memory fit by domain, and the placement (device, host, disk bytes, bank slots) ([contract L1526–1620][m-contract]).
- **Parallel sequences.** The engine function takes `sequences`, and its model prices N rows with a routed call's union of experts `E·(1 − (1 − k/E)^N)` ([estimate.rs L14][m-est]). The service pins it to 1: `PROFILE_SEQUENCES = 1`, and the HTTP `ServingProfile` carries only `context_length` ([options.rs L41][m-opts], [contract L611][m-contract], [assessor.rs L610][m-assessor]). Only the `magnitude-assess --sequences N` binary exposes it.
- **Streamed experts.** A step is `T = max(compute, drive path, link, cpu, host memory)` ([terms.rs L23][m-terms]). Misses come from a generic model: Zipf-ranked experts at exponent 1, `r` rows routing *independently*, a bank holding the hottest share `s`, replaced layer by layer by the load's own measured routing ([miss_model.rs L1–39][m-miss]). That is the "model expert reuse per step" #26 asked for. `[INFERENCE]` Its independence assumption fits #26's ~5% overlap between two sequences and understates the ~45% overlap inside a k = 4 draft step.
- **llama.cpp.** **It does not model `--fit`, mmap placement or ggml's Metal kernels.** Its placement is Magnitude's own bank with direct uncached reads, and its rates are Magnitude's kernels'. #26 measured llama.cpp's mmap page faults at 0.3 GB/s on the external SSD, against the 2.2 GB/s its earlier estimate assumed; no term in this model corresponds to that.
- **Footprint.** The crate alone is light: 34 crates in its normal-edge dependency tree (`seismic-measure` → `seismic-io`/`seismic-threads`, `serde`, `serde_json`, `sha2`, `tracing`), pure data. But it has no input without the engine: `magnitude-engine`, which holds the `magnitude-assess` binary, has 413 crates in its tree (`cargo tree --offline -e normal`, 2026-12-04), and the measurement needs a built Metal (or CUDA) Seismic runtime.
- **From Python.** No binding exists for the cost model. The only `pyo3` crate in the repo is Seismic's language frontend (`seismic/frontends/python`). Three ways in: the `magnitude-assess` CLI (JSON per model, a subprocess), the service's `GET /api/v1/model-assessments` and `POST /api/v1/model-assessments/candidates` ([service API L316–319][m-api]), or a port. A port is not worth it: the crate is 10k lines of pricing over a census sarto can't produce, with numbers that only mean something for Magnitude's kernels.
- **Header-only for sarto's own output.** `[INFERENCE]` `magnitude-assess` reads local GGUF paths, and #35's sparse header-padded file would give it a header and zero weight samples. I did not run it. It only applies to architectures in Magnitude's family registry, and it prices Magnitude, not the llama.cpp Fit sarto serves (#8).
- **What #29 should take.** Four ideas, all primary-sourced: price each call as max(bytes ÷ rate, FLOPs ÷ throughput) plus launches; take a streamed step as the slowest of compute and each read path; model routed rows as a union with measured overlap, not one weight read; and state an error bound (Magnitude's is ±15%). The rates must come from llama.cpp on the Device profile.
- **Licence.** Apache-2.0 ([licences](#licences)). Copying code into MIT sarto is allowed if each copied file keeps its Apache header and the licence text ships; the ideas need nothing. `[INFERENCE]` not legal advice.

### RCO's allocator, against #35/#48/#51 (table errors × group-probed sensitivity)

**Verdict: not usable as released, and not shown better. Keep #35/#48/#51's solver; RCO is a possible refinement stage if #52 fails for Inkling.**

| | sarto's solver ([#35](https://github.com/ailabhq/sarto/issues/35), [#48](https://github.com/ailabhq/sarto/issues/48), [#51](https://github.com/ailabhq/sarto/issues/51)) | RCO as released and as used for the ISTA files |
|---|---|---|
| Objective | Σ sₜ·eₜ(type): table error (ggml trial quantization, imatrix-weighted) × one measured sensitivity per group; additive | KL(Source ‖ model under the assignment) on calibration text, over the whole model at once; non-additive ([App. B][rco-pdf]) |
| Unit | Probe group: one role × an eighth of depth (≈ 82–90 groups); decision per GGUF tensor | Group = a linear layer (released code) or a stacked-expert tensor (ISTA: 169 tensors for Inkling) |
| Options | Every type the pinned Metal backend runs, plus a lossless copy of a Source-NVFP4 tensor (error 0) | Released code: integer bit widths 2–8 from a GPTQ database (cost `c_k = k`). ISTA: GGUF types, with separate ladders for dense and experts |
| Budget | Whole-file bytes, ceiling, solved by convex hull + Lagrangian + greedy | Exact whole-file bits, by a manifold step with a DP knapsack in the forward pass |
| Needs | Error tables + 82–90 probe passes (≈ 52 min H100 Qwen, 25 min Inkling `[INFERENCE]`, #51) | The model's deltas for **every option** resident (`W_ref + Σ pₖ·Δₖ`, buffers per weight, `--cpu-deltas` moves them to host RAM), then forward+backward passes ([quant.py L79–118][rco-quant]) |
| Hardware reported | Rented CUDA GPU, ≈ $8–12 per Source revision | Qwen3-8B: 23–218 min on an RTX 3090/A6000 depending on samples per step (g = 1–16, T = 200), against EvoPress's 11–14 h ([Table 2][rco-pdf], [F.10][rco-pdf]) |

- **It answers #48's objection.** #48 rejected gradients because the gradient of KLD is zero *at the Source* (and #51 corrected that to "the Hessian isn't, but it's a quadratic stand-in"). RCO takes its gradient at a *quantized mixture*, not at the Source, so it isn't zero, and it prices interactions that an additive sₜ can't. That is a real difference.
- **It doesn't fit the Reference pack's GPU budget, as released.**
  - Its database must hold all K options' deltas for the whole model: `[INFERENCE]` 11 types × 54 GB BF16 ≈ 600 GB for Qwen3.8-27B. The paper reports no search time for a model near 27B, or any 26B MoE. The nearest, one Qwen3-Coder-Next *pruning* step (N = 24,576 experts, g = 4), takes about 47 s ([App. B.1][rco-pdf]).
  - Built on ggml's own quantize-dequantize, the database would be sarto's error tables made large. The search needs the quantizer's output per option, which sarto already computes in smaller form.
  - The code would need an option set of GGUF types with per-tensor byte costs (the README names "a single shared option-cost vector c", and row widths such as Inkling's 1152 exclude types per tensor) and a loader for Inkling.
- **The measured evidence doesn't favour it.** [#57](https://github.com/ailabhq/sarto/issues/57): against #52's group sensitivities (82 groups), the Spearman correlation between a group's bits per weight and its measured KLD per weight is **0.91 for Unsloth** and 0.76–0.79 for GSQ-RCO. At Unsloth's size GSQ-RCO ties on Qwen and loses on Inkling (0.024–0.025 against 0.020 at 11.66 GB; 0.079–0.081 against 0.049 at 9.14 GB). `[INFERENCE]` For Inkling, the BF16 embedding (0.6 GiB more than Unsloth spends on it) and the requantized NVFP4 experts explain more of the gap than the allocator does.
- **Licence.** Apache-2.0 (`RCO/LICENSE`, GitHub metadata `Apache-2.0`).

### GSQ as a quantizer inside sarto's converter

**Verdict: no.** Not for v1, and not within #34's limits at all.

- **Output format.** The files it produced for ISTA are standard ggml: every type in their allocation dumps (IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, Q2_0, Q4_K–Q6_K, Q8_0, BF16) is in the pin's `ggml.h` ([L253–263][ll-ggml]), and #57 ran them on `22b99122e` with stock Metal kernels. "GSQ learns the grid and scales" means it chooses the codes and per-block scales *inside* those formats; the format is unchanged ([GSQ §4.4, App. E][gsq-pdf]: "the output remains a standard K-Quant model"). So llama.cpp needs no change to read them.
- **What it needs to run.**
  - GPUs and calibration data. GSQ is block-wise: GPTQ initialization from the layer's calibration activations, then Gumbel-Softmax refinement of per-weight logits ([GSQ README "How GSQ Works"][gsq-readme]). It is "tested on NVIDIA Hopper (H100, sm_90)" ([README][gsq-readme]).
  - Its paper's cost: Llama-3.1-8B 10 h, Llama-3.1-70B 68 h, Kimi-K2.5 24 h, **on 8×H200** ([Table 11, App. G.4][gsq-pdf]). That is 80, 544 and 192 H200-hours. At the $4.39/h #51 used for an H100 (an H200 costs at least as much): ≈ $350, ≈ $2,400, ≈ $840. `[INFERENCE]` Qwen3.8-27B would be about 270 GPU-hours (≈ $1,200) by parameter scaling. The Reference pack budget is ≈ $8–12.
  - "Memory overhead proportional to the number of candidate grid values per weight" makes whole-model optimization impractical; hence its block-wise training ([App. F][gsq-pdf]).
- **#34's limits.** The converter streams one tensor at a time within ≈ output bytes of disk and ≈ 2 GiB of RAM on the M4. GSQ needs the layer's calibration activations, a GPU, and training over several epochs per layer. It cannot run per tensor on the Mac, and on the GPU host it is a different product from the pack build.
- **What is usable.** ISTA's published files, as Community builds: already on the allowlist from #57.
- **Licence.** Apache-2.0 (`GSQ/LICENSE`, GitHub metadata). The eval repo, [GSQ-RCO-eval](https://github.com/IST-DASLab/GSQ-RCO-eval), has a README with an MIT badge and no licence file. Weights inherit Inkling's Apache-2.0 and its acceptable-use policy ([card][hf-ista-readme]).

## Which closed decisions reopen

| Decision | Reopens? | Why |
|---|---|---|
| [#8 runtimes](https://github.com/ailabhq/sarto/issues/8): llama.cpp only | **No** | Magnitude is the only new runtime candidate. #56 already weighed it: it loads no Qwen build (a dense model must be resident) and runs Inkling 2–3× slower, with speed set by the model's disk. A Fit measured under `llama-server` isn't a Fit under Magnitude (different placement, disk-bound). `[INFERENCE]` It is a candidate only for a Device profile where a dense model fits resident and the disk is fast; Magnitude's own M5 Pro 48 GB figure (80.1 tok/s decode for its NVFP4 build, [PR #311 body][mag-pr]) is a vendor claim, not measured here. |
| [#13 convert vs Community builds](https://github.com/ailabhq/sarto/issues/13) | **No** | Nothing here starts from a Source on day 0: GSQ-RCO needs days and a GPU cluster, Magnitude picks among published builds. They arrived +5.7 and +1.1 days after release, against day 0 for ggml-org and Unsloth. ISTA is already allowlisted (#57). Magnitude's NVFP4 file declares `base_model_relation: quantized` but isn't from an allowlisted publisher and can't load in the pinned llama.cpp, so the candidate fails the load and is dropped. |
| [#48 allocator weighting](https://github.com/ailabhq/sarto/issues/48) | **No** | RCO is the one thing here that could change the *method* (global KL gradient, not additive sₜ). It isn't released in a form that does GGUF types, its cost at 27B is unknown and large, and its measured allocation tracks sensitivities less well than Unsloth's (0.76–0.79 against 0.91). "The best Community build of its size" already includes ISTA's files (#57). If #52's Inkling run fails the bar, an RCO-style global refinement over sarto's own ggml variants is a candidate remedy to ticket then. |
| [#23 native-NVFP4 GGUF claim](https://github.com/ailabhq/sarto/issues/23) | **Qualify, don't reopen** | "Nobody ships a native-NVFP4 GGUF of Inkling" was already imprecise: Unsloth's mainline files keep NVFP4 experts and `.scale` tensors byte-exact ([#49](https://github.com/ailabhq/sarto/issues/49)). What holds: no GGUF that **llama.cpp loads** keeps layers 20–23's MXFP8 at 8 bits, because ggml has no MXFP8 type. The one that does is Magnitude's, which only Magnitude loads. The candidate paths Q1/I1/I2 and the 22.9 GB comparator stand. |

## The 18.9 GB NVFP4 file ([#23](https://github.com/ailabhq/sarto/issues/23))

`magnitudedev/Inkling-2-Mini-GGUF` @ `8cba23b1`, `Inkling-2-Mini-NVFP4.gguf` (18,902,142,976 bytes, sha256 `e562c590…`, [HF API][hf-mag-tree]); header read by HTTP range (12.0 MB, `research/prior-art-recheck/inspect_gguf.py`), never the weights.

### Why 18.9 GB and not 22.9 GB

Bytes by class, summed from headers ([`size_accounting.out`](prior-art-recheck/size_accounting.out)):

| Class | Source | Magnitude's GGUF | #26's exact GGUF |
|---|---|---|---|
| Routed experts, layers 0–19 (NVFP4) | 11,466,199,200 | 11,466,199,040 | 11,466,199,040 |
| Routed experts, layers 20–23 (MXFP8) | 4,204,265,472 | 4,204,265,472 | **8,153,726,976** |
| Everything else (BF16/F32: attention, router, embeddings, loop controllers, norms) | 3,218,893,824 | 3,218,893,824 | 3,292,170,240 |
| Vision tower (422 tensors) | 636,512,256 | in `mmproj` (separate file) | in `mmproj` (separate file) |
| **Text total** | 18,889,358,496 | **18,889,358,336** | 22,912,096,256 |

- **The 4.0 GB is layers 20–23 alone.** The Source stores them as MXFP8: 1-byte E4M3 codes plus 1 UE8M0 byte per 32 values. Magnitude keeps them as `F8_E4M3` weights with an `I8` `.scale` tensor of UE8M0 bytes ([`blk.20.ffn_gate_up_exps.scale`: `I8`, shape `[72, 2304, 128]`][hf-mag-tree]). #26's file, from llama.cpp's converter, has no MXFP8 type to write and upcasts them exactly to BF16, 2 bytes per value: 8.15 GB against 4.20 GB (3.95 GB saved). The rest is small: 0.07 GB of norms and loop controllers that llama.cpp's converter writes as F32 and Magnitude as BF16, as in the Source.
- **NVFP4 layers 0–19 are the same size in both files** (11.47 GB, 40 tensors, 40 F32 `.scale` of 512 bytes each), identical in type and bytes.
- **What was dropped or moved.** Vision (0.64 GB) goes to `mmproj-Inkling-2-Mini-BF16.gguf` (637 MB), and the DSpark/MTP head to `Inkling-2-Mini-DSpark.gguf` (648 MB, [README][hf-mag-readme]); #26's file likewise leaves the DSpark head in its own file ([prepare.sh](https://github.com/ailabhq/sarto/blob/research/inkling-ssd/research/inkling-ssd/prepare.sh)). Nothing is requantized: embedding and unembedding stay BF16 (926 MB each).
- **The payload equals the Source's to 160 bytes**: the Source's 40 `outer_scale_denominator` F32 scalars (4 bytes each), folded into `.scale = amax / denominator` ([#49](https://github.com/ailabhq/sarto/issues/49)).

### Is it value-exact to the Source

**Yes in everything checked.** By HTTP range reads against the Source safetensors at the revision its metadata names (`ed40e7d`; `research/prior-art-recheck/spot_check.py`, [`spot_check.json`](prior-art-recheck/spot_check.json)), ≈ 0.4 GB read, 127 MB of it each side's scale tensors:

| Tensor class | Checked | Result |
|---|---|---|
| NVFP4 experts | Layer 0 `w2` expert 0, layer 0 `w13` expert 77, layer 19 `w2` expert 5, layer 19 `w13` expert 127 (1.5–3.0 MB each) | Source bytes repacked by #49's mapping equal the GGUF's bytes (all 4) |
| NVFP4 `.scale` | All 40 tensors × 128 experts | `fp32(amax / denominator)` equals `.scale` bit for bit (40/40) |
| MXFP8 experts | Layer 20 `w2` expert 3 and `w13` expert 100, layer 23 `w2` expert 64 and `w13` expert 0 | Codes equal the Source's; `w13` equals the Source with gate rows then up rows (the layout #49 found for ggml), not in the Source's interleaved order (all 4) |
| MXFP8 `.scale` | All 8 UE8M0 scale tensors, whole (127 MB) | Equal to the Source's, with the same row reorder (8/8) |
| BF16 | `token_embd`, `output`, `blk.7.attn_q`, `blk.21.attn_output`, `blk.3.ffn_gate_inp` (4 MB or whole) | Equal (5/5) |

The README's "verified byte for byte" is the maker's claim; I checked a sample plus every scale, not every expert byte. `[INFERENCE]` The rest matches, given the equal byte count and 100% of the samples. The file's metadata lacks the `magnitude.scale_encoding` key its README describes (53 keys, none starting `magnitude.`); the engine at 0.3.15 loads it anyway (#56).

### Does the pinned llama.cpp (`22b99122e`) load it

**No. Tested, with the Baseline harness and its kill-switch** (`research/prior-art-recheck/load_test.py` → `results/`): `llama-server` exited in 0.5 s with

```
llama_model_load: error loading model: check_tensor_dims: tensor 'blk.24.attn_q.weight' not found
```

Memory was never at risk (peak RSS 0.17 GiB, no swap). Three independent blockers from the pin's source, each enough alone:

1. **Layer count.** The file declares `general.architecture = inkling2` with `inkling2.block_count = 48` and `num_loops = 3`, and stores physical layers 0–23. The pin's `inkling2` arch is the non-looped one: it creates tensors for `n_layer_phys()`, which is `hparams.n_layer()` = `block_count` ([inkling2.cpp L104][ll-ink], [models.h L2533][ll-models]), so it asks for `blk.24…47`. The looped arch is `inkling2_loop`, with 24 physical layers ([llama-arch.cpp L187–188][ll-arch], [inkling2-loop.cpp L5–40][ll-loop]). That is the test's error.
2. **Tensor names.** Even as `inkling2_loop`, the pin wants `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` and `loop_msg_query` per core layer ([inkling2-loop.cpp L43–60][ll-loop]). The file has `loop_{attn,k,mlp,v}_{down,gain,forget}` per core layer, and `loop_res_query` and `loop_kv_res_query` as two global tensors, instead (#26's file has 156 tensors under the pin's names that this one lacks).
3. **MXFP8 scales.** The generic scale pass loads `<weight>.scale` with shape `{n_expert}` ([llama-model.cpp L1943–2013][ll-model]); the file's `I8` scales are 3-D `[K/32, N, 128]`, which fails the shape check ([llama-model-loader.cpp L968–1005][ll-loader]). The `F8_E4M3` weights have no Metal matmul ([ggml-metal-device.m L1534, L1999][ll-metal]; #23).

Magnitude's own README says the same: "llama.cpp does not currently support the scale tensors, so it does not load these files" ([README][hf-mag-readme]). The reverse is not true: Magnitude loads llama.cpp-layout GGUFs (#56 ran Unsloth's and ISTA's).

## Licences

| Component | Licence | Evidence |
|---|---|---|
| Magnitude: engine, `cost-model`, Seismic, service, CLI | Apache-2.0 | [`LICENSE`](https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/LICENSE) ("Copyright 2026 Magnitude AI Inc."); `[workspace.package] license = "Apache-2.0"` ([Cargo.toml L132][m-lic]); 73 of the 78 `Cargo.toml` files say `license.workspace = true` (`inference/engine/cost-model` and every `seismic/*` crate among them), the workspace root defines it, and 4 are standalone `publish = false` probes with no licence field (`seismic/hardware/{metal-cost-program,vulkan-facts,metal-characterization}`, `seismic/examples/native/runner`); JS packages are Apache-2.0 |
| Magnitude: bundled third-party | MIT | `inference/engine/templates/native/LICENSE.llama.cpp` (ggml authors), `docs/icons/LICENSE` (Phosphor Icons); `integrations/pi/package.json` is MIT |
| GSQ, RCO | Apache-2.0 | `LICENSE` in each repo; GitHub API `license.spdx_id` |
| GSQ-RCO-eval | MIT badge, no licence file | [README](https://github.com/IST-DASLab/GSQ-RCO-eval/blob/4c432654b91f55a8758f09a16f631898db95086a/README.md) |
| Magnitude's and ISTA's GGUFs | Apache-2.0 (the base model's) | HF `license: apache-2.0`; ISTA's card adds Inkling's acceptable-use policy |
| sarto | MIT ([#11](https://github.com/ailabhq/sarto/issues/11)) | Apache-2.0 code can be copied into it with its notices kept; calling a binary or service involves no copying. `[INFERENCE]` not legal advice |

## Not verified

- **Magnitude's pre-11-27 runs of Inkling.** Only the 11-22 upload shows it; no public engine commit, issue or CI record dates an earlier run. I looked at the PR commits, `git log --all` for `inkling`, and the HF history.
- **`magnitude-assess` on a sparse header-padded GGUF.** Read from source, not run: building the engine and its measurement job was out of scope (#56 already built `910072b1`).
- **GSQ's IQ-type path.** The paper and code describe scalar (K-quant) grids; how the ISTA files' IQ1–IQ3 and Q2_0 tensors were produced "with GSQ" isn't in any released file.
- **RCO and GSQ costs at 27B** are `[INFERENCE]` from the 8B/70B figures; none of the ISTA cards publishes the GPU time of its builds.
- **Exhaustive byte-equality** of Magnitude's file to the Source (sample and all scales only).

## Method

- **Sources, pinned.** Magnitude `910072b14f6a524e1e3a5acb7827af63a0fa1d62` (the 0.3.15 release commit; PR and release dates from the GitHub API); GSQ `03fc16484c369e3127225615d5e03e8d3a6043e3`, RCO `9a1e09c07d468109cbe60a1b87d5036034a79d10`, GSQ-RCO-eval `4c432654b91f55a8758f09a16f631898db95086a`; llama.cpp `22b99122e1dfe1d8a5175bfa2eaa8389699c0b92`; ISTA repo `f0da1097`, Magnitude repo `8cba23b1`, Source `ed40e7da` (the revision Magnitude names) and `fcd43a42` (current). Papers read from the arXiv PDFs.
- **Headers.** `inspect_gguf.py` reads the GGUF header and the safetensors index by range requests (`results/headers.json`); `size_accounting.py` compares it with the header of #26's exact file (built at the pin with `--outtype auto`, as in #26); `spot_check.py` reads expert slices and scale tensors from both files and compares them.
- **Load test.** `load_test.py` is the Baseline harness's own run (`bench.py`: purge, quiet gate at a 6 GiB floor, memory sampler, Responsive kill-switch) with `llama-server` at the pin, `--fit` defaults, context 8,704, on the M4 16 GB.
- **Cost.** No GPU time and no benchmark. About 2 minutes of Mac time for the load test (65 s at the quiet gate) and 7 minutes of range reads (≈ 0.4 GB).

## Files

- `prior-art-recheck/inspect_gguf.py`, `gguf_header.py`: header readers. `results/headers.json`: Magnitude's GGUF tensors and the Source's.
- `prior-art-recheck/spot_check.py` → `spot_check.json`.
- `prior-art-recheck/size_accounting.py` → `size_accounting.out` (needs a local copy of #26's file for its header: `MF_NATIVE_GGUF`).
- `prior-art-recheck/load_test.py` → `results/ink-magnitude-nvfp4-llamacpp-fit.{json,log,samples.json}`.

[hf-ink]: https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini
[hf-ink-commits]: https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini/commits/main
[hf-ggml]: https://huggingface.co/api/models/ggml-org/Inkling-2-Mini-GGUF/commits/main
[hf-unsloth]: https://huggingface.co/api/models/unsloth/Inkling-2-Mini-GGUF/commits/main
[hf-mag-commits]: https://huggingface.co/api/models/magnitudedev/Inkling-2-Mini-GGUF/commits/main
[hf-mag-readme]: https://huggingface.co/magnitudedev/Inkling-2-Mini-GGUF/blob/8cba23b1a0854924e711de3192001c9cf1976f6a/README.md
[hf-mag-tree]: https://huggingface.co/api/models/magnitudedev/Inkling-2-Mini-GGUF/tree/8cba23b1a0854924e711de3192001c9cf1976f6a
[hf-ista-commits]: https://huggingface.co/api/models/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/commits/main
[hf-ista-readme]: https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/f0da1097633dd7c2f5733e4077cff861be122245/README.md
[hf-ista-alloc]: https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/f0da1097633dd7c2f5733e4077cff861be122245/tensor-allocation/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.rco-allocation.txt
[hf-ista-qwen]: https://huggingface.co/api/models/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF
[hf-ista-qwen-readme]: https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/blob/main/README.md
[ll-32217]: https://api.github.com/repos/ggml-org/llama.cpp/pulls/32217
[mag-pr]: https://github.com/magnitudedev/magnitude/pull/311
[mag-pr-commits]: https://api.github.com/repos/magnitudedev/magnitude/pulls/311/commits
[mag-rel]: https://github.com/magnitudedev/magnitude/releases/tag/%40magnitudedev%2Fcli%400.3.10
[m-lic]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/Cargo.toml#L132
[m-catalog]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/catalog/README.md#L38-L39
[m-recs]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/cli/src/agent-docs/topics/recommendations.md#L6
[m-prec]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/docs/precision.md#L26
[m-readme]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/README.md#L63-L85
[m-mod]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/engine/executor/src/assessment/mod.rs#L1-L16
[m-est]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/engine/executor/src/assessment/estimate.rs#L1-L60
[m-costs]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/engine/executor/src/assessment/executor_costs.rs#L223
[m-census]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/engine/cost-model/src/census.rs#L1-L7
[m-terms]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/engine/cost-model/src/terms.rs#L23
[m-miss]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/engine/cost-model/src/miss_model.rs#L1-L39
[m-assess]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/engine/src/bin/magnitude-assess.rs#L158-L200
[m-opts]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/engine/src/options.rs#L41
[m-contract]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/service/contracts/src/models.rs#L1526-L1620
[m-assessor]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/service/server/src/assessment/assessor.rs#L610
[m-api]: https://github.com/magnitudedev/magnitude/blob/910072b14f6a524e1e3a5acb7827af63a0fa1d62/inference/service/api/src/lib.rs#L316-L319
[gsq-readme]: https://github.com/IST-DASLab/GSQ/blob/03fc16484c369e3127225615d5e03e8d3a6043e3/README.md
[gsq-pdf]: https://arxiv.org/pdf/2604.18556
[rco-pdf]: https://arxiv.org/pdf/2605.00649
[rco-readme]: https://github.com/IST-DASLab/RCO/blob/9a1e09c07d468109cbe60a1b87d5036034a79d10/README.md
[rco-quant]: https://github.com/IST-DASLab/RCO/blob/9a1e09c07d468109cbe60a1b87d5036034a79d10/src/search/quant.py#L79-L118
[ll-ggml]: https://github.com/ggml-org/llama.cpp/blob/22b99122e1dfe1d8a5175bfa2eaa8389699c0b92/ggml/include/ggml.h#L253-L263
[ll-arch]: https://github.com/ggml-org/llama.cpp/blob/22b99122e1dfe1d8a5175bfa2eaa8389699c0b92/src/llama-arch.cpp#L187-L188
[ll-ink]: https://github.com/ggml-org/llama.cpp/blob/22b99122e1dfe1d8a5175bfa2eaa8389699c0b92/src/models/inkling2.cpp#L104
[ll-loop]: https://github.com/ggml-org/llama.cpp/blob/22b99122e1dfe1d8a5175bfa2eaa8389699c0b92/src/models/inkling2-loop.cpp#L5-L60
[ll-models]: https://github.com/ggml-org/llama.cpp/blob/22b99122e1dfe1d8a5175bfa2eaa8389699c0b92/src/models/models.h#L2533
[ll-model]: https://github.com/ggml-org/llama.cpp/blob/22b99122e1dfe1d8a5175bfa2eaa8389699c0b92/src/llama-model.cpp#L1943-L2013
[ll-loader]: https://github.com/ggml-org/llama.cpp/blob/22b99122e1dfe1d8a5175bfa2eaa8389699c0b92/src/llama-model-loader.cpp#L968-L1005
[ll-metal]: https://github.com/ggml-org/llama.cpp/blob/22b99122e1dfe1d8a5175bfa2eaa8389699c0b92/ggml/src/ggml-metal/ggml-metal-device.m#L1534
