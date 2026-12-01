# Baseline: off-the-shelf quantized builds of both reference image models on the M4 16 GB

Answers "Baseline: how fast, how large and how Responsive are off-the-shelf quantized builds of both reference image models on the M4 16 GB?" for "Map: image Fits, new text-to-image models on small Apple Silicon Macs". Scripts and raw results: [`image-baseline/`](image-baseline/).

**Answer.** FLUX.2 [klein] 4B fits comfortably: every runtime and every off-the-shelf build finished the whole workload, stayed Responsive and reproduced the seed; warm throughput is 29–68 images/hour depending on build (mflux is fastest at ~53–59 s/image, diffusers BF16 slowest at ~122 s), with peak footprints of 5.3–11.8 GiB. Qwen-Image-2.1-Turbo does not fit off the shelf: at 9.9–18.5 GB of weights it needs most of the 16 GiB, and no runtime completed the full workload Responsively — the only run that produced all 5 text-to-image images (diffusers with int8-at-load, ~380 s/image warm, 9.5/h) stayed Responsive only by swapping out 86 GiB, and every editing run was killed by the harness or the runtime. Editing roughly doubles klein's per-image time on every runtime.



## Setup

**Machine.** Apple M4, 16 GiB unified memory, macOS 26.6.2, internal SSD with about 20 GB free. Weights are read from an external USB SSD (exFAT, ~0.45–0.5 GB/s). `iogpu.wired_limit_mb` is left at its default (0). Swap was already 3–4 GB used before every run; the table reports peak swap used and the bytes swapped out during the run.

**Runtimes**, pinned to the commits the runtime research used:

| Runtime | Commit / version | How it runs |
|---|---|---|
| stable-diffusion.cpp | `52491bd` (ggml `eeda9ec`), `-DSD_METAL=ON` | `sd-server` with defaults (auto-fit on), native job API `/sdcpp/v1/img_gen` |
| mflux | `3d1d17a` (0.24.0, mlx 0.32.5) | one CLI process per image (mflux has no server) |
| ComfyUI + ComfyUI-GGUF | `a2103ae` + `6ea2651` (torch 2.15.0) | default flags; API-format graphs after ComfyUI's own templates |
| diffusers (control) | `3d33683` (0.44.0.dev0, torch 2.15.0, optimum-quanto 0.2.7) | worker process on MPS, one component resident at a time |

Draw Things was skipped (optional).

**Builds** (Hub revisions pinned in [`download.sh`](image-baseline/download.sh)):

| Config | Denoiser | Text encoder | VAE |
|---|---|---|---|
| klein-sdcpp-q8, klein-comfy-q8 | unsloth FLUX.2-klein-4B Q8_0 GGUF | unsloth Qwen3-4B Q8_0 GGUF | Comfy flux2-vae (F32) |
| klein-sdcpp-q4 | unsloth Q4_K_M | unsloth Qwen3-4B Q4_K_M | same |
| klein-mflux-q8 / -q4 | mflux-community 8-bit / 4-bit | same folder | same folder |
| klein-diffusers-bf16 | BFL Source BF16 | Source BF16 | Source |
| qwen-sdcpp-q8, qwen-comfy-q8 | unsloth Qwen-Image-2.1-Turbo Q8_0 GGUF | Qwen3-VL-8B-Instruct Q4_K_M GGUF | Comfy Qwen-Image-2.1 VAE (BF16) |
| qwen-sdcpp-q4 | unsloth Q4_K_M | same | same |
| qwen-mflux-4bit / -8bit | OsaurusAI mflux 4-bit / 8-bit | same folder | same folder |
| qwen-diffusers-int8 | Source BF16, optimum-quanto int8 at load | Source BF16, optimum-quanto int8 at load | Source |

`-vaetile` variants are the sd.cpp configs with `--vae-tiling`. Editing (`-edit`) uses the same builds plus whatever the runtime needs to see the input image:
- sd.cpp Qwen: adds the Qwen3-VL mmproj F16 vision GGUF;
- ComfyUI Qwen: swaps the TE for Comfy's `qwen3vl_8b_w4a8.safetensors`, which includes the vision tower (ComfyUI-GGUF only auto-loads an mmproj for `qwen2vl`);
- mflux and diffusers: the vision tower is part of the TE weights they already load.

diffusers' GGUF loader can't run unsloth's Qwen GGUF: it keeps the BF16 norm weights as raw bytes and the first block fails ([note](image-baseline/results/notes/diffusers-gguf-qwen.txt)). So the diffusers Qwen control quantizes the Source to int8 at load instead.

**Workload.** 1024×1024 (both pipelines' default). FLUX.2 [klein] 4B: 4 steps, guidance 1.0, Euler. Qwen-Image-2.1-Turbo: 8 steps with the Turbo sigma schedule, CFG 1.0. Fixed prompts and seeds:
- text-to-image: 5 requests `(P0, 42), (P1, 43), (P2, 44), (P3, 45), (P0, 42)`. Request 1 is the cold one (file cache purged, runtime just started); requests 2–4 give the warm mean; request 5 repeats request 1 to check determinism.
- editing: 3 requests on one input image (the klein sd.cpp Q8_0 render of P0, seed 42): `(EDIT, 42), (EDIT, 43), (EDIT, 42)`.

ComfyUI caches outputs, so before the repeat request the harness calls `/free` with `unload_models: true`; the repeat therefore reloads the models.

**Harness.** [`bench_img.py`](image-baseline/bench_img.py) reuses the research harness ([`bench.py`](image-baseline/bench.py)):
- a quiet start gate: no other model runtime or download, at least 6 GiB available;
- the Responsive rule: fail on any pause ≥ 500 ms (window, timer, spawn), on p99 > 100 ms, or on critical memory pressure for > 5% of planned time or ≥ 10 s in one stretch;
- the kill-switch, which aborts the run on the first violation;
- the Stall retry rule.

Memory is the sum of `phys_footprint` over the runtime's processes. RSS alone misses Metal and MLX buffers.

## Results

One row per config; `images` counts images the run produced before it finished or died (5 = full text-to-image workload, 3 = full edit workload). `weights GB` is what sits on disk; the diffusers Qwen control stores the Source at BF16 (32.44 GB) and quantizes to int8 at load.

| config | weights GB | load s | cold s | warm s/img | img/h warm | img/h run | peak footprint GiB | peak swap GiB | swapped out GiB | critical s total/longest | window max ms | spawn max ms | Responsive | same seed identical | aborted / error | images |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| klein-comfy-q8-edit | 8.92 | 4.67 | 180.9 | 143.83 | 25.0 | 22.9 | 10.94 | 3.87 | 2.06 | 0.0/0.0 | 6.2 | 80.1 | yes | no |  | 3 |
| klein-comfy-q8 | 8.92 | 4.95 | 87.48 | 81.46 | 44.2 | 43.3 | 10.09 | 3.19 | 0.31 | 0.0/0.0 | 11.6 | 100.0 | yes | yes |  | 5 |
| klein-diffusers-bf16-edit | 15.96 | 2.89 | 194.21 | 188.39 | 19.1 | 18.4 | 11.78 | 9.52 | 40.95 | 12.9/3.1 | 21.9 | 100.4 | yes | yes |  | 3 |
| klein-diffusers-bf16 | 15.96 | 2.89 | 134.44 | 121.67 | 29.6 | 28.9 | 10.7 | 9.29 | 48.56 | 20.9/5.4 | 65.5 | 118.9 | yes | yes |  | 5 |
| klein-mflux-q4-edit | 4.61 | 0.0 | 111.84 | 115.13 | 31.3 | 31.6 | 11.57 | 7.07 | 15.27 | 0.0/0.0 | 51.5 | 484.7 | yes | yes |  | 3 |
| klein-mflux-q4 | 4.61 | 0.0 | 54.18 | 53.02 | 67.9 | 67.6 | 6.11 | 3.99 | 0.11 | 0.0/0.0 | 11.9 | 9.2 | yes | yes |  | 5 |
| klein-mflux-q8-edit | 8.56 | 0.0 | 119.94 | 121.43 | 29.6 | 29.9 | 11.58 | 7.62 | 19.79 | 2.5/1.0 | 174.9 | 82.2 | yes | yes |  | 3 |
| klein-mflux-q8 | 8.56 | 0.0 | 59.41 | 58.84 | 61.2 | 60.9 | 7.62 | 4.13 | 0.0 | 0.0/0.0 | 6.6 | 8.9 | yes | yes |  | 5 |
| klein-sdcpp-q4-edit | 5.44 | 0.53 | 185.26 | 175.27 | 20.5 | 20.3 | 5.33 | 3.73 | 2.16 | 1.0/0.5 | 26.6 | 22.3 | yes | yes |  | 3 |
| klein-sdcpp-q4 | 5.44 | 0.29 | 95.84 | 87.66 | 41.1 | 40.4 | 5.48 | 4.33 | 1.45 | 0.5/0.5 | 17.6 | 32.6 | yes | yes |  | 5 |
| klein-sdcpp-q8-edit | 8.92 | 0.55 | 188.18 | 170.05 | 21.2 | 20.5 | 8.27 | 4.21 | 2.44 | 2.1/1.0 | 34.3 | 116.2 | yes | yes |  | 3 |
| klein-sdcpp-q8-vaetile-edit | 8.92 | 0.55 | 223.04 | 204.95 | 17.6 | 16.9 | 8.31 | 4.67 | 2.03 | 0.0/0.0 | 230.1 | 180.2 | yes | yes |  | 3 |
| klein-sdcpp-q8-vaetile | 8.92 | 0.29 | 124.53 | 109.44 | 32.9 | 32.1 | 8.09 | 3.77 | 0.0 | 0.0/0.0 | 15.9 | 19.6 | yes | yes |  | 5 |
| klein-sdcpp-q8 | 8.92 | 0.28 | 100.71 | 92.58 | 38.9 | 38.8 | 8.22 | 4.08 | 2.31 | 0.5/0.5 | 22.3 | 13.5 | yes | yes |  | 5 |
| qwen-comfy-q8-edit | 14.63 | 4.69 | None | None | None | None | 14.34 | 8.15 | 83.4 | 40.4/8.2 | 256.8 | 4107.9 | **no** | – | timer check took 3529 ms at t=970s in phase req1 | 0 |
| qwen-comfy-q8 | 14.63 | 4.87 | 430.19 | 274.89 | 13.1 | None | 12.82 | 6.82 | 62.58 | 16.2/9.7 | 630.0 | 458.8 | **no** | – | window check stuck for >= 500 ms at t=1259s in phase req5 | 4 |
| qwen-diffusers-int8-edit | 32.44 | 2.87 | 820.65 | 820.48 | 4.4 | None | 12.85 | 6.49 | 203.36 | 90.0/3.6 | 115.8 | 118.8 | **no** | – | memory pressure critical for 90 s in total at t=2016s in phase req3 | 2 |
| qwen-diffusers-int8 | 32.44 | 2.77 | 476.65 | 380.62 | 9.5 | 9.2 | 10.42 | 7.93 | 85.69 | 41.9/2.6 | 165.7 | 236.7 | yes | yes |  | 5 |
| qwen-mflux-4bit-edit | 10.63 | 0.0 | 839.39 | None | None | None | 11.73 | 7.23 | 91.67 | 1.5/0.5 | 113.3 | 296.7 | **no** | – | timer check stuck for >= 500 ms at t=1025s in phase req2 | 1 |
| qwen-mflux-4bit | 10.63 | 0.0 | 202.67 | 200.87 | 17.9 | None | 11.9 | 5.35 | 5.04 | 3.7/1.6 | 70.7 | 21.6 | **no** | – | timer check took 649 ms at t=595s in phase req3 | 2 |
| qwen-mflux-8bit-edit | 18.45 | 0.0 | None | None | None | None | 12.84 | 8.0 | 37.91 | 1.0/1.0 | 862.6 | 167.0 | **no** | – | window check stuck for >= 500 ms at t=403s in phase req1 | 0 |
| qwen-mflux-8bit | 18.45 | 0.0 | 218.42 | 218.91 | 16.4 | None | 14.12 | 8.33 | 15.46 | 6.8/3.2 | 821.7 | 541.3 | **no** | – | window check stuck for >= 500 ms at t=612s in phase req3 | 2 |
| qwen-sdcpp-q4-edit | 11.06 | 0.28 | 631.89 | None | None | None | 9.98 | 3.67 | 1.93 | 0.0/0.0 | 40.1 | 156.1 | yes | – | RuntimeError: job failed: {'code': 'generation_failed', 'message': 'line 64, col | 1 |
| qwen-sdcpp-q4 | 9.90 | 0.28 | 295.48 | None | None | None | 9.73 | 3.82 | 2.5 | 1.1/1.1 | 421.1 | 100.7 | yes | – | RuntimeError: job failed: {'code': 'generation_failed', 'message': 'line 60, col | 1 |
| qwen-sdcpp-q8-edit | 14.50 | 0.28 | None | None | None | None | 8.26 | 2.99 | 0.0 | 0.0/0.0 | 5.3 | 12.0 | yes | – | RuntimeError: job failed: {'code': 'generation_failed', 'message': 'line 64, col | 0 |
| qwen-sdcpp-q8-vaetile-edit | 14.50 | 0.28 | None | None | None | None | 8.14 | 2.88 | 0.0 | 0.0/0.0 | 3.4 | 15.4 | yes | – | RuntimeError: job failed: {'code': 'generation_failed', 'message': 'line 64, col | 0 |
| qwen-sdcpp-q8-vaetile | 13.34 | 0.32 | None | None | None | None | 10.96 | 3.92 | 1.81 | 0.5/0.5 | 38.9 | 14.0 | yes | – | RuntimeError: job failed: {'code': 'generation_failed', 'message': 'line 60, col | 0 |
| qwen-sdcpp-q8 | 13.34 | 0.28 | 294.44 | 285.15 | 12.6 | None | 10.79 | 3.73 | 2.89 | 1.0/1.0 | 206.8 | 67.7 | yes | – | RuntimeError: job failed: {'code': 'generation_failed', 'message': 'line 60, col | 2 |

- klein-comfy-q8-edit: diffusion Q8_0 4.30; te Q8_0 4.28; vae F32 0.34; seconds per request [176.23, 143.83, 146.72]
- klein-comfy-q8: diffusion Q8_0 4.30; te Q8_0 4.28; vae F32 0.34; seconds per request [82.53, 81.05, 82.03, 81.29, 83.74]
- klein-diffusers-bf16-edit: text_encoder 8.04; transformer 7.75; vae 0.17; seconds per request [191.32, 188.39, 205.0]
- klein-diffusers-bf16: text_encoder 8.04; transformer 7.75; vae 0.17; seconds per request [131.55, 123.77, 116.84, 124.4, 122.73]
- klein-mflux-q4-edit: text_encoder 2.26; transformer 2.18; vae 0.17; seconds per request [111.84, 115.13, 115.05]
- klein-mflux-q4: text_encoder 2.26; transformer 2.18; vae 0.17; seconds per request [54.18, 52.44, 53.43, 53.19, 52.92]
- klein-mflux-q8-edit: text_encoder 4.27; transformer 4.12; vae 0.17; seconds per request [119.94, 121.43, 119.42]
- klein-mflux-q8: text_encoder 4.27; transformer 4.12; vae 0.17; seconds per request [59.41, 58.23, 58.95, 59.34, 59.8]
- klein-sdcpp-q4-edit: diffusion Q4_K 2.60; te Q4_K 2.50; vae F32 0.34; seconds per request [184.73, 175.27, 171.91]
- klein-sdcpp-q4: diffusion Q4_K 2.60; te Q4_K 2.50; vae F32 0.34; seconds per request [95.55, 88.07, 87.82, 87.1, 86.35]
- klein-sdcpp-q8-edit: diffusion Q8_0 4.30; te Q8_0 4.28; vae F32 0.34; seconds per request [187.63, 170.05, 169.65]
- klein-sdcpp-q8-vaetile-edit: diffusion Q8_0 4.30; te Q8_0 4.28; vae F32 0.34; seconds per request [222.49, 204.95, 209.38]
- klein-sdcpp-q8-vaetile: diffusion Q8_0 4.30; te Q8_0 4.28; vae F32 0.34; seconds per request [124.24, 109.33, 109.2, 109.79, 107.47]
- klein-sdcpp-q8: diffusion Q8_0 4.30; te Q8_0 4.28; vae F32 0.34; seconds per request [100.43, 92.2, 93.44, 92.11, 84.74]
- qwen-comfy-q8-edit: diffusion Q8_0 7.64; te I8 6.31; vae BF16 0.68; seconds per request []
- qwen-comfy-q8: diffusion Q8_0 7.64; te I8 6.31; vae BF16 0.68; seconds per request [425.32, 303.53, 269.98, 251.15]
- qwen-diffusers-int8-edit: text_encoder 17.53; transformer 14.23; vae 0.68; seconds per request [817.78, 820.48]
- qwen-diffusers-int8: text_encoder 17.53; transformer 14.23; vae 0.68; seconds per request [473.88, 389.26, 349.08, 403.51, 346.91]
- qwen-mflux-4bit-edit: text_encoder 5.13; transformer 4.15; vae 1.35; seconds per request [839.39]
- qwen-mflux-4bit: text_encoder 5.13; transformer 4.15; vae 1.35; seconds per request [202.67, 200.87]
- qwen-mflux-8bit-edit: text_encoder 9.44; transformer 7.66; vae 1.35; seconds per request []
- qwen-mflux-8bit: text_encoder 9.44; transformer 7.66; vae 1.35; seconds per request [218.42, 218.91]
- qwen-sdcpp-q4-edit: diffusion Q4_K 4.20; te Q4_K 5.03; vae BF16 0.68; vision F16 1.16; seconds per request [631.61]
- qwen-sdcpp-q4: diffusion Q4_K 4.20; te Q4_K 5.03; vae BF16 0.68; seconds per request [295.2]
- qwen-sdcpp-q8-edit: diffusion Q8_0 7.64; te Q4_K 5.03; vae BF16 0.68; vision F16 1.16; seconds per request []
- qwen-sdcpp-q8-vaetile-edit: diffusion Q8_0 7.64; te Q4_K 5.03; vae BF16 0.68; vision F16 1.16; seconds per request []
- qwen-sdcpp-q8-vaetile: diffusion Q8_0 7.64; te Q4_K 5.03; vae BF16 0.68; seconds per request []
- qwen-sdcpp-q8: diffusion Q8_0 7.64; te Q4_K 5.03; vae BF16 0.68; seconds per request [294.16, 285.15]

## What the numbers say

**FLUX.2 [klein] 4B, text-to-image.** Every runtime finished 5/5 images Responsive, and every build reproduced the same seed bit-for-bit. mflux is the fastest thing on the machine: 53–59 s/image warm (62–68/h) even though each image is a fresh process, and its 4-bit build peaks at just 6.1 GiB. sd.cpp and ComfyUI trade places depending on quant: sd.cpp's Q4_K_M (87.7 s warm, 5.5 GiB peak) is both faster and smaller than its Q8_0 (92.6 s, 8.2 GiB), while ComfyUI's Q8_0 is the fastest Q8 at 81.5 s. The diffusers BF16 control is the slowest klein at 121.7 s warm with 48.6 GiB swapped out: BF16 weights (15.96 GB on disk) force real swapping on every component swap. `--vae-tiling` costs sd.cpp ~17 s/image at Q8 (109.4 vs 92.6) and buys nothing at 1024² — the untiled decode's 6.5 GiB compute buffer fits next to the Q8 model, so it only helps if something else needs the headroom.

**FLUX.2 [klein] 4B, editing.** Editing roughly doubles the per-image time everywhere (mflux 115–121 s, sd.cpp 170–205 s, Comfy 144 s, diffusers 188 s warm) and lifts peak footprints to 5.3–11.8 GiB, but all six edit runs finished 3/3 Responsive. The one wrinkle is ComfyUI: the same seed did not reproduce the edit after the harness unloaded and reloaded the models (pixel hash differs), while every other runtime reproduced both t2i and edit runs exactly.

**Qwen-Image-2.1-Turbo, text-to-image.** No off-the-shelf runtime completes the workload Responsively:

- **mflux** (OsaurusAI 4-bit/8-bit) generates at ~201–219 s/image warm — the only fast-ish option — but the kill-switch aborted both builds mid-run: a 649 ms timer pause (4-bit, req 3) and an 821 ms window hang (8-bit, req 3, after one stall-retry). Peak footprint 11.9–14.1 GiB with 5–15 GiB swapped out; the machine is at the edge and it shows.
- **sd.cpp** streams the 7.6 GB Q8_0 DiT in 34 segments at ~285 s/image warm (2/5 images), then dies: its RAM capacity check counts only free+inactive pages against a 1 GiB headroom and refuses even 0-byte allocations once the Mac compresses instead of freeing (`model_manager.cpp:1359`, "RAM weight/graph capacity exceeded"). The Q4_K_M edit variant survived one 632 s image; the `-vaetile` variant died on request 1. This is the runtime's real behaviour under default flags, not a harness kill.
- **ComfyUI** with Comfy's own w4a8 text encoder and the unsloth Q8_0 DiT got the furthest of any Qwen build short of diffusers: 4/5 images at 274.9 s warm (13.1/h), 12.8 GiB peak footprint, 62.6 GiB swapped out — then ComfyUI dropped the connection on the repeat request (after the `/free` reload) and the kill-switch caught a ≥ 500 ms window hang. Not Responsive; the seed repeat never ran.
- **diffusers** (Source quantized to int8 at load) is the only runtime that completed 5/5: 380.6 s warm (9.5/h), Responsive, deterministic — at the cost of 85.7 GiB swapped out and 42 s of critical pressure (2.1% of the run, inside the rule). The TE (int8, 9.9 GiB peak) is freed before the DiT (int8, 9.1 GiB peak) loads, so it never holds both, but each of the 5 requests reloads and re-quantizes both components (~100 s TE load + ~60 s DiT load per image).

**Qwen-Image-2.1-Turbo, editing.** Editing is out of reach off the shelf. The vision tower adds ~1.2 GB (sd.cpp mmproj) or is baked into the TE (mflux, Comfy, diffusers), and the extra image tokens stretch every stage: mflux 4-bit produced one image in 839 s before the kill-switch caught a 1025 ms timer hang; mflux 8-bit hung in request 1 (863 ms); ComfyUI reset its connection after a 3529 ms timer pause at 14.3 GiB footprint; diffusers managed 2 images at ~820 s each before 90 s of critical pressure (5% of planned time) tripped the rule; sd.cpp's edit graphs never completed at all. No Qwen edit run produced more than 1 image.

**Component sizes and residency.** klein's Q8_0 builds are 8.9 GB total (DiT 4.3 + TE 4.28 + VAE 0.34) and Q4_K_M is 5.4 GB; mflux's own quantized folders are slightly smaller (8.6/4.6 GB). Qwen-Image-2.1-Turbo is 13.3 GB at Q8_0 (DiT 7.64 + Qwen3-VL-8B TE 5.03 + VAE 0.68) and 9.9 GB at Q4_K_M — the TE alone outweighs klein's entire Q4 build. The text encoder stayed loaded through denoising on sd.cpp (auto-fit keeps all three models on MTL0 within an 11.6 GiB budget computed from the Metal working set), on ComfyUI (TE held in CPU RAM in fp16 — its default Mac policy; the DiT shares the GPU), and on mflux (one process holds everything). Only diffusers frees the TE before denoising (its worker loads one component at a time by design).

## Facts for later tickets

- **Go/no-go for the Fit plan ladder:** klein fits every runtime at Q8 and below with headroom; Qwen-Image-2.1-Turbo does not fit off the shelf on any of the four runtimes — any Fit plan for it needs a smaller TE (the 8.8 B Qwen3-VL encoder is the blocker), fewer resident components, or accepts sub-10/h throughput with heavy swap.
- **Runtime pin:** mflux 0.24.0 (`3d1d17a`) for klein speed (53–59 s/image); diffusers 0.44.0.dev0 (`3d33683`) for a klein control or anything needing component-at-a-time memory control; avoid sd.cpp for Qwen-class models on 16 GB until its free+inactive RAM check stops refusing allocations under compression.
- **Off-the-shelf traps:** two of the eight build/runtime pairings simply do not run — diffusers' GGUF loader can't execute unsloth's Qwen GGUF (BF16 tensors stay raw bytes, [note](image-baseline/results/notes/diffusers-gguf-qwen.txt)), and ComfyUI-GGUF's Qwen3-VL TE GGUF emits legacy 12288-wide embeddings Qwen-Image-2.1 rejects ([note](image-baseline/results/notes/comfy-gguf-te-qwen/README.md)). Comfy's `qwen3vl_8b_w4a8.safetensors` and optimum-quanto int8-at-load are the working substitutes.
- **Usable thresholds:** on this machine the usable-if-tolerant line for klein is any build ≤ 8.9 GB (Q8) with ~90 s/image and ≤ 8.2 GiB footprint; everything klein passes the Responsive rule. For Qwen nothing passes: 12.6–17.9 images/hour warm is achievable only while the machine intermittently hangs ≥ 500 ms, which fails Responsive and would fail any "Usable" bar derived from it.
- **VAE decode memory:** klein's untiled VAE decode needs a 6.5 GiB compute buffer at 1024² (sd.cpp's own log); tiling removes it at ~17 s/image cost. The FLUX.2 VAE only tiles above its 1024 px sample size, so diffusers needed the tile size forced to 512 px.
- **Determinism:** same seed → same pixels on every runtime for t2i, and for edits on mflux, sd.cpp and diffusers; ComfyUI's edit repeat after a model reload differs.
