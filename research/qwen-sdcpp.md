# Qwen-Image-2.1-Turbo on stable-diffusion.cpp on the M4 16 GB, per-component mixes chosen by hand

Answers "Can Qwen-Image-2.1-Turbo run Responsive on stable-diffusion.cpp on the M4 16 GB, with a per-component mix chosen by hand and the memory check fixed?" for "Map: image Fits, new text-to-image models on small Apple Silicon Macs". Harness: the baseline's [`bench_img.py`](image-baseline/bench_img.py) with the mixes added, driven by [`campaign-58.sh`](image-baseline/campaign-58.sh) and [`campaign-58-internal.sh`](image-baseline/campaign-58-internal.sh). Raw results: [`qwen-sdcpp/results/`](qwen-sdcpp/results/). Table: [`qwen-sdcpp/table.py`](qwen-sdcpp/table.py).

**Answer.** Yes, for text-to-image and for editing, but only with every component's weights on disk (`--mmap --params-backend disk`), VAE tiling, and, for editing, Qwen's prefix cache off. Text-to-image then runs Responsive at about 325–370 s per image (10–11 images/hour) with the Q8_0, Q6_K or Q4_K_M DiT. Single-input editing runs Responsive at about 650 s per edit (5.5/hour). Every such run reproduced the same seed pixel for pixel. sd.cpp's default flags are not Responsive, with or without the memory-check patch, and the patch is not what makes the working mixes work: stock master ran the all-disk Q8_0 mix Responsive too. Usable (120 s at 1024²) is out of reach: denoising alone takes ~260 s (8 steps at ~32 s each) whatever the DiT's precision, so the time is compute, not memory.

## Setup

**Machine.** As in the baseline: Apple M4, 16 GiB, macOS 26.6.2, `iogpu.wired_limit_mb` 0. Swap was already 8.4–10.6 GiB used before every run (the runs started the day after the baseline, with other sessions' work in between); each result records it.

**Runtime.** stable-diffusion.cpp master [`5fdf590`](https://github.com/leejet/stable-diffusion.cpp/commit/5fdf590e4aa44598bdaeec3fbfa956aaed98b609) (2026-12-04, ggml `a30080c`), `-DSD_METAL=ON`, `sd-server`, built twice:

- **stock**, as committed (sha256 `1a7820ff…`). The macOS RAM check is unchanged on master: `available_ram_bytes()` counts only free + inactive pages against a fixed 1 GiB headroom.
- **patched** (sha256 `9f5b68d7…`), with this local patch to `src/core/backend_fit.cpp`, for this measurement only:

```diff
@@ -17,6 +17,7 @@
 #include <windows.h>
 #elif defined(__APPLE__)
 #include <mach/mach.h>
+#include <sys/sysctl.h>
 #endif
@@ -98,6 +99,16 @@ namespace sd::backend_fit {
 #elif defined(__APPLE__)
+        // What macOS itself counts as available (kern.memorystatus_level, the basis of its memory pressure levels).
+        // free + inactive alone drops below the 1 GiB headroom as soon as the Mac compresses instead of freeing.
+        int level        = 0;
+        size_t level_len = sizeof(level);
+        uint64_t memsize = 0;
+        size_t mem_len   = sizeof(memsize);
+        if (sysctlbyname("kern.memorystatus_level", &level, &level_len, nullptr, 0) == 0 &&
+            sysctlbyname("hw.memsize", &memsize, &mem_len, nullptr, 0) == 0 && level > 0) {
+            return (int64_t)(memsize / 100 * (uint64_t)level);
+        }
         const mach_port_t host = mach_host_self();
```

The ticket's example fix (also counting `speculative_count + purgeable_count`) would change almost nothing: `host_statistics64`'s `free_count` already includes the speculative pages (`vm_stat` subtracts them for display), and purgeable pages were 63 (1 MB) on this Mac. The patch uses the OS's own estimate instead. Each patched result carries the patch in `runtime_version.local_patch`.

**Builds.** Hub revisions as in the baseline's [`download.sh`](image-baseline/download.sh), plus `unsloth/Qwen-Image-2.1-Turbo-GGUF` Q6_K and Q5_K_M (same revision), `unsloth/Qwen3-VL-8B-Instruct-GGUF@b93a7ee` Q3_K_M, and `Qwen/Qwen3-VL-8B-Instruct-GGUF` `mmproj` Q8_0 (same revision). Unless the row says otherwise: text encoder Qwen3-VL-8B-Instruct Q4_K_M (5.03 GB), VAE BF16 (0.68 GB), and for editing the vision tower (`mmproj`) F16 (1.16 GB) or, in `-v8` rows, Q8_0 (0.75 GB).

**Levers tried** (each mix's exact arguments are in the list under the table):

| lever | flag |
|---|---|
| DiT quant | Q8_0 7.64 GB, Q6_K 6.27 GB, Q4_K_M 4.20 GB |
| smaller text encoder | Q3_K_M 4.12 GB instead of Q4_K_M |
| text encoder on the CPU | `--backend te=cpu` |
| text encoder freed before denoising | `--mmap --params-backend te=disk` |
| every component read from the page cache, nothing kept resident | `--mmap --params-backend disk` |
| VAE tiling | `--vae-tiling` |
| vision tower precision while editing | F16 or Q8_0 `mmproj` |
| Qwen's prefix cache while editing | `--model-args qwen_image_2_1_prefix_cache=false` |

The vision tower has no residency switch of its own: with `--params-backend disk` it is read from the page cache like every other component.

**Workload and harness.** Unchanged from the baseline: 1024², 8 steps, Turbo sigmas, CFG 1.0; text-to-image `(P0,42) (P1,43) (P2,44) (P3,45) (P0,42)`, editing `(EDIT,42) (EDIT,43) (EDIT,42)` on the same input image; quiet start gate after a purge, the Responsive rule, the kill-switch and the Stall rule (one retry after a hang without critical pressure; the first attempt is kept as `.stall1`). [`campaign-58.sh`](image-baseline/campaign-58.sh) also waits, before each run, until no other process holds more than 1.5 GiB for 120 s. That does not stop other sessions from starting work mid-run; each result records their CPU and memory (`memory.foreign_cores`, `memory.foreign_procs_over_1gib`).

**Weights on two disks.** The first runs read the weights from the external USB SSD, as the baseline did. The SSD detached three times (17:28, 18:48 and 18:59 on 2026-12-04, `disk6s1: device/channel is not attached`): `sd-server` reads its weights through `--mmap` and died with SIGBUS, and the next run found no model file. Those runs are kept apart in `results/*/ssd-detached/` and are not evidence. Everything after that, and repeats of the affected runs, read from the internal disk ([`campaign-58-internal.sh`](image-baseline/campaign-58-internal.sh) staged only the files each phase needed and deleted them afterwards). The table's "weights on" column says which.

## Results

`.stall1` rows are a Stall's first attempt; the row without the suffix is its retry. `(repeat)` rows ran the same config again later, on a quiet machine.

| run | weights on | sd.cpp | images | warm s/img | img/h warm | peak footprint GiB | peak wired GiB | swapped out GiB | critical s total/longest | warning s | Responsive | same seed identical | stopped by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m58-q4-disk-edit-v8 | USB SSD | patched | 0/3 | – | – | 8.38 | 12.15 | 4.96 | 0.5/0.5 | 73.4 | **no** | – | window check stuck for >= 500 ms at t=203s in phase req1 |
| m58-q4-disk-edit | USB SSD | patched | 0/3 | – | – | 6.5 | 10.46 | 17.49 | 27.1/13.4 | 55.1 | **no** | – | spawn check stuck for >= 500 ms at t=126s in phase req1 |
| m58-q4-disk | USB SSD | patched | 5/5 | 369.0 | 9.8 | 5.34 | 7.43 | 0.0 | 0.0/0.0 | 0.0 | yes | yes |  |
| m58-q4-tedisk | USB SSD | patched | 5/5 | 325.43 | 11.1 | 5.49 | 10.64 | 0.82 | 0.0/0.0 | 38.6 | yes | yes |  |
| m58-q6-disk | USB SSD | patched | 5/5 | 368.99 | 9.8 | 7.6 | 9.65 | 6.28 | 0.0/0.0 | 152.0 | yes | yes |  |
| m58-q8-disk-edit-v8 | USB SSD | patched | 0/3 | – | – | 9.45 | 13.03 | 3.63 | 0.0/0.0 | 49.5 | **no** | – | spawn check stuck for >= 500 ms at t=129s in phase req1 |
| m58-q8-disk-edit-v8.stall1 | USB SSD | patched | 0/3 | – | – | 9.35 | 12.87 | 9.62 | 0.0/0.0 | 500.9 | **no** | – | spawn check stuck for >= 500 ms at t=704s in phase req1 |
| m58-q8-disk | USB SSD | patched | 5/5 | 346.98 | 10.4 | 8.23 | 10.53 | 1.16 | 0.0/0.0 | 213.8 | yes | yes |  |
| m58-q8-tedisk | USB SSD | patched | 1/5 | – | – | 4.9 | 12.83 | 1.38 | 0.0/0.0 | 10.8 | yes | – | RuntimeError: job failed: {'code': 'generation_failed', 'message': 'line 48, column 21: pr |
| m58-q8 | USB SSD | patched | 0/5 | – | – | 12.22 | 13.11 | 8.13 | 3.0/2.5 | 34.3 | **no** | – | timer check took 748 ms at t=293s in phase req1 |
| m58-q4-disk-nopc-edit-v8 | internal | patched | 3/3 | 647.63 | 5.6 | 6.09 | 7.64 | 0.0 | 0.0/0.0 | 0.0 | yes | yes |  |
| m58-q4-disk-nopc-edit | internal | patched | 3/3 | 734.05 | 4.9 | 6.51 | 7.9 | 47.11 | 0.5/0.5 | 1721.8 | yes | yes |  |
| m58-q8-disk-edit | internal | patched | 0/3 | – | – | 9.24 | 12.52 | 2.09 | 0.0/0.0 | 35.0 | **no** | – | timer check took 995 ms at t=114s in phase req1 |
| m58-q8-disk-edit.stall1 | internal | patched | 0/3 | – | – | 9.59 | 12.91 | 6.39 | 0.0/0.0 | 168.9 | **no** | – | spawn check stuck for >= 500 ms at t=230s in phase req1 |
| m58-q8-disk-nopc-edit-v8 | internal | patched | 3/3 | 648.81 | 5.5 | 8.96 | 10.79 | 1.21 | 0.5/0.5 | 11.9 | yes | yes |  |
| m58-q8-disk-nopc-edit | internal | patched | 3/3 | 645.7 | 5.6 | 8.56 | 10.95 | 1.57 | 1.5/1.5 | 673.0 | yes | yes |  |
| m58-q8-disk | internal | patched | 2/5 | 351.45 | 10.2 | 8.75 | 10.48 | 7.06 | 0.5/0.5 | 139.9 | **no** | – | timer check stuck for >= 500 ms at t=745s in phase req3 |
| m58-q8-te3-disk | internal | patched | 5/5 | 325.52 | 11.1 | 8.67 | 10.61 | 0.54 | 0.0/0.0 | 84.1 | yes | yes |  |
| m58-q8-tecpu-disk | internal | patched | 5/5 | 327.62 | 11.0 | 8.53 | 9.94 | 0.09 | 0.0/0.0 | 29.1 | yes | yes |  |
| m58-q8-disk (repeat) | internal | patched | 5/5 | 323.16 | 11.1 | 8.54 | 9.89 | 0.03 | 0.0/0.0 | 35.6 | yes | yes |  |
| m58-q8-disk | internal | stock | 5/5 | 326.83 | 11.0 | 8.37 | 10.45 | 0.19 | 0.0/0.0 | 91.3 | yes | yes |  |
| m58-q8 | internal | stock | 0/5 | – | – | 11.56 | 12.12 | 5.96 | 1.6/1.6 | 35.2 | **no** | – | window check stuck for >= 500 ms at t=283s in phase req1 |
| m58-q8.stall1 | internal | stock | 0/5 | – | – | 4.76 | 8.55 | 0.77 | 0.0/0.0 | 0.0 | **no** | – | window check took 581 ms at t=14s in phase req1 |
| m58-q8-disk (repeat) | internal | stock | 5/5 | 323.56 | 11.1 | 8.55 | 10.08 | 0.06 | 0.0/0.0 | 75.3 | yes | yes |  |

- `m58-q4-disk-edit-v8`: diffusion qwen-image-2.1-turbo-Q4_K_M.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; vision mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf; `--mmap --params-backend disk --vae-tiling`
- `m58-q4-disk-edit`: diffusion qwen-image-2.1-turbo-Q4_K_M.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; vision mmproj-Qwen3VL-8B-Instruct-F16.gguf; `--mmap --params-backend disk --vae-tiling`
- `m58-q4-disk`: diffusion qwen-image-2.1-turbo-Q4_K_M.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; `--mmap --params-backend disk --vae-tiling`
- `m58-q4-tedisk`: diffusion qwen-image-2.1-turbo-Q4_K_M.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; `--mmap --params-backend te=disk --vae-tiling`
- `m58-q6-disk`: diffusion qwen-image-2.1-turbo-Q6_K.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; `--mmap --params-backend disk --vae-tiling`
- `m58-q8-disk-edit-v8`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; vision mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf; `--mmap --params-backend disk --vae-tiling`
- `m58-q8-disk`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; `--mmap --params-backend disk --vae-tiling`
- `m58-q8-tedisk`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; `--mmap --params-backend te=disk --vae-tiling`
- `m58-q8`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; `(defaults)`
- `m58-q4-disk-nopc-edit-v8`: diffusion qwen-image-2.1-turbo-Q4_K_M.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; vision mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf; `--mmap --params-backend disk --vae-tiling no prefix cache`
- `m58-q4-disk-nopc-edit`: diffusion qwen-image-2.1-turbo-Q4_K_M.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; vision mmproj-Qwen3VL-8B-Instruct-F16.gguf; `--mmap --params-backend disk --vae-tiling no prefix cache`
- `m58-q8-disk-edit`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; vision mmproj-Qwen3VL-8B-Instruct-F16.gguf; `--mmap --params-backend disk --vae-tiling`
- `m58-q8-disk-nopc-edit-v8`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; vision mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf; `--mmap --params-backend disk --vae-tiling no prefix cache`
- `m58-q8-disk-nopc-edit`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; vision mmproj-Qwen3VL-8B-Instruct-F16.gguf; `--mmap --params-backend disk --vae-tiling no prefix cache`
- `m58-q8-te3-disk`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3-VL-8B-Instruct-Q3_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; `--mmap --params-backend disk --vae-tiling`
- `m58-q8-tecpu-disk`: diffusion qwen-image-2.1-turbo-Q8_0.gguf; te Qwen3VL-8B-Instruct-Q4_K_M.gguf; vae qwen_image_2.1_vae_bf16.safetensors; `--backend te=cpu --mmap --params-backend disk --vae-tiling`

## What the numbers say

**What makes it fit.** Qwen-Image-2.1-Turbo's components are about 13.3 GB at Q8_0 DiT + Q4_K_M encoder. sd.cpp's default plan keeps the DiT resident on the GPU (about 7.3 GB wired across requests) and the encoder beside it, which leaves too little for the next prompt's encoding, the VAE decode and the rest of the Mac. With default flags the runs hit critical pressure in the first image and the server died (patched and stock alike). Freeing only the encoder (`te=disk`) is not enough at Q8_0: the next prompt's encoding fails for lack of RAM while the 7.3 GB DiT stays wired; at Q4_K_M (4.2 GB) it fits and is the fastest text-to-image mix (325 s). `--params-backend disk` keeps nothing resident: each segment's weights are read from the page cache when it runs (40–65 GiB of page-ins per run), and peak wired memory stays near 10.5 GiB instead of 12–13. Reading from the page cache costs nothing measurable: the all-disk Q8_0 mix samples at the same ~32 s/step as with the DiT resident.

**The VAE.** Untiled, Qwen's VAE decode at 1024² asks for an 8.8 GB Metal buffer; sd.cpp fails it and retries tiled on its own. Every mix past the defaults tiles from the start. The tiled decode takes ~58 s of the ~325 s.

**The patch.** On the working mixes the patch is neither needed nor measurably different: stock master ran the all-disk Q8_0 mix Responsive (327 s/image). The patched all-disk Q8_0 run passed from the USB SSD and failed once from the internal disk, with another session's 2.5 GiB process and 2.2 cores of foreign CPU running beside it. Repeated later on a quiet machine, patched and stock both passed 5/5 at 323–324 s, with under 0.1 GiB swapped out and no critical pressure: the failure was the other session, not the patch. The patch only changes what sd.cpp believes is free; under default flags, where the stock check refused allocations in the baseline, the patched build now lets the Mac run out of memory for real instead.

**Editing.** With the prefix cache on (the default), no edit run produced an image: Qwen caches the reference image's 4096 condition tokens between steps (about 2 GiB at FP16) on top of a 2–4.2 GB denoiser workspace, wired memory reached 12.2–13 GiB, and every run hung ≥ 500 ms in its first request, Stall retries included. With the cache off, all four edit runs (Q8_0 or Q4_K_M DiT, F16 or Q8_0 vision tower) finished 3/3 Responsive at 646–734 s per edit, deterministic. Sampling takes ~575 s of that (8 steps at ~72 s: the reference image doubles the tokens every step attends over, and without the cache its condition is recomputed each step). The vision tower's precision changes nothing measurable; the slowest edit run (734 s, 47 GiB swapped out) ran beside another session using 6.7 cores and a 2.4 GiB process.

**Speed.** Text-to-image: TE ~6 s, sampling ~260 s, tiled VAE ~58 s. Precision barely moves it: Q8_0 327–347 s, Q6_K 369 s, Q4_K_M 325–369 s; the text encoder on the CPU or at Q3_K_M changes nothing. The denoiser is compute-bound on the M4 at 1024² (about 32 s per step at any of these precisions), so no per-component mix brings Qwen-Image-2.1-Turbo near the 120 s Usable threshold on this Mac; it can only be a Slow-mode Fit here.

## Facts for later tickets

- **Runtime pin:** stable-diffusion.cpp can run Qwen-Image-2.1-Turbo Responsive on the M4 16 GB, text-to-image and editing, so the pin stands. The macOS memory-check fix is not a precondition for that: stock master `5fdf590` with `--mmap --params-backend disk --vae-tiling` is Responsive.
- **Fit plan levers that decide fitting** (for the Fit plan ladder): params residency (`--params-backend disk` with `--mmap`; `te=disk` alone only with a ≤ ~4 GB DiT), `--vae-tiling` for the Qwen VAE at 1024², and `qwen_image_2_1_prefix_cache=false` for editing. DiT and encoder precision barely move speed or fit once the weights are on disk; they still move size on disk and Quality loss.
- **Editing fits once the encoders are not resident:** with every component on disk, the vision tower (F16 or Q8_0) is read only while the prompt is encoded, so it does not have to be planned as a resident component.
- **Usable:** Qwen-Image-2.1-Turbo's best text-to-image time on the M4 16 GB is ~325 s per 1024² image, and editing ~650 s. Against the provisional 120 s threshold it is a Slow-mode Fit at any mix tried; the limit is the denoiser's compute, not memory.
- **Weights read through `--mmap` must sit on a reliable disk:** an external drive that detaches kills `sd-server` with SIGBUS mid-image.
- **Untiled VAE decode for Qwen at 1024² needs an 8.8 GB buffer:** the tiled decode costs ~58 s per image.
