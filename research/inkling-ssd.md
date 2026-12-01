# Inkling 2 Mini at Source precision on the M4 16 GB, weights on an external SSD

Answers "How fast is Inkling 2 Mini at Source precision on the M4 16 GB, single-stream and batched, and does it stay Responsive?". Scripts and raw results: [`inkling-ssd/`](inkling-ssd/).

## Setup

- **Machine:** Mac mini M4, 16 GB, macOS 26. Metal working set 11.84 GiB.
- **Volume:** every GGUF, and the Source it was converted from, is on the project's external SSD. It is a 1 TB USB 3.2 Gen 2 drive (10 Gb/s), exFAT. It reads at 0.48–0.52 GB/s with `F_NOCACHE`, and at about 0.3–0.4 GB/s through mmap page faults (`research/qwen-bf16-ssd`). The internal disk has 7.5 GB free, so the 22.9 GB file cannot go there.
- **Runtime:** llama.cpp `master` at `ce94c097bc2e6d8023728ce9f85de8247264d8b7` (1 Dec 2026). It includes `4c7344447` (#33062, Inkling NVFP4 pass-through) and `d35dc4d` (#31669, replay rollback for drafting on recurrent state); every run JSON records both (`llama_cpp`). Built with Metal + BLAS, plus `llama-mf-score` from the draft-packs branch.
- **Harness:** the Baseline's quiet gate, Monitor, Responsive probes and SIGKILL kill-switch (`bench.py`, `gate.py`). It uses the same policy as the Qwen BF16 runs: other processes' CPU is recorded but neither holds nor stops a run, a Stall is retried once, and a memory failure is not retried.

## The weights

- **Source:** `thinkingmachines/Inkling-2-Mini@c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, 20.19 GB, downloaded straight onto the SSD with `download.sh` (parallel curl) in 6 min. All LFS sha256s check.
- **Target, exact native** (`prepare.sh`): `convert_hf_to_gguf.py --outtype auto`, without `--fp8-as-q8`. Inkling's converter rejects `--no-mtp`; the DSpark head lives in its own `mtp.safetensors`, which only `--dspark` reads.
  - `Inkling-2-Mini-native.gguf`: **22,924,076,128 B**, sha256 `f77fe9ed…`, 744 tensors. That is the size the exact native path (I2) was predicted to have in "Is ggml-org's BF16 upcast of Inkling 2 Mini value-exact…".
  - The 20 NVFP4 expert layers stay NVFP4 (40 tensors, 11.47 GB, each with its F32 `.scale`). The 4 MXFP8 expert layers (20–23) are BF16, an exact upcast (8.15 GB). The rest is BF16/F32 as in the Source.
  - Conversion took 1,135 s on the SSD. It stayed Responsive: worst window check 16 ms, pressure never critical, 0.23 GiB swapped out, 21.5 GiB paged in.
- **Draft:** `--dspark --outtype bf16` (12 s), then `llama-quantize … Q8_0`: `dspark-Inkling-2-Mini-Q8_0.gguf`, 404,128,640 B, architecture `dflash`. A quantized draft is allowed.
  - The first quantize run was flagged not Responsive on a p99 window of 120 ms over just 24 samples (no pause ≥ 500 ms). It was rerun and passed (`quantize-dspark-q8.json`; the first run is kept as `.1`).

## Placement: keeping every NVFP4 expert on Metal

On the CPU, llama.cpp's NVFP4 dot product quantizes the activations to Q8_0, which Source precision forbids. The experts (19.6 GB) can't fit in Metal's 11.84 GiB, so they have to be streamed to Metal:

- `--cpu-moe` keeps the routed experts memory-mapped from the GGUF on the SSD; every other layer is on Metal (`-ngl 999 --fit off`).
- `--moe-cache-mib 2048 --moe-cache-cpu-share 0`: llama.cpp's MoE cache (`src/llama-moe-cache.cpp`) holds recently used experts in Metal memory and uploads every miss, rather than computing it on the CPU.
  - The cache serves ubatches of ≤ 32 tokens.
  - Larger ubatches are offloaded to Metal whole: the scheduler copies the layer's experts per ubatch (`GGML_OP_OFFLOAD_MIN_BATCH`, 32 on Metal).
  - So no NVFP4 expert runs on the CPU. Each run's log totals say so: "misses = … (0 on the CPU)".
- **The cache's size sets how many expert slots it keeps.** 2 GiB holds about one token's experts: 361 NVFP4 slots for 44 layer passes (the loop runs layers 6–17 three times) and 31 BF16 slots for 4 layers. 1 GiB holds 180 + 15. The minimum is 8 slots per group, about 0.5 GiB.
- **The offload's staging costs ~5.9 GiB of Metal compute buffer whatever the ubatch** (`llama-fit-params`, MiB):

  | `-ub` | cache | model | context | compute | total vs 12,123 free |
  |---|---|---|---|---|---|
  | 2048 | 2048 | 2,256 | 2,787 | 7,219 | 12,263: **Metal out of memory at the first ubatch** |
  | 1024 | 2048 | 2,256 | 2,627 | 6,882 | 11,766 |
  | 512 | 2048 | 2,256 | 2,547 | 6,721 | 11,525 |
  | 256 | 2048 | 2,256 | 2,507 | 6,641 | 11,405 |
  | 512, `--no-op-offload`, all experts on the CPU | 0 | 2,256 | 515 | 787 | 3,559 (not Source precision) |

  `-ub 512` is used. Prefill is read-bound anyway: each ubatch reads all experts once.
- **KV for 8K sequences doesn't fit beside that on Metal for more than one or two sequences** (~0.5 GiB each). The first batched runs therefore put the KV cache in host memory (`-nkvo`), still F16, with attention on the CPU.

## Runs

All runs: 8,000-token prompts (consecutive slices of llama.cpp's docs), F16 KV cache, flash attention, `-ub 512`, the expert placement above, gated and monitored. "Memory failure" means pressure reached critical along with a ≥ 500 ms pause; under the Stall rule it is not retried.

### Single stream

| Run | MoE cache | 8K prefill | Decode | Cache hit rate, read per token | Responsive | Peak wired / swap-outs / warning share |
|---|---|---|---|---|---|---|
| `s-n1-k0-c2g` | 2 GiB | 920 s (8.7 tok/s) after a 69 s load | **0.226 tok/s, 812 tok/h** (4.4 s/token) | 31.7 %, 1.31 GB | yes: critical 1.1 s, window max 18 ms | 13.33 GiB / **34.7 GiB** / 96 % |
| `s-n1-k0` | 1 GiB | 934 s (8.6 tok/s) | **0.193 tok/s, 696 tok/h** (5.1 s/token) | 15.9 %, 1.64 GB | yes: never critical, window max 18 ms | 12.27 GiB / 1.9 GiB / 96 % |
| `s-n1-k2` (DSpark Q8_0, k = 2) | 1 GiB | – | – | – | **no, memory failure**: 855 ms window hang 80 s into prefill, critical 1.5 s | 13.50 GiB / 5.1 GiB |
| `s-n1-k4` (DSpark Q8_0, k = 4) | 1 GiB | – | – | – | **no, memory failure**: 1,027 ms window hang during load, critical 1.3 s | 12.27 GiB / 0.8 GiB |

- **Decode is read-bound.** Every miss is an upload from the mmap, at about 0.32 GB/s.
  - Each token runs 47 layer passes × 8 experts = 376 expert uses (the loop runs layers 6–17 three times).
  - With the cache holding ≤ 1 token's worth, most of those are misses.
  - The 2 GiB cache is 17 % faster than 1 GiB, but it swapped out 34.7 GiB of other memory during the run.
- **The throughput research predicted ~7,500 tok/h at 2.2 GB/s.** Scaled to the 0.3 GB/s the mmap path gets, that is ~1,000 tok/h; measured: 700–810.
- **With the 1 GiB cache, DSpark does not fit** (the back-off below makes it run).
  - In a short ungated test (20-token code prompt, 1 GiB cache), 30 of 33 drafted tokens were accepted (2.7 tokens per step). But each step cost 14.6 s: the three tokens of a step use mostly different experts, and the cache hit 1.6 %.
  - At 8K, both draft runs were memory failures. The draft's context adds ~0.8 GiB of Metal compute buffer.
  - With the 2 GiB cache the draft didn't even start: Metal ran out of memory at the first ubatch (`results/draft-on-metal/`). It also failed with the draft forced to the CPU (`-ngld 0`, `-devd none`) and with the KV cache in host memory.

### Back-off: the MoE cache at its minimum

Following "Does a candidate's memory cost add to the desktop's load…" (after a memory failure, back off on weights), the cache was cut to 512 MiB, its minimum (8 BF16 slots for 4 layers, ~90 NVFP4 slots for 44 layer passes). That frees the room the draft and a second sequence need (`campaign-backoff.sh`):

| Run (512 MiB cache) | 8K prefill | Decode | Tokens/step | Cache hit rate | Responsive | Peak wired / swap-outs |
|---|---|---|---|---|---|---|
| `s-n1-k0-c512.2` | 931 s (8.6 tok/s) | **607 tok/h** (0.169 tok/s) | 1 | 6.9 % | yes, window max 112 ms | 12.40 GiB / 0.8 GiB |
| `s-n1-k2-c512.2` | 940 s | **589 tok/h** | 2.67 (87 % of drafts accepted) | 1.3 % | yes, window max 37 ms | 13.22 GiB / 3.7 GiB |
| `s-n1-k4-c512` | 997 s | **723 tok/h** | 4.0 (86 % accepted) | 0.1 % | yes, window max 29 ms | 12.88 GiB / 2.0 GiB |
| `s-n2-k0-c512` (2 slots, 2 prompts) | 2 × 8K in 2,097 s (7.6 tok/s) | **562 tok/h** for both streams together | 1 | 3.5 % | yes, window max 49 ms | 12.18 GiB / 1.0 GiB |

Both `s-n1-k0-c512` and `s-n1-k2-c512` first ended as Stalls (a 872 ms window hang in decode, and a 1,037 ms one 10 s into load, pressure never critical). Each passed on its single retry.

- **Drafting gains little.** k = 4 makes 4 tokens per step, but a step uploads the experts of 5 tokens:
  - 1,066 per step against 376 per token without a draft (17,051 misses in 16 steps; 23,079 in 64 tokens at k = 0). The 5 tokens share only about 45 % of their experts.
  - Net: +19 % over k = 0 (723 vs 607 tok/h); k = 2 is −3 %.
- **Batching gains nothing.** Two sequences make 2 tokens per step and read about twice the experts: 562 tok/h for both together, against 607 for one.
- **So the throughput research's batching and drafting multipliers don't hold for this MoE when it streams.** The research assumed a step reads the weights once whatever the rows. Here a step reads the experts its rows select: 8 of 128 per layer pass for each token. Those are largely different across tokens: ~45 % shared within a draft step, ~5 % across two sequences (357 uploads per token at N = 2, against 376 at N = 1). And the cache is too small to keep any. The gain stops at N = 1, k ≈ 4.

### Batched

Every batched run was a **memory failure**. Each used `llama-batched-bench` with one 8K prompt shared by N sequences (`-pps -kvu`), the KV cache in host memory (`-nkvo`) and the 1 GiB cache, or the server with N distinct prompts:

| Run | Killed at | Critical | Worst pause | Peak wired / swap-outs |
|---|---|---|---|---|
| `b-n1-nkvo` | 536 s, in prefill | 4.0 s | window 2,241 ms | 12.60 GiB / 26.0 GiB |
| `b-n4-nkvo` | 498 s, in prefill | 1.0 s | window 972 ms | 11.95 GiB / 3.7 GiB |
| `b-n8-nkvo` | 328 s, in prefill | 0.5 s | sleep timer 796 ms | 12.03 GiB / 2.0 GiB |
| `b-n12-nkvo` | 828 s, in prefill | 1.5 s | window 620 ms | 12.44 GiB / 12.4 GiB |
| `s-n11-k4-nkvo` (server, DSpark k = 4) | 220 s, in prefill | 0.5 s | window 953 ms | 13.42 GiB / 14.4 GiB |

Even N = 1 fails once its 0.5 GiB of KV is in host memory rather than on Metal: the Responsive single stream (`s-n1-k0`) has no room to spare. Only N = 2 with the minimum cache and KV on Metal fits (above).

### Scoring pass

`llama-mf-score` (prefill-only) scored the draft Inkling Reference pack: 17 items, 21,976 positions, built with transformers from the same Source revision. It used the same placement.

| Run | Settings | Result |
|---|---|---|
| `score-native` | `-b 512 -ub 512`, 1 GiB cache | **Stall**: one 1,234 ms window hang at t = 1,172 s, pressure never critical. Scored 7 items at 6.0–7.0 tok/s before it |
| `score-native.2` (its single retry) | same | **Stall** again: 1,065 ms window hang at t = 410 s |
| `score-native-ub256` | `-b 256 -ub 256`, 512 MiB cache | **Responsive**: 5,263 s (**88 min**, 4.2 tok/s), window max 57 ms, never critical. Peak wired 12.59 GiB, 5.7 GiB swapped out |

Halving the ubatch shortens each Metal command buffer, and that is what removed the window hangs. It costs a third of the speed (6.5 → 4.2 tok/s), because each ubatch still uploads every expert once.

**Quality loss of the exact native file:**

| Slice | Positions | Mean KLD | p99 KLD | Top-1 | Band |
|---|---|---|---|---|---|
| Whole pack | 21,976 | 0.0570 | 1.43 | 96.30 % | Rejected |
| 8K item | 8,153 | 0.1295 | 3.12 | 93.52 % | |
| Response tokens only | 12,408 | 0.0026 | 0.032 | 98.65 % | Near-lossless |
| 8K item, response only | 512 | 0.0021 | 0.033 | 99.80 % | |

**The "Rejected" is runtime disagreement, not loss.** The file holds the Source's values exactly. The pack's own cross-check (vLLM at the Source's precision against the transformers pack) scored mean KLD 0.0395 and top-1 96.26 % on its slice, which is in the same range and also fails the provisional tolerance. Both disagreements sit on prompt tokens. On response tokens the native Fit is Near-lossless, at the level of the KLD 0.0005–0.0025 seen between transformers and vLLM.

## Conclusions

- **Responsive at Source precision means one stream, KV on Metal, and a small expert cache.** Best case: **DSpark k = 4, 723 tok/h** (0.20 tok/s, 5 s/token), after a 16-min 8K prefill. Without the draft: 607–812 tok/h, depending on the cache.
- **Batch throughput doesn't exist here.** N = 2 is slower than N = 1 in total (562 tok/h), and every run with KV in host memory was a memory failure. This MoE's tokens choose nearly disjoint experts, so neither batching nor drafting reuses a read. Per run, the gain stops at N = 1, k ≈ 4.
- **mmap streaming did not break Responsive.** The throughput research expected it would. That held because the cache uploads misses into Metal buffers and the mmap pages are clean and reclaimable. What breaks it is memory: the 5.9 GiB offload staging plus any extra GiB, from KV, a larger cache or the draft's context. The margin is thin: two of the Responsive configurations first stalled once.
- **The speed is about 10× below the estimate** (7,500 tok/h single-stream at 2.2 GB/s). That gap is the read path and the drive: 0.3 GB/s through page faults on this drive, against 0.5 GB/s with `F_NOCACHE` reads here and 1.65 GB/s on the internal disk.
- **Scoring takes 88 min.** It was Responsive at `-ub 256` (one run) after two Stalls at `-ub 512`. The whole-pack band can't judge a Source-precision Fit of Inkling: on prompt tokens, both vLLM and llama.cpp disagree with the transformers Reference pack about equally.
- **InferSSD (release 261130.411) doesn't change this.** It streams experts only for the architectures in its model adapter, and Inkling is not among them. On Macs it computes experts on the CPU, where quantized kernels quantize the activations.
