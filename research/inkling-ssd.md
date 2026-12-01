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
- **2 GiB is the cache's minimum.** It holds one token's experts: 361 NVFP4 slots for 44 layer passes (the loop runs layers 6–17 three times) and 31 BF16 slots for 4 layers.
- **The offload's staging costs ~5.9 GiB of Metal compute buffer whatever the ubatch** (`llama-fit-params`, MiB):

  | `-ub` | cache | model | context | compute | total vs 12,123 free |
  |---|---|---|---|---|---|
  | 2048 | 2048 | 2,256 | 2,787 | 7,219 | 12,263: **Metal out of memory at the first ubatch** |
  | 1024 | 2048 | 2,256 | 2,627 | 6,882 | 11,766 |
  | 512 | 2048 | 2,256 | 2,547 | 6,721 | 11,525 |
  | 256 | 2048 | 2,256 | 2,507 | 6,641 | 11,405 |
  | 512, `--no-op-offload`, all experts on the CPU | 0 | 2,256 | 515 | 787 | 3,559 (not Source precision) |

  `-ub 512` is used. Prefill is read-bound anyway: each ubatch reads all experts once.
- **KV for N sequences of 8K doesn't fit beside that on Metal** (~0.5 GiB per sequence). From N = 4 on, the KV cache is in host memory (`-nkvo`), still F16, and attention runs on the CPU.

## Runs

(pending)
