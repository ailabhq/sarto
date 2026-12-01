# Qwen3.8-27B at BF16 from an external SSD on the M4 16 GB

Ticket: "How fast is Qwen3.8-27B at BF16 from an external SSD on the M4 16 GB, single-stream and batched, and does it stay Responsive?" (map: "Source-precision Fits, the Source's own weights run from disk for overnight batches").

Status: draft, filled in as runs finish.

## Setup

- **Machine:** Mac mini M4, 16 GB, macOS 26.6.2. The usual desktop stays open. Another agent session on the same Mac ran wrangler dev servers, node tests and headless Chrome in bursts throughout.
- **Drive:** SSD1, a Lenovo PS6S PSSD, 1 TB, **USB 3.2 Gen 2 (10 Gb/s)**, formatted **exFAT** (fskit), mounted at `/Volumes/SSD1`.
- **Source:** `Qwen/Qwen3.8-27B@37561816`, 55.59 GB in 32 files. Downloaded straight onto SSD1 with curl, 8 files at a time, in 40.6 min (~23 MB/s over Wi-Fi). All sizes and LFS sha256 match (`download.sh`). `hf download` doesn't work on this volume: huggingface_hub's file locks never acquire on exFAT.
- **llama.cpp:** `22b99122e1df` (the pin of the earlier benchmarks). It **includes the GDN replay rollback**, ggml-org/llama.cpp#31669 (`d35dc4d`, ancestor of the pin).
- **Harness:** `bench.py` from the earlier benchmarks: quiet gate (6 GiB floor), Monitor, Responsive probes and SIGKILL kill-switch. Every run purges the file cache first (`sudo -n purge` works on this Mac).
  - Change for these runs, chosen because they last 30 min to hours while another session shares the Mac: other processes' CPU is recorded, not used to stop a run (as `run_convert.py` already did for conversions). The quiet gate still holds every start.
  - A Stall is run once more, as decided in "Does one ≥ 500 ms pause with memory pressure never critical fail Responsive, or is the run retried?".

## The drive's read speed

`readspeed.py`, 2 GiB per test, each on a Source shard last read long before:

| Read path | GB/s |
|---|---|
| F_NOCACHE, 8 MiB, 1 thread | 0.503 |
| F_NOCACHE, 1 MiB, 1 thread | 0.483 |
| F_NOCACHE, 4 MiB, 4 threads | 0.517 |
| F_NOCACHE, 1 MiB, 8 threads | 0.509 |
| buffered 8 MiB preads | 0.535 |
| mmap, first touch of every 16 KiB page | 0.398 |

Parallelism adds nothing, so ~0.5 GB/s is the drive or exFAT, not the 10 Gb/s link. sha256 over all 55.59 GB took 107 s (0.52 GB/s). For comparison, the Mac's internal disk measured 1.65 GB/s with F_NOCACHE (8 MiB, 4 threads) but **0.33 GB/s through mmap page faults**: llama.cpp's mmap read path is fault-bound and gains nothing from the faster disk.

## Getting the weights onto the SSD

The same commands as ggml-org's `convert.log` for `ggml-org/Qwen3.8-27B-GGUF@c1869413`, at the pin, each under `run_convert.py`'s Monitor (`prepare.sh`):

| Step | Wall | Output | Responsive | Notes |
|---|---|---|---|---|
| `convert_hf_to_gguf.py --outtype bf16 --no-mtp` | 321 s | 53.81 GB | yes (critical 0.5 s, max window 8 ms) | peak RSS 7.3 GiB, 51.7 GiB page-ins, 2.6 GiB swapped out |
| `--outtype bf16 --mtp` | 25 s, then 41 s | 5.95 GB | **Stall**, then yes | first run killed by a 607 ms window check at 22 s, pressure never critical; the rerun passed |
| `llama-quantize` MTP → Q8_0 | 26 s | 3.16 GB | yes | |

Peak disk on SSD1: Source 55.59 GB + BF16 53.81 GB + MTP 5.95 + 3.16 GB = 118.5 GB. The Source and the BF16 GGUF have to sit side by side, because the converter writes from the safetensors.

Against ggml-org's published files (`compare_published.py`: headers, plus the first and last MiB of 24 sampled tensors read by HTTP range):
- **BF16:** the values are the same, but the file is not byte-identical (sha256 `cfd1eeb6…` vs `ee11e869…`).
  - The pinned converter fuses `attn_qkv`+`attn_gate` and `ssm_beta`+`ssm_alpha` (755 tensors vs 851), as already seen in "Can a per-tensor streaming converter build both reference models' GGUFs…".
  - Every sampled common tensor is byte-equal except `ssm_a`, the converter's `-exp(A_log)` in F32, which varies with the torch build (seen there too). That is a derived constant, not a Source weight.
- **MTP Q8_0:** 18/18 tensors, same types and shapes, samples byte-equal.

## Runs

All runs: 8,000-token prompt, F16 KV cache, flash attention, `-ub 2048`.

### Placement

| Run | Placement | Result |
|---|---|---|
| `b-n1-fit` | what `--fit` chooses: `-ngl 10` (llama-fit-params) | **Memory failure, not Responsive.** Wired rose from 2.1 to 12.9 GiB at t ≈ 122 s, as Metal made the 10 mmap-backed GPU layers and the 2048-token compute buffer resident. The page cache the other 54 layers stream through fell to 0.1 GiB, pressure went critical (1.8 s), and a 638 ms window check fired the kill-switch at 136 s. |
| `b-n1-ngl0` | every layer memory-mapped on the CPU (`-ngl 0`) | **Responsive.** Pressure never left normal for 41 min, peak wired 2.28 GiB, worst window check 16 ms, 0 swapped out. |

`--fit` sizes the GPU share against Metal's working-set limit with a 1 GiB margin. It doesn't know that the mmap stream needs the rest of RAM as page cache, so its choice fails here. Following the rule from "Does a candidate's memory cost add to the desktop's load…" (after a memory failure, back off on weights), every later run uses `-ngl 0`.

### Single stream and batched

| Run | Prefill 8K | Decode | Tokens/step | Responsive | Peak wired / swap-outs / warning pressure |
|---|---|---|---|---|---|
| `b-n1-ngl0` (batched-bench, k = 0) | 900 s (8.9 tok/s) | **158 s/token, 23 tok/h** | 1 | yes, window max 16 ms | 2.28 GiB / 0 / 0 s |
| `s-n1-k0` (llama-server, docs text, k = 0) | 1,038 s (7.7 tok/s) after a 450 s load | **22 tok/h** (159 s/step) | 1 | yes, window max 16 ms | 2.08 GiB / 0 / 0 s |
| `s-n1-k2` (MTP Q8_0 draft, k = 2) | 1,081 s | **52 tok/h** (171 s/step) | 2.5 (90 % of drafts accepted) | yes, window max 17 ms | 4.50 GiB / 0 / 163 s |
| `s-n1-k4` (MTP Q8_0 draft, k = 4) | 1,087 s | **80 tok/h** (168 s/step) | 3.75 (73 % accepted) | yes, window max 24 ms | 4.87 GiB / 0.58 GiB / 1,776 s |
| `b-n4.2` (batched-bench, N = 4, shared 8K prompt) | 899 s | **86 tok/h** (4 × 8 tokens in 1,338 s) | – | yes, window max 106 ms | 3.38 GiB / 0 / 182 s |

`b-n4` first ended as a Stall: one 2.16 s late sleep timer at t = 929 s, pressure never critical, window and spawn checks fine. It was retried once, as the rule says, and `b-n4.2` passed.

Against the throughput research ("How much do batched decoding and speculative decoding multiply throughput…"), scaled from its 2.2 GB/s to the 0.28 GB/s mmap actually reaches:
- single stream: predicted ≈ 26 tok/h at 0.28 GB/s, measured 22–23;
- MTP: predicted E(k=4) = 3.64 tokens/step, measured 3.75; a step costs 6–8 % more than without a draft;
- batching: four streams cost one weight read per step, as predicted: 86 tok/h is 3.7× the single stream.

The 10-thread probe, N = 8, N = 14, N = 11 with k = 4 and the scoring pass did not finish: each died when the drive dropped (`results/lost/`). **The Qwen runs are paused here** until the drive problem is solved.

### The drive dropping out

Under the sustained mmap reads the kernel reset SSD1's USB mass-storage interface again and again. Sometimes the drive re-enumerated and the run survived; sometimes it did not, and the volume was force-unmounted mid-run. Drops that lost a run, all on 29 Nov: 01:12, 07:27, 12:00, 13:19, 14:30, 14:44, 15:50, 17:35, one during the scoring pass started at 17:46, and 18:42. Resets the drive recovered from: 00:04, 00:15, 06:08, 06:36, 10:24, 11:14. Before the 14:44 drop the drive's read commands timed out for about 25 s (`AppleUSBIORequest … status 0xe00002d6 (timeout)`). Changing to another port (USB location `0x00200000` → `0x01200000`) and letting the drive cool for 20 min didn't help: after a re-plug it lasted 68, 8 and 23 min. `[INFERENCE]` The drive or its cable fails under sustained reads, probably from heat; the USB link itself was always 10 Gb/s. Runs that lost the volume are kept in `results/lost/`. The campaign waits for the volume before each run and walks its list again until every run has a result. (`usb_storage_resets` in the run JSONs is empty because its log predicate was wrong; it was fixed after the runs.)
