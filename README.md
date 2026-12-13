# ada: an inference engine for RTX 40 laptops

## Resume here · December 13, 2026

**Benchmarks stopped by request.** The original 55 W service is back online.
No experimental binary was deployed. Read [CLAUDE.md](CLAUDE.md) first for
the exact resume steps, then the [performance tables and commands](docs/standalone.md)
and [machine-readable results](bench/results/2026-12-13-lookup/standalone.csv).

| GSQ IQ3_XXS workload | ADA revision | Prefill tok/s | Decode tok/s | Repetitions |
|---|---|---:|---:|---:|
| Python, 256 generated tokens | bbf8fb1 conventional | 111.35 | 54.28 | 5 |
| Story, 256 generated tokens | bbf8fb1 conventional | 116.23 | 57.15 | 5 |
| Full Rust edit | bbf8fb1 conventional | 534.43 | 55.58 | 5 |
| Full Rust edit | bbf8fb1 lookup | 538.84 | 71.84 | 5 |
| 16K retrieval | bbf8fb1 tuned prompt | 1,682.80 | 52.51 | 3 |
| 128,882-token retrieval | 3b3ee9c QSA scan | 1,600.56 | 40.41 | 1 |

All prompt requests were uncached. The 16K first decode was 43.36 tok/s.
Long-context comparisons use fresh servers. The 256K rerun was interrupted.
Next, isolate the serial logit drift with the staged dense path disabled
and enabled on the same binary, then time it if it passes. Complete paired
128K and 256K QSA trials. Leave the dense and QSA experiments off by default.
Avoid repeating the reverted state swap and pageable-expert cache experiments.

## Project

Target: Qwen4-35B-A3B (GSQ IQ3_XXS) on an i7-13650HX + RTX 4060 Laptop 8 GB + 24 GB DDR5, with higher prefill
and decode speed than Vibed Strata.

**ADA runs Qwen4 and serves an OpenAI-compatible chat API.** On the December 13 uncached tests,
Vibed Strata decoded Python faster and ADA decoded the story faster.
The host is Rust and the GPU kernels are CUDA.

The [December 13 measurements](docs/performance-analysis.md) compare conventional decoding, chained
MTP, GPU greedy selection and Q8/DP4A on the 55 W laptop. Conventional decoding remains the default.
For greedy Python and story requests, `ADA_DIRECT_PIN=1 ADA_GPU_GREEDY=1 ADA_COMPACT_HEAD=1`
reached 54.41 and 57.31 tok/s. The compact Q6 output matrix frees 83.36 MiB for the expert cache.
It reconstructs the original scales and is still opt-in. Use the
[experiment status and validation order](docs/optimization-roadmap.md) before enabling other paths.
Dense DP4A changes logits and generated text.

For edits that reproduce most of the input, the optional [standalone lookup
path](docs/standalone.md) verified the complete 423-token Rust edit at 71.84 tok/s
versus 55.58 conventionally. All ten completions matched. It increased p95
streaming gaps and did not generalize to ordinary code generation. Keep
conventional decode as the default. The [24 configurations](bench/results/2026-12-13-lookup/screens.svg)
cover separate decode, verification and prefill tests.

The [128K and 256K comparison](docs/long-context-variants.md) covers all three local Qwen4
quantizations on both engines, including the large disk-read cost of Q4_K_XL.
`ADA_NATIVE_EXPERTS=1` enables experimental native expert kernels for UD-IQ4_XS
and UD-Q4_K_XL. Leave it unset for GSQ. A separate 100 W test hit thermal throttling
on the long prompt. The standard benchmark still requires a 55 W limit.

On 16,384 tokens of repository text, the optional combination
`ADA_COMBINE_RMS=1 ADA_DIRECT_CONV=1 ADA_REUSE_HALF=1` improved median uncached prefill
from 1,630 to 1,692 tok/s. The test covered three requests per configuration.
For a 262,144-token limit use `ADA_CONTEXT=262144 ADA_WINDOW=32768` and reserve space
for the reply. The 247,536-token test retrieved all five codes at 1,419 prompt tok/s and
46.88 decode tok/s over 83 generated tokens. This is a single request.

![Median server decode throughput](docs/ada-decode.svg)

## Speed against Vibed Strata (same laptop, same model file, 2026-12-11)

| Through the server (`bench/baseline.py`, random words) | ada | Vibed Strata |
|---|---|---|
| Decode | 48 to 55 tok/s | 60 to 62 tok/s |
| Prompt, 1.1k tokens | 942 to 960 tok/s | 770 to 1360 tok/s |
| Prompt, 3.2k tokens | 1036 to 1046 tok/s | |
| Prompt, 130 tokens | 247 to 251 tok/s | |
| Prompt 19k / 53k tokens | 1,500 to 1,566 / 1,587 tok/s | |
| Prompt 129k tokens (`ADA_CONTEXT=131072`), then decode | 1,538 tok/s, 42.5 to 48.9 tok/s (4/5 needles) | 1,176 tok/s, 61.8 tok/s (4/5) |
| Prompt 248k tokens (`ADA_CONTEXT=262144`), then decode | 1,423 tok/s, 43.9 tok/s (5/5 needles) | 1,091 tok/s, 56.4 tok/s (5/5) |

The ada figures were taken with the GPU capped at 55 W (`nvidia-powerd` stopped). Vibed uses MTP speculative
decoding and 4096-token prompt blocks in this comparison. Random-word prompts make the expert cache hit less often (about 83%)
than ordinary text (about 93%), which is most of the difference between the two decode figures.

## Use

```sh
ada run MODEL.gguf "Explain why the sky is blue." -n 200
ada serve MODEL.gguf 127.0.0.1:8096        # /v1/chat/completions, streamed or not
```

Environment: `ADA_CACHE_MB` fixes the expert cache size (default: free VRAM), `ADA_BLOCK` the prompt block (default
8192, reduced to fit the VRAM budget), `ADA_DENSE32=1` selects the FP32 dense prompt path, `ADA_PROFILE=1` prints time per part.

For an explicit `ADA_BLOCK` divisible by 256, ADA tries that size first and falls back to smaller blocks if needed.
For example, `ADA_BLOCK=5632` can process 16,384 tokens in three passes on Q4_K_XL where automatic sizing picks
5,120 and needs four. Changing block boundaries can change the generated text at temperature zero.
See the [matched prefill tests](docs/native-prefill.md) for the performance and retrieval results.

Use `ADA_MTP=1` and request `qwen4-ada-mtp` to enable chained drafting. `ADA_MTP_DRAFTS=1`, `2` or `3`
fixes the depth. Omitting it uses the acceptance-based policy. With a smaller GPU window than the context,
MTP remains off unless the experimental tiered path is enabled.

Limits: pictures but not video or audio; context 32768 by default (`ADA_CONTEXT`, tested to 256k); thinking is always off;
one request at a time; Linux and an RTX 40 GPU; build is tuned to the machine it is built on.

## Verified

| Piece | How | Result |
|---|---|---|
| GGUF reader | Qwen3.5-9B and three Qwen4 quants, split files included | 912 tensors opened in 12 ms |
| 15 tensor formats, decoded in Rust | `ada check-quant` | bit-identical to ggml |
| Tokenizer (qwen35 / qwen4) | `tools/check_tokenizer.sh`, 44,724 tokens | identical to llama.cpp |
| Disk to VRAM, cold cache | `ada load`, 5.4 GB | 4.4 GB/s (memory map: 2.9 to 3.4; drive limit 4.6) |
| All 40 layers | `ada verify-model`, layer by layer against llama.cpp | every layer's two halves within 10%; same top five next tokens; router agrees in 7442/7496 slots, the rest near-ties |
| Prompt processing in blocks | `ada check-prefill`, 3,160 tokens | same next-token scores as one token at a time (2e-6) |
| MoE block: router, 8 experts, shared expert | `ada verify-moe`, inputs captured from llama.cpp, layers 0, 3, 20, 39 | same experts in 584/584 slots; 2e-7 from exact float; 1 to 3% from llama.cpp, which rounds its input to 8 bits |

## What the laptop can do (`ada probe`)

| | |
|---|---|
| RAM read | 55.7 GB/s on the 6 P-cores. Adding E-cores or hyperthreads makes it **slower** (41 to 49) |
| PCIe host to GPU | 12.7 GB/s |
| VRAM read | 216 GB/s |
| FP32 | 14.7 TFLOP/s |
| NVMe, 1 MB random | 1.3 GB/s at queue depth 1, 4.4 at 8 |
| Kernel launch + wait | 4.2 us |

## Expert kernels (`ada bench`, 40 layers x 8 experts, one token, weights already in VRAM)

| Layout | MB of weights | ms per token |
|---|---|---|
| ggml IQ blocks, decoded in the kernel | 378 | 5.6 to 6.1 |
| packed (`kernels/packed.cuh`) | 519 | 2.96 |

Both match ggml's CPU decoder on all 40 layers (max error about 3e-7 of the output range): `ada verify`,
`ada verify-packed`.

What mattered, in order:

1. Not letting a per-thread scratch array spill to local memory (118 ms to 6 ms).
2. Word `n` of a block holding weights `8n..8n+8`, so a warp reads its input as one contiguous kilobyte
   (70 us to 37 us per matrix).
3. Loading the input vector and codebook into shared memory once per block, with warps walking the rows
   (37 us to 20 to 26 us).

Not worth it: codebooks in `__constant__` memory (6x slower: divergent indices serialise).

## Where a token's time goes (decode, `ADA_PROFILE=1`, which itself adds waiting)

| Part | ms |
|---|---|
| 30 DeltaNet layers | 5.6 |
| Expert cache misses (about 7% of lookups) | 4.5 |
| Hyper-connection mixers | 4 |
| Expert maths | 3.2 |
| Output matrix | 3 |
| Attention, router, per-layer embeddings, rest | 5 |

What helped most, in order: fetching only what is missing and repacking it on the GPU (98 to 12 ms); keeping Q4_K,
Q5_K and IQ4_XS matrices in 4 or 5 bits with their own GPU kernels (deltanet 6.8 to 5.6 ms); a sampled
eviction with credit for popular experts (hit rate +1%, and cheap enough to use).

Not worth it: one block per row for few-row matrices (no change), a hash-map popularity lookup per candidate slot
(27% slower), batching a layer's miss transfers (no change).

Much of the mixers' time is the gap between hundreds of tiny dependent launches. CUDA graphs, with routing kept on
the GPU, are the likely next step.

## Prompt processing (2026-12-12)

| Change | Effect |
|---|---|
| Experts grouped by token: each expert's weights read once per block | expert maths 3.0 to 2.1 ms per token |
| A popular expert's tokens split into chunks of 8, and each job's rows over several GPU blocks | fixes the imbalance grouping caused; 8-token passes 39 to 61 tok/s |
| Blocks of 1024 tokens, attention done in slices of 128 queries | fewer expert fetches per token, bounded memory |
| Missed experts copied out of RAM by 6 cores (large transfers only) | fetch 3.2 to 1.6 ms per token |
| Up to 8 tokens: matrices read once for all of them, without expanding to f32 | short follow-up messages |
| TF32 tensor cores | 6% faster, but scores move by up to 0.2: off by default |
| 6-core copy for single-token misses | about 1 tok/s slower: not used |

Why MTP is not done yet: in this model each token needs its own 8 experts, so checking a drafted token costs close
to generating it (an 8-token pass costs about 5 single tokens). Speculative decoding would gain perhaps 10% here
unless the per-token expert cost falls first. CUDA graphs were also measured to matter little: launching takes
1.8 ms of CPU time per token, about 1,350 launches.

## Round of 2026-12-12 (afternoon)

| Change | Effect |
|---|---|
| Prompt buffers borrow expert-cache slots only while a prompt is read | cache 7,997 to 8,753 slots |
| Expert usage saved to `~/.cache/ada/`, the busiest loaded at start | first reply 74 to 85% hits (27 to 33 tok/s) |
| Every expert held in page-locked RAM (when 18 GB is free; `ADA_PIN=0` to skip) | misses copied by the GPU alone; code prompt 32 to 36 tok/s |
| Q6_K matrices in 6 bits (4 + 2) instead of bytes | output matrix 3.05 to 2.40 ms; 9,021 slots |
| Fused small steps (convolution, DeltaNet gates and norms, gated norm, expert silu, final combine) | 1,345 to 1,022 launches per token; no measurable speed change |
| Prompt attention as cuBLAS FP32 matrix products | 0.8 to 0.16 ms per token at 3k tokens |

Tried and not used: guessing the next layer's experts and fetching them ahead (`ADA_AHEAD`): the guess is right for 57
to 66% of experts and raises hits 4 points, but not the speed. Registering the memory-mapped model for direct copies:
CUDA does not support it on file mappings. The `nvidia-powerd` power boost: the GPU never drew more than 65 W, and
both decode (38 to 28 tok/s) and prompts got slower with it on, so tests run at 55 W.

Not done: tensor cores for the experts and dense prompt matrices (TF32 moved scores by up to 0.2; FP16 inputs
would be similar); 3-byte expert words for the 2-bit types (about 10% more slots, estimated 2 to 3% speed).

Exactness: the matrix-product attention adds in a different order from the one-token path. Each attention slice
matches the old kernels within 1e-5, but on some long prompts that rounding tips a near-tie in expert choice and
`check-prefill` then reports up to 0.2. `ADA_OLD_ATTN=1` restores the exact-match kernels.

## Round of 2026-12-12 (evening): decode kernels

Measured with `ADA_KPROF=1`, which times every kernel with CUDA events and labels matrix products by format and shape.

| Change | Effect |
|---|---|
| Next-layer router pass only when fetching ahead | 40 fewer matrix products per token |
| Mixers fused into two kernels; the down product split by stream (4 x 33 blocks) | 5 kernels to 2 per mixer; down 25 to 18 us |
| Dynamic shared memory sized to the matrix, 384 blocks | recurrent-layer input 2.11 to 1.43 ms; output matrix 2.30 to 2.09 ms |
| Router scores copied back on a side stream while the GPU computes the shared expert; shared expert fused | GPU busy while the CPU picks experts |
| BF16 matrices kept at 16 bits | 186 more expert slots, about 2% |
| Experts' gate and up in one kernel writing silu(gate) * up | one launch fewer per layer; the down product no longer recomputes the activation |

Result: decode 39 to 50.1 tok/s (story), 36 to 45.9 (code).

Measured and not worth building: CUDA graphs (a queued kernel costs 1.3 us on the GPU, about 1.2 ms per token in all);
block counts for the expert kernels (no effect).

Where it stands: the large matrices now run at 200 to 214 GB/s, close to the 216 GB/s measured limit. The CPU spends
0.56 ms per token choosing experts and otherwise waits for the GPU. One pass costs about 21 ms.

Vibed's own log shows about 186 passes for 256 tokens (70 drafts accepted), about 22.8 ms per pass: the same as ada.
Its lead comes from MTP drafting, so MTP is the step that can close the gap. It needs the MTP layer (its experts are
Q4_K, which the expert kernels do not read yet), a cheap pass over 2 to 4 tokens, and rolling back the recurrent
state when a draft is rejected.

## MTP: measured, not built (2026-12-12, night)

`ada pass-cost` times one pass over n tokens through the block path, and `ada mv-bench` one matrix of each format.

The multi-token matrix kernels were rewritten (inputs staged in shared memory, each weight decoded once, one kernel per
token count, up to 4 tokens a launch). A 2-token product now costs 1.1 to 1.4x a single one on most formats (output
matrix 1.14x), 1.9x on Q4_K, where nibble decoding is the limit. Before, the multi-token kernel was 2.7x slower than
the single one even for one token.

A whole 2-token pass is still 2.1 single tokens: the expert maths (about 10 ms of 30 ms of kernels for 2 tokens) and
the per-token mixers are paid per token, and the block path adds about 12 ms of synchronous copies and CPU work.
Even a dedicated multi-token path built from today's kernels would cost about 1.5 single tokens for 2. With Vibed's
acceptance (about 55% of drafts), one draft plus a 2-token check would then cost the same per token as plain
decoding, so MTP gains nothing until a 2-token pass costs about 1.1 to 1.2 single tokens.

## Experts chosen on the GPU (2026-12-13), built and kept switchable

`ADA_GPU_ROUTE=1` removes the CPU from every layer: a kernel picks the 8 experts and looks them up in a device table of
cached slots. Before each token the CPU sets aside 8 empty slots per layer; an uncached expert is copied from the
page-locked RAM copy into VRAM by GPU threads, repacked into a spare slot, and used from there, so it stays cached.
After the token the CPU only does the bookkeeping. The generated text is identical to the CPU-routed path.

It is not faster: 46.4 against 49.3 tok/s (story), 42.4 against 45.2 (code). The per-layer stop is gone (time outside
kernels falls from about 8 to 4 ms per token under the kernel timer), but uncached experts are then read by the GPU's
compute units over PCIe (about 5 ms per token on the code prompt, at 11 to 12 GB/s), while the CPU path hands the
same bytes to the copy engine. Either way misses are bound by PCIe: about 144 expert matrices (58 MB) per token at
an 85% hit rate.

So capacity matters: with 10% more slots the hit rate rises about 2 points and speed about 2.7%. Packing the 2-bit
expert types into 3 bytes per word would add about 11% capacity (IQ3_S, 55% of the expert tensors, already uses all
32 bits), so about 3%.

## Prompt processing, round 3 (2026-12-13)

| Change | Effect |
|---|---|
| Blocks of 2048 tokens (the cap was 1024) | expert fetch 1.14 to 0.72 ms per token |
| Experts on the tensor cores: a block decodes a 64-row strip once into FP16 and multiplies it against up to 64 tokens (WMMA, FP32 sums); `ADA_TC=0` for the FP32 path | expert maths 2.16 to 0.69 ms per token; 243 to 385 tok/s |
| The next layer's experts fetched on the copy engine while this layer computes (blocks of 256 tokens or more) | 385 to 464 tok/s |
| Per-layer embeddings for the whole block at once (two matrix products, batched norms and gate, a dilated convolution over the block); `ADA_PLE_ONE_BY_ONE=1` for the old path | about 5%; matches the one-token path to 3e-6 on the FP32 settings |

Accuracy, against llama.cpp on an 812-token prompt (`ada check-llama`, capture from `tools/refdump.cpp`): the KL
divergence of the next-token distribution is 0.136 for ada's exact FP32 path and 0.148 with tensor cores. The 0.136
itself is accumulated drift, not a defect: fed llama.cpp's input at every layer (`ada verify-model` on the same 812
tokens), every layer agrees within 3 to 8% (17% at worst for a few tokens' expert halves), 99.1% of expert choices
match (the rest near-ties), and the top five next tokens match in order. llama.cpp's CPU path rounds activations to
8 bits, so neither side is exact.

## Prompt processing, round 4 (2026-12-13)

Measured with `ADA_KPROF=1 ada check-prefill` (CUDA events around every kernel and cuBLAS call, plus CPU timers in the
expert hand-off) on a 2960-token prompt:

| Change | Effect |
|---|---|
| Dense matrices on the tensor cores: weights and inputs converted to FP16, `cublasGemmEx` with FP32 sums; `ADA_DENSE32=1` for FP32 | dense products 0.63 to about 0.25 ms per token; 511 to 676 tok/s |
| Sizes padded to multiples of 8 (the mixers' 260 rows and columns), else cuBLAS leaves the tensor cores out | 676 to 715 tok/s |
| Expert tensor-core kernels: 64-wide pieces of the shared dimension, the output tile over the input tiles, 3 blocks per SM | expert maths 0.37 to 0.31 ms per token |
| DeltaNet over a block: 4 state rows per warp, next token's inputs loaded during this one's sums (same order of addition, still exact) | 0.099 to 0.085 ms per token |
| Routing and grouping of large blocks on the GPU (`route_topk_b`, `group_b`): the CPU no longer waits for the router each layer; it keeps the layer's 256 experts in the cache and fetches the next layer's, at most one layer ahead of the GPU; `ADA_CPU_GROUP=1` for the old way | about 840 to 900 tok/s |

KL divergence against llama.cpp on the 812-token capture stays 0.08 to 0.15 (0.136 for the exact FP32 path), top five
in the same order. Splitting the mixers' long 8192 dimension over more blocks did not help and was taken out of use.

## Decode: cached experts first, uncached ones as they arrive (2026-12-13)

A kernel profile of decoding (`ADA_KPROF=1 ada run`) shows the GPU busy for about 16.4 of 22 ms per token. Leaving
out the uncached experts altogether (`ADA_DEBUG_SKIP_MISSES`, a timing experiment with wrong output) gives 53 instead
of 45.8 tok/s: the misses' PCIe transfers cost about 2.9 ms per token.

Now a layer's uncached expert matrices are copied in on a side stream (`Cache::get_layer_split`) while the main
stream computes the cached experts; the main stream then waits for the copies and computes only the missing ones
(`gun_*` / `downn_*`: the first n entries of the table), into a second sum that `combine_moe` adds. The first try ran
both launches over all 8 entries, repeating one with no weight, and the extra work ate the whole gain; with only the
entries needed it is 45.4 to 48.3 tok/s on the code prompt, with the same text. `ADA_NO_SPLIT=1` for the old way.

Experts on the CPU were measured too (`ada cpu-bench`, `src/cpu.rs`: AVX2 integer dot products straight from the IQ
blocks, exact to 1e-7 of an f64 sum over the same 8-bit input): 2.7 GB/s on one core, 11 GB/s on six P-cores, about
110 us per expert. That is no faster than PCIe (12.7 GB/s), so they are not used yet; splitting the misses between the
CPU and PCIe could save about 1 ms more per token.

## The per-layer embedding table is read from disk (2026-12-13)

`per_layer_token_embd` is 11 GB (IQ4_NL) and stays memory-mapped: there is no room for it beside the 12.1 GB of
experts in page-locked RAM. Each token reads 16 rows of it, hashed from its last few tokens, so mostly from the NVMe
drive: 1.7 to 3 ms per token, one row after another, with the kernel's 128 KiB read-ahead on every fault.

Now read-ahead is off for that tensor (`MADV_RANDOM`), the rows are read on separate threads, and in decoding the read
starts as soon as the token is known (`embed`), so it overlaps layer 0. The wait at layer 1 fell to about 50 us:
decode 48.3 to 51 tok/s on the code prompt. Prompt blocks read all their rows in parallel the same way.

## Experts in the file's own blocks: measured, not adopted (2026-12-13)

The packed slot layout spends 4.1 bits per weight; the file's IQ blocks average 2.9 (2.1 for IQ2_XXS), so keeping
experts as they are in the file would hold about 40% more of them in the same VRAM. `kernels/raw.cuh` reads the
blocks directly (lane j decodes weights 8j..8j+7 of each super-block from the bytes that hold them, codebooks in
shared memory); `ADA_RAW2=1 ada verify` checks all 40 layers (error at most 2.2e-7) and `ada profile` /
`ada bench` time them:

| | packed | file's blocks |
|---|---|---|
| expert bytes read per token (8 x 3 matrices x 40 layers) | 519 MB | 378 MB |
| time per token (`ada bench`) | 3.44 to 3.68 ms | 3.85 ms |
| gate, 8 experts, IQ2_XXS layer 0 | 19.7 us | 21.7 us |

The packed kernels run at the memory's speed (about 215 GB/s); the direct ones are bound by decoding (more loads and
bit work per 8 weights) at about 100 GB/s, so they are slower for every format, even where they read half the bytes.
With codebooks pre-converted to floats they were slower still (bank conflicts). The extra capacity would save about
0.65 ms of misses per token and the slower kernels would cost about 0.35 ms: not worth a second slot size in the
cache.

Also measured: the matrix-vector kernels now read their input from L1/L2 rather than copying it into shared memory
in every block (that copy was as large as the weights for 2048-row matrices), with loops unrolled by 4: decode
51.0 to 51.5 tok/s. Fetching guessed experts ahead (`ADA_AHEAD`) raises hits to 88 to 91.5% but lowers speed (the
unused fetches take PCIe time from the real misses).

## Round 5 (2026-12-13): copies and repacks overlapped; three ideas that did not pay

**Kept.** Expert transfers for prompts went through one staging buffer: copy 64 matrices, repack them, copy the next
64. The copy engine waited for every repack. Now the lanes used by prompts have two buffers and repack on their own
stream, so one buffer fills while the other is repacked (`ADA_SINGLE_BUFFER=1` for the old way). A block of about
760 tokens computes for about 22 ms per layer while its next layer's copies take about 20 ms, so the stall mattered:
866 tokens 359 to 428 tok/s, 1522 tokens 596 to 687; through the server 1.1k tokens about 860 to 964 tok/s.
`ada check-prefill` now also prints how many expert matrices were sent (about 25,600 of 30,720 per block).

**Measured, not kept:**

| Idea | Result |
|---|---|
| The CPU computes the lowest-weighted uncached expert when a layer misses two or more (`ADA_CPU_EXPERTS=6`) | 51.9 to 49.2 tok/s. An expert takes 310 us on the CPU in practice (110 us in `cpu-bench`): its blocks are not in the CPU's caches and PCIe is reading the same RAM. PCIe moves the same expert in about 95 us. |
| 16-byte weight loads in the mixer and shared-expert kernels | no change; loading the weights before the input is staged was slower (registers) |
| Protecting the most valuable cached experts while a prompt passes through (`ADA_PROTECT=1`) | no change: eviction already favours popular experts, about 5,000 hits per block either way |

Two tokens per pass (MTP) was recosted with today's numbers: a 2-token check plus the draft would cost about 27 ms
against 26.8 ms to break even at Vibed's acceptance rate, so it stays shelved.

## Round 6 (2026-12-13): power, prompt buffers, saved system prompts

**GPU power is not the limit.** With nvidia-powerd on (115 W allowed) and the clock capped at 1800, 2100, 2400 and
2700 MHz (`nvidia-smi -lgc`; the driver refuses `-pl` on this laptop): prompts 912, 920, 882 and 850 tok/s, decode
49.7, 51.6, 51.9 and 52.2 tok/s, at most 78 W drawn. Prompts are bound by PCIe and decode by memory bandwidth, so the
55 W figures stand.

**Prompt buffers sized to the prompt.** They borrow expert-cache slots; they were always sized for 2048 tokens
(about 1.1 GB). Now they are sized to the first block, rounded up to 256 (`ADA_FULL_BUFFERS=1` for the old way):
about 4% fewer expert transfers, prompts 1 to 4% faster, more for short ones.

**The state after a system prompt is saved.** A request that starts a new conversation restores it when the system
prompt is the same (DeltaNet states and histories, attention keys and values so far, per-layer embedding history:
about 65 MB plus 40 KB per token, kept in host memory). `bench/snapshot_test.py` with a 1500-token system prompt and
40 tokens of reply: later conversations 2.8 to 1.1 s. The first one costs about 1.3 s more (its prompt is read in
two pieces). Replies can differ in wording from a single-piece read (FP16 rounding), as with any block size.
`ADA_NO_SNAPSHOT=1` turns it off.

Short follow-ups one token at a time instead of as a block (`ADA_STEP_BELOW`, `bench/followup_test.py`): no gain;
a block of 20 to 60 tokens takes 250 to 350 ms to the first token, and stepping was slower beyond 4 tokens.

## nvdriver and clock unlocks (2026-12-13)

[nvdriver](https://github.com/nvdriver/nvdriver) (a clean-room Rust replacement for NVIDIA's kernel driver; PR #341 is
its RTX 4060 Laptop milestone) offers, for RTX 40 cards: memory and core clock offsets, `disable_cuda_p2`, and a
full-rate FP32-accumulate tensor unlock. Its own RTX 4070 Laptop field report found the tensor unlock refused on
laptop silicon (hardware-protected registers), no measurable gain from `disable_cuda_p2`, about 184 MiB less usable
VRAM, and slightly faster kernel launches; it targets the 580 userspace (this machine runs 620.85.02).

The clock offsets need no new driver: the stock 620.85.02 driver exposes them through NVML (memory -2000 to +6000
MHz, core -1000 to +1000). Measured with greedy decoding (text identical at every step, no Xid, at most 74 C):

| Memory offset | 55 W cap: decode | with nvidia-powerd: decode, 1.5k prompt |
|---|---|---|
| 0 | 51.7 tok/s | 53.1 tok/s, 640 tok/s |
| +1000 MHz (8501) | 52.6 | |
| +1500 MHz (8751) | 52.9 | |
| +2000 MHz (9001) | 53.1 | 52.8 tok/s, 620 tok/s |

At most 2.7%, and nothing once nvidia-powerd is running: decode is not bound by memory bandwidth alone here. The
offset was set back to 0. Replacing the kernel driver would cost VRAM (fewer cached experts) for launch latency
worth about 1%, so it was not installed.

## Long contexts: FP16 cache and Qwen4's block selection (QSA) (2026-12-13)

The context was 4096 tokens with an FP32 key/value cache (40 KB per token). Now:

- **The cache is FP16** (20 KB per token) and sized by `ADA_CONTEXT` (default 32768: 655 MB). Prompt blocks expand
  the cache up to their end to f32 for the matrix products; decoding reads FP16 directly (`attn_scores_h`,
  `attn_apply_h`). Prompt buffers reach only to the prompt's end, not the whole context.
- **QSA** (`kernels/qsa.cuh`), as llama.cpp's qwen4exp runs it: every 4 tokens form a block whose indexer key is the
  mean of their raw keys (`indexer.k_proj`), RMS-normed and rotated to the block's first position. A query scores
  the blocks it can see with a 4-head indexer (sum of relu(q_h . k) / sqrt(128)), keeps the best 512 (2048 tokens)
  plus its own unfinished block, and attends to those only. Up to 2051 tokens that is every token, as before.
  Decoding gathers the kept cells (`qsa_select` is a radix select, ties to the lower block; `qsa_cells` lists them);
  prompt blocks score every block with one matrix product per 256 queries and mask the attention scores
  (`qsa_mask`). `ADA_NO_QSA=1` attends to every token.

Checked against llama.cpp on a 2940-token prompt (`tools/refdump.cpp` with `REF_ONLY_OUTPUT=1 REF_QSA=1`, CPU), at
the last token of all 10 attention layers: block scores correlate 0.975 to 0.9997 with llama.cpp's, and 489 to 509
of the 512 kept blocks are the same (509 in layer 3; the rest are near-ties that grow with depth, as every layer's
small differences do). KL of the next-token distribution 0.07, top token the same.

Exactness between the one-token and block paths is now about 1e-2 instead of 3e-6: a key computed slightly
differently by the two paths can round to a different FP16 value, and decoding adds its cached and uncached
experts in two sums (which experts miss depends on the cache). Both are below the tensor-core rounding.

Snapshots after a system prompt include the FP16 keys and values and the QSA state. They are now taken only when
the first message is a system message: after a lone user message, the reply header read apart cost about 0.15 s
per request (1.1k-token prompts 833 to 960 tok/s once fixed).

Cost: the 32k cache leaves about 950 fewer expert matrices cached; decode 48 to 55 tok/s against 50 to 55.6.
`ADA_CONTEXT=8192` gives most of that back for short chats.

## Pictures, the model's own chat template, and a place on the homelab (2026-12-13)

**Pictures** (`src/vision.rs`, `kernels/vision.cuh`), with the mmproj file named by `ADA_MMPROJ`
(`/srv/models/qwen4-35b-a3b/mmproj-F16.gguf`, projector `qwen3vl_merger`), as llama.cpp's mtmd runs it:

- the image is resized (bicubic) to multiples of 32 pixels, between 8 and `ADA_IMAGE_TOKENS` (default 1024) tokens;
  16 x 16 patches in 2 x 2 groups; the patch embedding (two temporal kernels, added for a still image) plus a learned
  48 x 48 position table resized bilinearly; 27 ViT layers of width 1152 (LayerNorm, attention with 2-D rotary
  positions on rows and columns, GELU feed-forward); a final LayerNorm; each 2 x 2 group becomes one 2048-wide token
  (GELU(mm.0), mm.2).
- The weights (0.8 GB FP16) stay mapped in host memory and each layer's are copied to the GPU as it runs, so pictures
  take no VRAM from the expert cache except while one is encoded (its buffers are lent by the cache).
- In the language model, picture tokens sit between `<|vision_start|>` and `<|vision_end|>`, carry the image token id
  for the per-layer embeddings, and have M-RoPE positions (t = start, h = start + row, w = start + column, Qwen4's
  interleaved sections 11/11/10); text after a picture continues at start + max(rows, columns). The prompt path rotates
  every token to its own (t, h, w) (`rope_mb`), and QSA's block keys to their first member's.
- The server reads OpenAI `image_url` parts (base64 data URLs) and Anthropic `image` parts; `ada run ... --image FILE`.

llama.cpp's test picture (`tools/mtmd/test-1.jpeg`, 640 x 488 -> 300 tokens, encoded in 0.65 s): ada and
llama-server (same model and mmproj, greedy, thinking off) both read the New York Times of Monday, July 21, 1969,
"Men Walk on Moon", an astronaut on the lunar surface, rocks collected and a flag planted; the wording parts after the
first sentence. Both prompts are 332 tokens.

**Chat template.** ada used Qwen3's (`<think>

</think>

` after the reply header). The model's own
(`tokenizer.chat_template`) with thinking off opens with a system line, "Reasoning effort is set to off.", and closes
the think block with no newlines: `<|im_start|>assistant
<think></think>`. ada now writes that, so its prompts are
token for token what llama.cpp's jinja template gives. The system-prompt snapshot is taken at the first user turn.

**On the homelab** (private repo `inference-monitor-homelab`): `ada.service` serves on 127.0.0.1:8095 with
`ADA_MMPROJ` set; `homelab-engine ada` stops llama.cpp and Vibed Strata and starts ada behind the same gate (:8096)
and Open WebUI (:8092); the model popup has "Qwen4 GSQ-RCO IQ3_XXS · ada". Switching takes about 11 s. ada's
`/health` answers `"service": "ada"`; the dashboard does not read ada's speeds yet (that needs an adapter in the
public inference-monitor).

## 128k and 256k contexts, and prompts past 1,400 tok/s (2026-12-12)

`bench/ctx_bench.py` sends the same needle-in-a-haystack request that Vibed Strata was measured with on this laptop
(five locker codes at 5/25/50/75/95% depth of `~/bench/obl/corpus`, greedy, streamed); `/v1/messages/count_tokens`
sizes the prompt. `bench/quick.sh` (two ~16k prompts and a 300-token story) and `bench/kprof.sh` (kernel times of a
prompt, `ADA_KPROF_PROMPT=1`, with the CPU's waits) are the short loop used below.

| Step | Prompt tok/s | Where |
|---|---|---|
| Start: 64k prompt | 140.6 | dense cuBLAS attention over the whole cache, masked to QSA's picks |
| QSA prompt attention on the tensor cores (`kernels/qsa_attn.cuh`) | 994.9 at 64k | one warp per (query, key head): S^T = K Q^T with the 8 heads of a group as the mma's n; P^T to the B layout with `movmatrix`; only the query's 2051 cells are read, straight from the FP16 cache |
| Weights decoded straight to FP16 for cuBLAS | 994 -> 1,022 (16k) | no f32 copy and no conversion pass |
| DeltaNet: a state row per pair of threads, next 8 tokens' inputs copied ahead (`cp.async`) | 1,022 -> 1,080 | the step was bound by DRAM latency, not arithmetic: 100 -> 35 us per token |
| Pipelined expert kernels (`tc2_*`): gate and up in one kernel, FP16 inputs converted once per layer, next slice copied while this one is decoded and multiplied, silu(g) * u handed over in FP16 | 1,080 -> 1,200 | expert kernels 290 -> 196 us per token |
| Mixers: the norm writes the FP16 inputs of the down product and its scales; inputs of q/k/v/indexer converted once | 1,200 -> 1,235 | |
| Per-layer embeddings read from the file a block ahead, sent from page-locked memory | 1,235 -> 1,300 | the synchronous copy drained the GPU's queue every block |
| Embeddings and positions sent asynchronously, no wait between blocks | 1,300 -> 1,310 | |
| 4096-token blocks whenever the expert cache can lend their buffers (it keeps 2048 slots, two layers' worth, instead of half) | 1,310 -> **1,407 to 1,420** | each expert's weights are decoded for twice the tokens |

Long contexts: 129k-token prompt **1,404 tok/s** (was 974 with 2048 blocks, 140-ish before QSA attention), 248k
**1,310 tok/s** (was 908).

**The cache in two tiers** (`kernels/kv.cuh`). Past `ADA_WINDOW` (default 32768) the GPU keeps only the last 32k
positions in FP16 (a ring, the same 655 MB as before); every position also goes to page-locked RAM in 8 bits (q8_0
rows, 1.4 GB at 128k, 2.9 GB at 256k). Decoding gathers the 2051 cells a token attends to: recent ones from the ring,
old ones from a direct-mapped GPU cache of old blocks (2048 per layer, 160 MB, `ADA_FAR`; consecutive tokens keep many
of the same blocks) or over PCIe. A prompt block stages each layer's history in FP16 before its attention. Without the
tiers a 128k cache took 2.6 GB of VRAM and halved the expert cache (decode 34 tok/s). Checked against llama.cpp with
the window forced down to 2560 so that the 2940-token capture reads 8-bit history: KL 0.074 / 0.064 against 0.076 /
0.062 without.

**Decoding at long contexts**: one split-K attention kernel (`attn_decode`, 1.0 -> 0.3 ms per token), FP16 indexer
keys, the block selection in 3 radix passes with loads issued ahead and warp-wide ranks (1.3 -> 0.4 ms), and the
expert cache refilled after a long prompt with what it held before (5,868 matrices in 186 ms): 128k decode
34 -> 48.9 tok/s.

**Measured, not kept**: the CPU computing uncached experts at 128k (decode 47.4 -> 40.1); FP16 sums in cuBLAS
(`ADA_HGEMM16=1`, +3%, KL moved both ways); a smaller GPU window (8k: +1% decode); weights loaded before the mixers'
norm (slower, registers).

**Decode is where it was (48 to 56 tok/s).** Its kernels read about 2.3 GB of weights per token, about 11 ms at the
216 GB/s this GPU reaches; a token takes 18 to 20 ms (17 ms in kernels, the rest waiting for the router and for
experts over PCIe). 100 tok/s needs more than one token per pass: MTP drafts plus a multi-token pass that costs about
1.2 single tokens (today's estimate is 1.5).

## Prompts to 1,550 tok/s (2026-12-12, later)

| Step | Prompt tok/s (19k / 14k) |
|---|---|
| Start of the round | 1,407 to 1,420 |
| Shared expert and router reuse the FP16 inputs already converted | 1,430 |
| Blocks up to 8192 tokens: the experts' gate/up outputs and the mixers' normed copy now share the `parts` buffer (never live together), so 8192-token buffers fit | 1,474 to 1,480 |
| A block's per-layer embeddings start being read before its layer 0 (the first block had none read ahead) | 1,436 to 1,506 |
| Expert kernels with 128-row tiles (`tc4_*`): each staged input serves twice the rows; the down product was moving 4.5x more input than weight bytes | **1,523 to 1,566** |

Long contexts: 66k 1,583, 105k 1,551, 129k needle test **1,538**, 248k **1,423** tok/s.

**A latent cache bug, found by the larger blocks**: when `prefetch` ran out of free slots part way, it returned
without sending the experts it had already given slots, which the cache then counted as held; the expert kernels read
whatever the slot last held, and an IQ2_XXS codebook index past its 256 entries faulted. Only a squeezed cache (128k
context with 7k-token blocks) hit it. Now it stops taking slots and still sends what it took. `ADA_SYNC_DEBUG=1` waits
for every kernel and cuBLAS call and names the one that fails; the server logs a request's original error.

**Measured, not kept**: 128-token jobs (`ADA_TOK128`, fewer blocks in flight: slower); `CU_CTX_SCHED_SPIN` (`ADA_SPIN`,
no change; the context already spins). Skipping uncached experts entirely (a test, wrong output) gives only 2 to 6% more
decode: misses are not most of decode's waiting.

The expert profile used to warm the cache is now merged with the saved one (less an eighth) instead of overwritten, so
a short session no longer leaves the next start with a thin warm-up.

## Decode: where the 19 ms go, and what did not help (2026-12-12, night)

Kernel time per token (300-token story, `ADA_KPROF=1`): 16.8 of 19.7 ms. Measured bandwidth of the dense products:
output head 2.10 ms (199 GB/s, at the limit); the DeltaNet input matrices (12288 x 2048) 2.68 ms (155 to 187 GB/s);
output projections (2048 x 4096) 1.42 ms (136 to 154); mixers 2.63 ms (131 / 162); shared expert down (Q8 2048 x 512)
0.51 ms (92); router (FP32) 0.51 ms (165); DeltaNet gates (BF16 64 x 2048) 0.16 ms (49). Everything at 200 GB/s would
save about 2 ms (11%).

| Tried | Result |
|---|---|
| 16-byte weight loads in the one-token kernels (`ADA_MV_V=1`) | 52.7 -> 45 tok/s: each lane then reads 32 consecutive inputs, so one input load touches 32 cache lines instead of 8 |
| The next layer's first matrices pulled into L2 on a side stream while the CPU picks this layer's experts (`ADA_L2=MB`, hints or loads) | -2 to -5%: the extra reads slow the expert kernels more than they save |
| Skipping uncached experts entirely (test only) | +2 to 6%: misses are not most of the waiting |

`ada mv-bench` shows why the products sit below the memory limit: a matrix that fits in L2 still only reaches about
208 GB/s, so decoding the weights (int-to-float conversions, codebook lookups) is close to the arithmetic limit too, and
a 2-token product costs 1.3 to 1.8x a single one. That is also what keeps MTP from paying: its check of 2 tokens has to
cost about 1.2 single tokens. The way there is llama.cpp's: the input quantised to 8 bits per 32 values and the weights
multiplied with `dp4a` (4 products per instruction), which cuts the arithmetic per weight several times, for one token
and more so for several.

## MTP drafting (2026-12-12, night): working, not yet faster

`ADA_MTP=1` loads the model's draft layer (blk.40: `nextn.eh_proj`, `enorm`, `hnorm`, its own attention with QSA and
cache, 256 Q4_K experts held as stacked matrices read a stretch of rows at a time, `nextn.hc_head_*`; about 0.5 GB of
VRAM), as llama.cpp's `graph_mtp` runs it (`src/engine/mtp.rs`). Each step drafts the token after the one just chosen,
runs the main model on both in one pass, and keeps the draft when the main model's own choice is the same, so the text
is what plain decoding gives. Rejection restores the DeltaNet states saved after the first token (`delta_rows_b` writes
them); everything else is indexed by position. Prompt blocks also fill the draft layer's cache (its keys depend only on
its attention input, so its experts are skipped there). `ADA_MTP_FILE` loads the layer from a standalone GGUF; the
GSQ file's blk.40 is byte-identical to unsloth's updated `mtp-Qwen4-35B-A3B-Q4_K.gguf` (Qwen's MTP update of
2026-12-07), so this model already has the new weights.

The draft is kept 67 to 76% of the time (greedy; 1.5 to 1.9 tokens per step). Small checks got their own paths: each
token's experts on decoding's kernels, the two tokens' experts as a union with each expert read once (`gu2_*`,
`down2_*`), decoding's fused mixers for up to 4 tokens (`mix_down_n`, `mix_up_n`), the router's scores read back while
the shared expert computes, and prompt buffers for 4 tokens lent once per reply. Result: 34 -> 39 to 50 tok/s, against
49 to 56 plain; a check of 2 tokens costs about 29 ms (1.65 single tokens), the draft 3.5 ms.

The next iteration tested whether accepting longer chains could amortize verification.

### Chained drafts (later the same night)

Up to 3 chained drafts (each from the draft layer's own output residual), checked with the token in one pass of up to
4 tokens: 1.92 / 2.74 / 3.33 tokens a step with 1 / 2 / 3 drafts (code prompt), as unsloth reports for the updated
weights. The DeltaNet states are saved after every token of a check and the position-indexed rings (DeltaNet
convolution 8 slots, per-layer embeddings 16, QSA raw keys 8) are twice what is needed, so a check can go back any
number of positions. The 4 tokens' experts run as a union (`gu4_*`, `down4_*`), and the number of drafts follows how
often recent drafts were kept. Served as a second model, `qwen4-ada-mtp`.

It is still slower: 36 to 45 tok/s against 50 to 53 for plain decoding with the layer loaded (53 to 57 without). A
4-token check looks up about 3,800 expert matrices and 15 to 29% are not on the GPU: 585 to 1,112 copies over PCIe
(30 to 45 ms) per step. The tokens of a check mostly choose different experts, rejected drafts' experts are copied for
nothing, and the layer, its states and buffers take about 0.7 GB of the expert cache. Dropping trailing drafts whose
experts would miss (`ADA_MTP_MISS`) was slower still (26 to 42 tok/s). On this GPU, where about a quarter of the
experts fit, MTP trades memory bandwidth for PCIe traffic; it would pay with a cache that holds most experts.

## A GPU crash worth knowing about

On 2026-12-11 the GPU dropped off the PCIe bus (Xid 79) during a 3,000-token prompt, with `nvidia-powerd` allowing
115 W, and needed a reboot. The same prompts then ran cleanly several times at the 55 W limit. The cause is not
established.

## Current experiments

Chained MTP, expert grouping, overlapped fetching, QSA and two-tier KV caching are implemented.
The [performance report](docs/performance-analysis.md) lists opt-in flags and reproducible commands.
The server handles stop strings in streamed and ordinary requests. Explicitly opt into tiered MTP
with `ADA_TIERED_MTP=1 ADA_MTP=1` and the `qwen4-ada-mtp` model. Short checks reuse the decode
attention path and back up overwritten ring slots. This mode is experimental and slower on the tested prompts.

## Build

```sh
sh tools/extract_decoders.sh   # copies ggml's decoders and tables from a llama.cpp checkout (GGML_SRC)
cargo build --locked --release # needs nvcc, g++ and libggml-base (GGML_LIB)
```
