# ada: an inference engine for RTX 40 laptops

Target: Qwen4-35B-A3B (GSQ IQ3_XXS) on an i7-13650HX + RTX 4060 Laptop 8 GB + 24 GB DDR5, with higher prefill
and decode speed than Vibed Strata.

**Status: it runs Qwen4 and serves an OpenAI-style API, but it is not yet faster than Vibed Strata.**
The host is Rust; GPU kernels are CUDA.

## Speed against Vibed Strata (same laptop, same model file, 2026-12-11)

| Through the server | ada | Vibed Strata |
|---|---|---|
| Decode | 29 to 33 tok/s | 60 to 62 tok/s |
| Prompt, 1.1k tokens | 185 tok/s | 770 to 1360 tok/s |
| Prompt, 3.2k tokens | 171 tok/s | |

The ada figures were taken with the GPU capped at 55 W (`nvidia-powerd` stopped). Vibed uses MTP speculative
decoding and much larger prompt blocks (4096).

## Use

```sh
ada run MODEL.gguf "Explain why the sky is blue." -n 200
ada serve MODEL.gguf 127.0.0.1:8096        # /v1/chat/completions, streamed or not
```

Environment: `ADA_CACHE_MB` fixes the expert cache size (default: free VRAM), `ADA_BLOCK` the prompt block (default
512), `ADA_PROFILE=1` prints time per part.

Limits: text only; context 4096; beyond 2048 positions attention reads every token where llama.cpp selects blocks;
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

## Where a token's time goes (decode, `ADA_PROFILE=1`)

| Part | ms |
|---|---|
| Expert cache misses (about 8% of lookups in a long reply) | about 6 to 9 |
| 30 DeltaNet layers | 7 |
| Hyper-connection mixers | 4 |
| Expert maths | 3 |
| Output matrix | 2.5 |
| Attention, router, per-layer embeddings, rest | 6 |

Dense weights are held as bytes plus scales (about 2.2 GB read per token), which is a floor of about 10 ms at
216 GB/s. Keeping K-quants in 4 and 5 bits would lower both that and the VRAM they take from the expert cache.

## Goose

`goose/` holds the same 8-bit matrix-vector kernel in Goose and in Rust (single P-core):

| | us |
|---|---|
| Rust, AVX2 intrinsics | 24 |
| Goose, clang | 76 |
| Goose, gcc | 90 |
| Rust, safe loops | 277 |

Goose has no intrinsics, its exported functions may only be called from one thread, and its own threads share no
memory, so it is not used on a hot path.

## A GPU crash worth knowing about

On 2026-12-11 the GPU dropped off the PCIe bus (Xid 79) during a 3,000-token prompt, with `nvidia-powerd` allowing
115 W, and needed a reboot. The same prompts then ran cleanly several times at the 55 W limit. The cause is not
established.

## Still to build, in order of payoff

1. Prompt blocks: group experts by token so each is decoded once per block, and overlap fetching with computing.
   Fetching experts over PCIe is the largest cost.
2. 4/5-bit dense kernels: less memory traffic in decode, more room for experts.
3. MTP speculative decoding.
4. The compressed-attention block selection, and a longer context.

## Build

```sh
sh tools/extract_decoders.sh   # copies ggml's decoders and tables from a llama.cpp checkout (GGML_SRC)
cargo build --release          # needs nvcc, g++ and libggml-base (GGML_LIB)
```
