# ada: an inference engine for RTX 40 laptops

Target: Qwen4-35B-A3B (GSQ IQ3_XXS) on an i7-13650HX + RTX 4060 Laptop 8 GB + 24 GB DDR5, with higher prefill
and decode speed than Vibed Strata.

**Status: early. It does not generate text yet.** What works: reading every Qwen GGUF here, the tokenizer, fast
loading into VRAM, and the whole mixture-of-experts block of Qwen4. The host is Rust; GPU kernels are CUDA.

## Verified

| Piece | How | Result |
|---|---|---|
| GGUF reader | Qwen3.5-9B and three Qwen4 quants, split files included | 912 tensors opened in 12 ms |
| 15 tensor formats, decoded in Rust | `ada check-quant` | bit-identical to ggml |
| Tokenizer (qwen35 / qwen4) | `tools/check_tokenizer.sh`, 44,724 tokens | identical to llama.cpp |
| Disk to VRAM, cold cache | `ada load`, 5.4 GB | 4.4 GB/s (memory map: 2.9 to 3.4; drive limit 4.6) |
| MoE block: router, 8 experts, shared expert | `ada verify-moe`, inputs captured from llama.cpp, layers 0, 3, 20, 39 | same experts in 584/584 slots; 2e-7 from exact float; 1 to 3% from llama.cpp, which rounds its input to 8 bits |

## The bar (Vibed Strata, `bench/baseline.py`, 2026-12-11)

| prompt tokens | prefill tok/s | decode tok/s |
|---|---|---|
| 1.1k | 200 to 900 | 56 to 63 |
| 8.6k | 1100 to 1360 | 60 to 72 |
| 34k | 1370 to 1420 | 57 to 60 |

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

## Open problems

- The packed layout is 37% bigger. That costs VRAM cache hits and PCIe time. IQ2 words use 22 of 32 bits;
  a 3-byte form, or repacking on the GPU as experts arrive, would recover it.
- The bench has every expert already in VRAM. A real run needs an expert cache fed over PCIe.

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

## Still to build, in order

1. Expert VRAM cache with PCIe streaming (every expert will not fit).
2. Hyper-connections and per-layer embeddings.
3. The 30 gated DeltaNet layers.
4. The 10 compressed full-attention layers.
5. Sampler and server API.
6. Prefill paths (batched matrix-matrix kernels), then MTP speculative decoding.

Only after step 5 can speeds be compared with Vibed. Each block is checked against llama.cpp the same way
(`tools/refdump.cpp` captures its intermediate tensors).

## Build

```sh
sh tools/extract_decoders.sh   # copies ggml's decoders and tables from a llama.cpp checkout (GGML_SRC)
cargo build --release          # needs nvcc, g++ and libggml-base (GGML_LIB)
```
