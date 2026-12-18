<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/banner-dark.svg">
  <img alt="ada-rust-8g: a 35B mixture-of-experts LLM on an 8 GB laptop GPU" src="docs/img/banner-light.svg" width="100%">
</picture>

![Rust](https://img.shields.io/badge/Rust-engine-b7410e?logo=rust&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-kernels-76b900?logo=nvidia&logoColor=white)
![VRAM](https://img.shields.io/badge/VRAM-8%20GB-257de0)
![Model](https://img.shields.io/badge/Qwen4--35B--A3B-GGUF-f47230)
![Context](https://img.shields.io/badge/context-256K-00b894)
![License](https://img.shields.io/badge/license-MIT-6a4ce2)

</div>

| | Qwen4-35B-A3B UD-IQ4_XS on an RTX 4060 Laptop (8 GB, 55 W) |
|---|---|
| **Model file** | 32 GB, four times the GPU's memory |
| **Decode** | **59 – 68 tok/s** (MTP speculative decoding, greedy) |
| **Prefill** | **~1,600 tok/s** on a 15K-token prompt |
| **Long context** | 128K: 1,587 tok/s prefill, 5/5 needles · 256K: 1,430 tok/s, 5/5 needles |
| **Quality** | Replies token-identical to plain decoding |

## Why it fits in 8 GB

- **Three memory tiers.** Dense weights and the hottest experts live in VRAM, all 17.4 GB of experts stay pinned in RAM, and the 11.5 GB per-layer embedding table is read from NVMe on demand.
- **Hybrid CPU + GPU expert checks.** While the GPU verifies drafted tokens, experts it doesn't hold are computed on the CPU (AVX2) straight from pinned RAM. RAM bandwidth and PCIe work at the same time.
- **Experts pinned by usage.** Experts are profiled and pinned by how often they're used, read with direct I/O, and loaded into a warm cache at start: 120K prompts went from 41.6 to 3 GiB of SSD reads.
- **Two-tier KV cache + block selection.** The last 32K positions are kept in FP16 on the GPU, older ones in 8 bits in RAM, and the model's own block indexer (QSA) picks which old blocks to attend to, so 256K context fits.
- **Native quant kernels.** IQ4_XS, Q4_K/Q5_K/Q6_K, IQ2/IQ3 and Q4_0 are read in the file's own block format, with no conversion step and tensor-core prefill.
- **The engine is its own.** It has its own GGUF reader, tokenizer, DeltaNet/attention kernels, MTP drafter and OpenAI-compatible server.

## ada-rust-8g vs Vibed Strata vs llama.cpp

Same laptop, same prompts, 55 W GPU cap. Each engine runs its own MTP speculative decoding. llama.cpp uses a tuned `llama-server` setup: experts on the CPU (`--n-cpu-moe 40`), flash attention, q8 KV cache.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/decode-dark.svg">
  <img alt="Decode tok/s: ada-rust-8g vs Vibed Strata vs llama.cpp on three Qwen4 models" src="docs/img/decode-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/prefill-dark.svg">
  <img alt="Prefill tok/s: ada-rust-8g vs Vibed Strata vs llama.cpp" src="docs/img/prefill-light.svg">
</picture>

| Stage | Model | ada-rust-8g | Vibed Strata | llama.cpp |
|---|---|---:|---:|---:|
| Decode, 3 prompts | UD-IQ4_XS | **59.7 / 67.5 / 68.6** | – | 25.0 / 32.4 / 36.1 |
| Decode, 3 prompts | UD-Q4_K_XL | **48.4 / 55.1 / 57.6** | 43.0 / 48.2 / 53.0 | 24.1 / 29.2 / 36.2 |
| Decode, 3 prompts | Unbound IQ4_XS | **56.6 / 69.5 / 64.7** | 49.1 / 61.1 / 61.4 | 25.1 / 25.9 / 28.8 |
| Prefill, 15K | UD-IQ4_XS | **1,607** | – | 361 |
| Prefill, 15K | UD-Q4_K_XL | **1,379** | 563 | 303 |
| Prefill, 15K | Unbound IQ4_XS | **1,573** | 1,209 | 391 |
| Prefill, 64K | UD-Q4_K_XL | **1,369** | 188 | – |
| Prefill, 128K | UD-Q4_K_XL | **1,349** | 163 | – |
| 5 needles at 64K / 128K | UD-Q4_K_XL | 5/5 · 5/5 | 5/5 · 5/5 | – |
| SSD read for 128K | UD-Q4_K_XL | **108 GiB** | 152 GiB | – |

– = not measured. A 128K-token prompt on Q4_K_XL takes ada **~1.5 minutes** and Vibed **~13 minutes**.

## Long context (UD-IQ4_XS)

| Context | Prompt tokens | Prefill tok/s | Decode tok/s | Needles found | SSD read |
|---:|---:|---:|---:|:---:|---:|
| 64K | 64,064 | 1,676 | 37.9 | 5/5 | 1 GiB |
| 128K | 126,289 | 1,587 | 37.6 | 5/5 | 3 GiB |
| 256K | 248,842 | 1,430 | 35.1 | 5/5 | 61 GiB |

## One week of work

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/progress-prefill-dark.svg">
  <img alt="Prefill over the project: 47 to 1,616 tok/s" src="docs/img/progress-prefill-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/progress-decode-dark.svg">
  <img alt="Decode over the project: 34 to 63 tok/s" src="docs/img/progress-decode-light.svg">
</picture>

## Same output, not just fast

- **Greedy replies are word-for-word identical** to plain decoding across builds (8/8 test prompts on IQ4_XS and Q4_K_XL).
- **Drafts are proposals only:** the main model checks every token, so MTP changes speed, never text.
- **Long-context runs are deterministic:** five-needle retrieval is 5/5 and byte-identical at 20K–120K.
- **Quant decoders match ggml bit for bit** (`ada check-quant`), and the CPU expert kernels match an f64 reference to about 3e-7.

## Test machine

| Part | Spec |
|---|---|
| GPU | RTX 4060 Laptop, **8 GB**, capped at 55 W |
| CPU | i7-13650HX (AVX2), 13 threads for CPU experts |
| RAM | 24 GB DDR5 |
| Disk | NVMe SSD (expert overflow, embedding table) |

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/jrush-vj/ada-rust-8g/main/install.sh | bash
```

The installer checks the driver, GPU, AVX2, CUDA and Rust (it installs Rust for your user if it's missing), builds ada for *your* GPU, and puts `ada` in `~/.local/bin`. Add `--service /path/to/model.gguf` to also run it as a systemd user service.

| Needs | |
|---|---|
| OS | Linux x86_64 |
| GPU | NVIDIA, compute 8.0+ (RTX 30 series or newer), 8 GB VRAM recommended |
| CPU | AVX2 |
| RAM | 24 GB recommended for Qwen4-35B-A3B IQ4_XS (less works, with experts streaming from disk) |
| Software | NVIDIA driver, CUDA toolkit (`nvcc`) |

## Run

```sh
ada doctor Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf          # what ada found on this machine and will use
ada serve  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 127.0.0.1:8095
```

Any OpenAI-compatible client works against `http://127.0.0.1:8095/v1` (model `qwen4-ada-mtp`, or `qwen4-ada` for plain decoding).

No tuning needed. The expert cache sizes itself to free VRAM, experts are pinned in RAM up to what's available, and CPU expert workers use the cores present. For long prompts, set `ADA_CONTEXT=131072` (or `262144`).

## Credits

- IQ block decoders and codebooks (`kernels/ggml-common.h`, `kernels/iq_decode.cuh`) come from **ggml** (MIT, © the ggml authors).
- The hybrid expert dispatch follows **Strata**'s `expert_pool_dispatch_multi` (MIT).
- The model graph follows llama.cpp's `qwen4exp` implementation.

## License

[MIT](LICENSE)
