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

Run **Qwen4-35B-A3B** on an 8 GB NVIDIA GPU with Rust and CUDA. Open the original GGUF directly. For a split download, keep all shards together and pass the first file to Ada.

[Install](#install) · [Run](#run) · [Model compatibility](#model-compatibility)

## Model compatibility

These four Qwen4 models ran directly from their published GGUF shards. Ada reads native expert blocks where supported and repacks some low-bit experts in GPU memory at runtime. You don't need a conversion tool or a second copy of the model.

| Tested GGUF | File to open |
|---|---|
| UD-IQ4_XS | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` |
| UD-Q4_K_XL | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` |
| Unbound IQ4_XS | `Qwen4-35B-A3B-Unbound-IQ4_XS-00001-of-00002.gguf` |
| GSQ RCO | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |

Ada targets the `qwen4exp` architecture. Models with per-layer embedding (PLE) layers require `per_layer_token_embd.weight`. The Fable 5 Coding Distilled Q4_K_M file we checked lacked that tensor. Ada now reports the missing table at load time. If you see that error, obtain a complete export from the model publisher.

## P40 benchmark results

Measured on an RTX 4060 Laptop GPU with 8 GB VRAM and a 55 W cap, an i7-13650HX and 24 GB of system RAM.

### Retrieval over 120,137 input tokens

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/retrieval-dark.svg">
  <img alt="P33 versus P40 auto. Median decode rose from 47.5 to 59.1 tokens/s." src="docs/img/retrieval-light.svg" width="100%">
</picture>

On UD-IQ4_XS, automatic prompt drafting improved median decode by **24.4%**. The model returned the same 83-token answer and found all five hidden values in every run. The shorter decode saved about 0.34 seconds. Most of this request was spent reading the input.

| Build | Prefill tok/s | Decode tok/s | First token | Decode range |
|---|---:|---:|---:|---:|
| P33 control | 1,539.4 | 47.5 | 78.0 s | 47.1–48.4 |
| P40 auto | 1,543.6 | 59.1 | 77.8 s | 57.7–59.4 |

Five pairs ran in alternating order on fresh servers with a frozen expert profile, greedy decoding, a 131,072-token context and a 160-token reply limit. Prefill here divides input tokens by time to first token. Streaming decode excludes the first token. The result applies to answers that reuse spans of the input.

On a separate 60,053-token coding prompt, P40 generated 545 tokens at **59.0 and 60.7 tok/s** with adaptive draft depth. Both solutions passed the arithmetic evaluator tests.

### Coding across four original GGUFs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/coding-dark.svg">
  <img alt="IQ4_XS 64.1 tok/s and 95 passes, Unbound 63.0 and 95, XL 52.1 and 94, GSQ 50.3 and 91." src="docs/img/coding-light.svg" width="100%">
</picture>

The four-model baseline used P33, one greedy attempt per task, MTP requested, a 32K context and a 768-token generation limit. We selected 100 problems from [HumanEval](https://github.com/openai/human-eval) from the original dataset ordering with Python's `random.Random(340).sample(tasks, 100)`. The prompt requested a complete function in a fenced Python block. An isolated process ran the supplied assertions. Decode is total completion tokens divided by total engine prediction time. This subset measures short Python tasks. P40's automatic long-prompt path is inactive at 32K.

### Near the 256K context limit

| Model (P33) | Input tokens | Prefill tok/s | Decode tok/s | Values found |
|---|---:|---:|---:|---:|
| UD-IQ4_XS | 246,879 | 1,452.8 | 44.3 | 5/5 |
| Unbound IQ4_XS | 246,879 | 1,433.7 | 39.0 | 5/5 |
| GSQ RCO | 248,842 | 1,522.9 | 43.8 | 5/5 |

Each row is one retrieval run with a 262,144-token context. Leave room for the reply when sizing your input.

## Why it fits in 8 GB

- **Three memory tiers.** Dense weights and the hottest experts live in VRAM, up to 17.4 GB of IQ4_XS experts stay pinned in RAM as space permits, and the 11.5 GB per-layer embedding table is read from NVMe on demand.
- **Hybrid CPU + GPU expert checks.** While the GPU verifies drafted tokens, experts it doesn't hold are computed on the CPU (AVX2) straight from pinned RAM. RAM bandwidth and PCIe work at the same time.
- **Experts pinned by usage.** Experts are profiled and pinned by how often they're used, read with direct I/O, and loaded into a warm cache at start: 120K prompts went from 41.6 to 3 GiB of SSD reads.
- **Two-tier KV cache + block selection.** The last 32K positions are kept in FP16 on the GPU, older ones in 8 bits in RAM, and the model's own block indexer (QSA) picks which old blocks to attend to, so 256K context fits.
- **Native quant kernels.** IQ4_XS, Q4_K/Q5_K/Q6_K, IQ2/IQ3 and Q4_0 are read in the file's own block format, with no conversion step and tensor-core prefill.
- **The engine is its own.** It has its own GGUF reader, tokenizer, DeltaNet/attention kernels, MTP drafter and OpenAI-compatible server.

## Historical comparison with Vibed Strata and llama.cpp

These earlier measurements predate P40. Same laptop, same prompts, 55 W GPU cap. Each engine runs its own MTP speculative decoding. llama.cpp uses a tuned `llama-server` setup: experts on the CPU (`--n-cpu-moe 40`), flash attention, q8 KV cache.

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

## Earlier long-context baseline (UD-IQ4_XS)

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

## Output and verification

Ada checks speculative proposals with the main model. Hybrid CPU/GPU arithmetic can change the winning token when logits are close, even in greedy mode. Use `qwen4-ada` for a plain decoding reference. Matching retrieval answers establish agreement on those prompts only.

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

### Enable automatic prompt drafting

```sh
ADA_CONTEXT=131072 ADA_MTP=1 ADA_PROMPT_DRAFT=auto \
  ada serve Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf 127.0.0.1:8095
```

Use `qwen4-ada-mtp`, `temperature: 0` and `max_tokens: 160` for the retrieval configuration. With the default cost controller, `auto` considers prompt spans beyond the GPU window for inputs of at least 65,536 tokens and reply budgets of at most 256 tokens. Set `ADA_PROMPT_DRAFT=0` to disable it. Tiered MTP depends on model support, available memory and the expected cost of verification. Check the startup log to see which path was selected.

## Credits

- IQ block decoders and codebooks (`kernels/ggml-common.h`, `kernels/iq_decode.cuh`) come from **ggml** (MIT, © the ggml authors).
- The hybrid expert dispatch follows **Strata**'s `expert_pool_dispatch_multi` (MIT).
- The model graph follows llama.cpp's `qwen4exp` implementation.

## License

[MIT](LICENSE)
