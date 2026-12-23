<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/banner-dark.svg">
  <img src="docs/img/banner-light.svg" alt="Ada Rust 8G | Qwen4 IQ4_XS | 64K coding medians of 53.5 decode and 1,456 prefill tokens per second" width="100%">
</picture>

[![Install](docs/img/badges/install.svg)](#install)
[![Terminal](docs/img/badges/terminal.svg)](#quick-start)
[![Tune](docs/img/badges/tune.svg)](#find-a-profile-for-your-machine)
[![Benchmarks](docs/img/badges/benchmarks.svg)](#benchmarks)
[![Issues](docs/img/badges/issues.svg)](https://github.com/jrush-vj/ada-rust-8g/issues)

![Rust](docs/img/badges/rust.svg)
![NVIDIA](docs/img/badges/nvidia.svg)
![Model](docs/img/badges/model.svg)
![VRAM](docs/img/badges/vram.svg)
[![MIT](docs/img/badges/mit.svg)](LICENSE)

</div>

# Ada | Qwen4 IQ4_XS on an 8 GB laptop GPU

I built Ada for **Qwen4-35B-A3B UD-IQ4_XS** on my Lenovo LOQ 15IRX9 homelab. Its Rust runtime and CUDA kernels are tuned for an RTX 4060 Laptop with 8 GB VRAM, an Intel Core i7-13650HX, 24 GB RAM and NVMe storage under Linux.

Ada reads the original GGUF shards directly. Keep both files in the same directory and point Ada at the first one. The stock IQ4_XS release includes its embedding table in the second shard. There is no conversion step. Use a compatible Qwen4 architecture. A GGUF filename alone does not guarantee compatibility.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/iq4-throughput-dark.svg">
  <img src="docs/img/iq4-throughput-light.svg" alt="IQ4_XS decode and prefill rates at 32K, 64K and 128K capacity. Full results in the benchmark table below." width="100%">
</picture>

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/jrush-vj/ada-rust-8g/main/install.sh | bash
```

The installer checks the driver, GPU, AVX2, CUDA and Rust (installing Rust for your user if missing), builds ada for your GPU, and puts `ada` in `~/.local/bin`. Add `--service /path/to/model.gguf` to also run it as a systemd user service.

| Needs | |
|---|---|
| OS | Linux x86_64 |
| GPU | NVIDIA compute 8.0+ (RTX 30 series or newer), 8 GB VRAM recommended |
| CPU | AVX2 |
| RAM | 24 GB recommended for Qwen4-35B-A3B IQ4_XS (less works with experts streaming from disk) |
| Terminal tools | Python 3.9+ with curses for the TUI. Direct serving needs no Python. |
| Software | NVIDIA driver and CUDA toolkit (`nvcc`) |

## Quick start

```sh
MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
ada doctor "$MODEL"
ada tui "$MODEL" --context 65536
```

The terminal manager binds to loopback. Use `ada tui "$MODEL" --rounds 1` for a quick four-profile screen, then repeat with more rounds to check consistency. Stop an existing server before starting a new one on the same GPU.

| Key | Action |
|---|---|
| C / P | Cycle the context capacity or inference profile while idle |
| D | Check hardware and model settings |
| B | Compare local profiles. Press X to cancel. |
| A | Select the recommended profile after tuning. Press S to serve it. |
| S | Start serving. Watch live prefill and decode in the activity view. |
| X / Q | Stop the managed process or quit and stop it |

### Find a profile for your machine

```sh
ada tune "$MODEL" --context 65536 --rounds 3 --tokens 256 --json results.json
# Use a prompt representative of your own workload
ada tune "$MODEL" --context 131072 --prompt-file task.txt --tokens 768 --rounds 5
```

Use an idle GPU and a clean shell without experimental ADA overrides. The tuner uses your current system power settings. It does not change clock limits or manage cooling. The tuner runs a fresh local server per trial, reverses order each round and compares automatic MTP, plain decoding, the compact prompt arena and a two-draft cap. Unsupported profiles are skipped. Each trial reports actual token counts, time to first streamed content, prefill and decode rates, and wall time excluding server startup.

The recommendation uses median estimated completion time for your requested output length (first content latency plus remaining tokens at the measured decode rate). It favors auto within 2% of the fastest estimate. Copy the printed command to use that profile. Results are specific to the tested prompt and hardware. Early stops, output differences and heat can change the ranking. Review quality separately. Nothing is applied permanently.

Context sets a capacity. The built-in coding prompt is short. Supply a long UTF-8 prompt to measure long-context behavior and leave room for the answer. Use a new path for each JSON report.

### Serve without the TUI

```sh
ADA_CONTEXT=65536 ada serve "$MODEL" 127.0.0.1:8096
```

Point an OpenAI-compatible client at `http://127.0.0.1:8096/v1`. Use `qwen4-ada-mtp` when advertised by `/v1/models`, or `qwen4-ada` for plain decoding. The optional installer service uses port 8095.

The terminal shows cached and fresh prompt tokens, prefill progress at block boundaries, decode throughput and a final summary. Redirected stderr uses separate log lines. Set `ADA_LIVE_STATS=0` to silence request telemetry. Keep the unauthenticated server on loopback.

## Benchmarks

All numbers below are for stock **Qwen4-35B-A3B UD-IQ4_XS** shards (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` + shard 2) on the test machine in the table under **Test machine**. Timed measurements used the temporary guarded **1500 MHz GPU ceiling** and Intel `max_perf_pct=65` benchmark profile. They are not production defaults and are not a claim about a different model, clock or thermal profile. Prefill is input tokens divided by time to first token; decode is completion tokens divided by engine generation time after the first token (streaming measurement).

### IQ4_XS reference runs

| Context capacity | Workload | Input / output tokens | Prefill tok/s | Decode tok/s | TTFT | Runs |
|---|---|---:|---:|---:|---:|---:|
| 32K | Short coding | 82 / 1,024 | 105.1 | **63.4** | 0.780 s | 10 |
| 64K | Long coding | 60,053 / 545 | **1,456.2** | **53.5** | 41.239 s | 5 |
| 128K | Non-copy generation | 120,246 / 768 | 1,383.6 | **46.1** | 86.905 s | 1 |

The charts show control runs from the December 23 verifier experiments. The 32K runs used a three-draft cap with early submission off. The longer runs used automatic mode with the experimental verifier switches off. Repeated rows report medians. All five 64K control answers passed the arithmetic evaluator. The 128K observation needs replication.

**Reading the charts.** Context capacity includes room for generation. These prompts have different tasks and lengths, so the rows do not isolate the cost of context alone. On the 82-token prompt, fixed first-token costs dominate the effective prefill rate.

<details>
<summary>Five-needle retrieval results</summary>

| Capacity | Input / output | Prefill tok/s | Decode tok/s | TTFT | Found |
|---|---:|---:|---:|---:|---:|
| 64K | 60,190 / 83 | 1,453.3 | 36.8 | 41.432 s | 5/5 |
| 128K | 120,137 / 83 | 1,384.4 | 37.4 | 86.778 s | 5/5 |

One run per workload on the corrected replay build. The 256K setting is a capacity option without a published speed measurement here.

</details>

### Opt-in prompt arena experiment (`ADA_PROMPT_ARENA=1`, not default)

Ten alternating paired runs across two independent sessions on IQ4_XS, 64K context, 60,053-token long coding prompt, automatic MTP tiered mode, guarded 1500 MHz profile. Both arms passed the isolated evaluator in 10/10 runs; output length was 532 tokens with arena vs 545 without (both natural `stop`), and the decode interval includes zero, so no decode claim is made. Arena reduces temporary prompt batch bytes from 2,068 to 2,012 MiB at a larger 6,144-token prompt block (5,120 without); expert slots were unchanged (5,947). Decode/total wall differences are not a promise for shorter outputs or warm requests. Deterministic matched-block tests at 32K/64K/128K on IQ4_XS produced identical text hashes and retrieval/pass results with arena on/off, with prompt-batch savings of 192/309/427 MiB.

| Metric (10 pairs, two sessions) | Arena off median | Arena on median | Paired median change | 95% paired bootstrap CI |
|---|---:|---:|---:|---:|
| TTFT | 41.250 s | 40.487 s | **−1.88%** | **[−1.97%, −1.77%]** |
| Cold prefill | 1,455.8 tok/s | 1,483.2 tok/s | **+1.92%** | **[+1.81%, +2.01%]** |
| Wall completion | 51.485 s | 50.303 s | **−2.38%** | **[−2.68%, −0.59%]** |
| Decode | 53.3 tok/s | 54.4 tok/s | +2.16% | [−4.77%, +3.06%] (inconclusive) |

Reproduce with the local guarded profile (private benchmark harness is not included in Git): pass `ADA_PROMPT_ARENA=1` for the arena arm and `ADA_PROMPT_ARENA=0` for the control, `ADA_CONTEXT=65536`, greedy `temperature: 0`, model `qwen4-ada-mtp`, under the 1500 MHz/CPU-65 guard. For the deterministic exactness control use `ADA_DETERMINISTIC=1` with mode plain and `ADA_BLOCK=4096`.

### CPU expert submission experiment

At commit `91e7863`, ten alternating pairs in two sessions used the same binary, an 82-token coding prompt, 32K allocated context, 1,024 generated tokens and a draft limit of three. Only `ADA_HYBRID_EARLY_SUBMIT` varied. The intervals below bootstrap the median paired percentage change. Both arms produced varying text, with matching hashes in one pair.

| Metric | Off | On | Paired change (95% interval) |
|---|---:|---:|---:|
| Verification time per check | 33.19 ms | 32.59 ms | −2.01% [−2.77%, −1.22%] |
| Decode | 63.4 tok/s | 64.15 tok/s | +1.02% [−0.31%, +2.46%] |
| Wall time | 16.909 s | 16.730 s | −0.96% [−2.28%, +0.35%] |

Earlier submission shortened individual checks in this workload. The end-to-end result remains inconclusive. Early submission stays off by default.

## Output, verification and reproducibility limits

- Ada verifies speculative proposals with the main model. Hybrid CPU/GPU arithmetic can change a winning token when logits are close, even at greedy temperature; the default hybrid path is not bitwise-reproducible across different cache residency states, while `ADA_HYBRID=0` provides the exact GPU-union reference path. Matching retrieval answers and passing tests establish agreement on those prompts only. MTP output can differ from plain output on near-ties; no claim is made that MTP never changes output.
- The arena result above is an opt-in experiment, not a default change. The default path remains unchanged unless explicitly enabled. Other experimental flags (prefetch budget, verification budget, tiered policy, DFlash draft, compressed KV) are not promoted here and should remain off for normal serving.
- Retrieval needles are checked by an exact parser; generated coding programs are graded only inside the isolated sandbox (`bwrap`), never executed on the host.

## Test machine

| Part | Spec |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop, **8 GB** VRAM, SM89; timed runs use temporary 1500 MHz ceiling |
| CPU | Intel i7-13650HX (AVX2), 13 worker threads for CPU experts; benchmark `max_perf_pct=65` |
| RAM | 24 GB DDR5 |
| Disk | NVMe SSD (model shards, expert overflow, embedding table) |
| Software | Rust 1.100.1, CUDA 13.5, NVIDIA driver 620.85.02, Linux x86_64 |

## Why it fits in 8 GB

- **Three memory tiers.** Dense weights and hot experts live in VRAM; IQ4_XS experts stay pinned in RAM as space permits; the per-layer embedding table is read from NVMe on demand.
- **Hybrid CPU + GPU expert checks.** While the GPU verifies drafted tokens, missed experts are computed on the CPU (AVX2) from pinned RAM; RAM bandwidth and PCIe can overlap. The exact replay reference path is `ADA_HYBRID=0`.
- **Experts pinned by usage.** Experts are profiled, pinned by use, read with direct I/O, and loaded into a warm cache at start.
- **Two-tier KV cache + block selection.** Recent positions stay in FP16 on the GPU, older positions in the host tier, and the model's block indexer (QSA) selects old blocks so long contexts fit. Context capacity is a capability, not a speed claim.
- **Native quant kernels.** Ada reads IQ4_XS experts in their native block layout.
- **Own engine.** Its own GGUF reader, tokenizer, DeltaNet/attention kernels, MTP drafter and OpenAI-compatible server.

## Credits

- Navigation and technology badges generated with [Shields.io](https://shields.io/) and [Simple Icons](https://simpleicons.org/).

- IQ block decoders and codebooks (`kernels/ggml-common.h`, `kernels/iq_decode.cuh`) come from **ggml** (MIT, © the ggml authors).
- The hybrid expert dispatch follows **Strata**'s `expert_pool_dispatch_multi` (MIT).
- The model graph follows llama.cpp's `qwen4exp` implementation.

## License

[MIT](LICENSE)
