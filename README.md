# Qwen3.5 4B on a 4 GB GTX 1650

A CUDA specialization for Q4_0 weights and Q8_1 activations in llama.cpp on SM75. The [kernel](qwen75.cuh) handles 2560-wide projections with one decode vector or two verification vectors. The [dispatcher](patch.py) retains stock behavior for other shapes. Five warps process four rows per block during verification, sharing activation reads.

**Research preview.** This is a GGML integration. Hugging Face Kernel Hub packaging is pending. [Release tracker](READINESS.md) / [CUDA design](CUDA.md) / [Baseline evidence](RELEASE_EVAL.md) / [Reproduction](RELEASE_METHOD.md)

## What changed on one laptop

| Same Balanced weights, binary and MTP | Dispatch off | Dispatch on |
|---|---:|---:|
| Short-run decode, tokens/s | 53.99 | 58.95 |
| Including prompt and local HTTP, tokens/s | 47.05 | 50.76 |
| Direct answers correct | 88/160 | 88/160 |

One fixed-order comparison across eight prompts, 1,280 generated tokens per arm. All eight decoded faster with the kernel. Three answer strings changed with no scoring changes. Original Q4_K_M scored 90/160 and had lower median short-request latency. Continuous generation reached the experiment's 84 C cutoff. Chat launchers have no temperature guard. No sustained 50 tokens/s claim.

[Five-minute pacing results](THERMAL.md) show 21.33 delivered tokens/s with cooling included and 1.25 estimated GPU J/token. See [profiling and 20 numerical checks](PROFILING.md).

[Bounded thinking evaluation](REASONING.md) scored 84/130 with either dispatch on Balanced weights, versus 83/130 on Original. Four pass/fail changes separate the dispatch modes. Math and Python remain weak.

## Build on Windows x64

1. Use Python 3.13, VS 2022 C++ Build Tools at the default path, CMake, Ninja and an NVIDIA driver supporting CUDA 12.6. Install dependencies with `python -m pip install gguf==0.17.1 pyarrow==21.0.0`.
2. Download both [llama.cpp b13721 archives](https://github.com/ggml-org/llama.cpp/releases/tag/b13721). Verify SHA256 with PowerShell `Get-FileHash` and extract both directly into `tools` so that `tools/llama-server.exe` exists.
3. Run the [build and weight preparation steps](CUDA.md#reproduce) in order. Run `python fetch.py Q4_K_M` for the original baseline. The scripts retrieve large toolkit and model files locally.
4. Start `balanced-chat.cmd` or run `.\run.ps1 -Mode Balanced -Prompt "Explain a GPU warp."`. Use `chat.cmd` for the original. Chat defaults to reasoning off.
5. Run `python progress.py` for experiment status. To repeat measurements use a fresh QWEN_RESULTS directory as described in the [protocol](RELEASE_METHOD.md).

| Archive | SHA256 |
|---|---|
| cudart-llama-bin-win-cuda-12.4-x64.zip | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` |
| llama-b13721-bin-win-cuda-12.4-x64.zip | `c68e38aee54703a93b327d2bccf7b2ca6cb10218a5f003310459ff83c7f1fa45` |

Uses [llama.cpp](LLAMA-LICENSE.txt), [Unsloth Qwen3.5 GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) and [MTP weights](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF). No weights or compiled runtime are redistributed.
