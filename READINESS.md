# Release tracker

Scope is Qwen3.5 4B on a Windows GTX 1650 laptop. GitHub is the research workspace. Hold Hugging Face publication until review and access approval. No system power or clock changes.

| Evidence | Progress | Decision rule |
|---|---|---|
| Source and reproduction | In progress | Public CUDA source, pinned build, weights recipe, reference and raw data. Exclude weights, executables, personal paths, logs and credentials. |
| Baseline | Preliminary | Keep dispatch-only results separate from quantization and MTP. Repeat counterbalanced pairs and report spread, prompt and decode rates. |
| Thermal efficiency | In progress | Compare dispatch off and on with the same workload, 300 s each, 84 C abort. Report delivered throughput, active rate, peak VRAM, GPU joules per completed token and time spent waiting. Claim sustained >50 only if delivered rate exceeds 50 across repeated full windows. |
| Reasoning | Planned after thermal | Compare Original, Control and Balanced on identical ARC, GSM8K and Python cases. Check thinking occurred, score only final answers, count truncations, paired regressions and latency. No equivalence claim from equal totals. |
| Correctness | Partial | Extend synthetic CPU comparisons to all optimized shapes, strides, invalid inputs and fallback paths. Run CUDA memory and race checks. |
| Profiling | Partial | CUDA event results exist. Measure bandwidth ceiling, achieved bandwidth and operation share. |
| Packaging | Pending | Separate GGML adapter from reusable operator. Test supported variants, metadata, reference path and clean local loading via the HF kernels library. Document dependencies, licensing and unsupported devices. |
| Final review | Blocked | Reproduce from clean checkout, review tradeoffs and scope with owner. Check publishing permission before submission. |

See [baseline](RELEASE_EVAL.md) and [method](RELEASE_METHOD.md). Review all missing gates even if the speed target passes.
