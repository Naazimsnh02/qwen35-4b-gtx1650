# Release tracker

Scope is Qwen3.5 4B on a Windows GTX 1650 laptop. GitHub is the research workspace. Hold Hugging Face publication until review and access approval. No system power or clock changes.

| Evidence | Progress | Decision rule |
|---|---|---|
| Source and reproduction | Public preview | Public CUDA source, pinned build, weights recipe, reference and raw data. Exclude weights, executables, personal paths, logs and credentials. |
| Baseline | Preliminary | Keep dispatch-only results separate from quantization and MTP. Repeat counterbalanced pairs and report spread, prompt and decode rates. |
| Thermal efficiency | [First pair complete](THERMAL.md), sustained target missed | Compare dispatch off and on with the same workload, 300 s each, 84 C abort. Report delivered throughput, active rate, peak VRAM, GPU joules per completed token and time spent waiting. Claim sustained >50 only if delivered rate exceeds 50 across repeated full windows. |
| Reasoning | [390 answers scored](REASONING.md) | Compare Original, Control and Balanced on identical ARC, GSM8K and Python cases. All had reasoning and final answers. Four correctness changes on the dispatch toggle. Test larger budgets before broader claims. No equivalence claim from equal totals. |
| Correctness | Partial | [20 numerical checks passed](PROFILING.md). Add invalid inputs and fallback coverage. Run CUDA memory and race checks. |
| Profiling | Partial | [Read reference, effective rates and MMVQ share measured](PROFILING.md). Full inference attribution remains open. |
| Packaging | Pending | Separate GGML adapter from reusable operator. Test supported variants, metadata, reference path and clean local loading via the HF kernels library. Document dependencies, licensing and unsupported devices. |
| Final review | Blocked | Reproduce from clean checkout, review tradeoffs and scope with owner. Check publishing permission before submission. |

See [baseline](RELEASE_EVAL.md) and [method](RELEASE_METHOD.md). Review all missing gates even if the speed target passes.

## Verification log

A fresh GitHub clone of c5930b8 passed the offline tests, downloaded the pinned datasets, and regenerated the direct and reasoning summaries and HTML without tracked changes. The thermal reader reproduced both paced windows and the aborted pilot. A clean CUDA rebuild and independent inference reproduction remain open. Use python progress.py for local checkpoints and inspect the results before marking any gate complete.
