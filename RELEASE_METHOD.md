# Reproducing the laptop evaluation

All runs use one GTX 1650 4 GB on Windows 11, driver 591.86, Ryzen 5 5600H, llama.cpp b13721, a single local server slot, 4096 context, all layers requested on the GPU, Flash Attention on, temperature zero, seed 42 and reasoning off. The original uses the same greedy sampling for a controlled comparison. The ordinary original chat launcher otherwise uses the llama.cpp sampling default. Each run excludes server startup and one short warmup. Tests were executed sequentially. The output files contain reported cache counts and GPU telemetry.

## Four configurations

| Name | Weights | Backend | Draft tokens | Microbatch |
|---|---|---|---:|---:|
| Original | Q4_K_M | Released CUDA 12.4 | 0 | 256 |
| Control | Balanced | Local SM75, custom dispatch disabled | 1 | 64 |
| Balanced | Balanced | Local SM75, custom dispatch enabled | 1 | 64 |
| Speed | Head4 | Local SM75, custom dispatch enabled | 1 | 64 |

The useful kernel comparison is Control versus Balanced. They use the same local binary, the same quantized model and the same multi-token prediction settings. Comparing Original with either launcher also changes weights, backend, sampling implementation and microbatch. See [CUDA build notes](CUDA.md) and [previous kernel measurements](results/events_5.timing.json).

## Quality design

Each configuration receives the same 160 prompts in a fixed shuffled order. The public test samples use row indices selected without replacement with Python Random seed 20261227. This is a direct-answer subset evaluation. It does not reproduce either public leaderboard protocol.

- 60 [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge) test items. Return the correct label only, ignoring case and outer whitespace. Cap 8 tokens.
- 40 [GSM8K main](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) test items. Compare the final number, removing commas and outer whitespace. Cap 24 tokens.
- 30 generated Python 3 output predictions using arithmetic, sets, indexing and slices. Answers computed directly in Python. No generated code is executed. Cap 24 tokens.
- 20 generated order-to-JSON extractions. Check parsed object equality, key set and value types. Cap 64 tokens.
- 10 generated lookups in 64-row parcel records. Match shelf numbers exactly. Cap 12 tokens.

All scores are unweighted counts of correct items. The distribution intentionally tests several practical tasks. The generated groups share templates, and no claim is made that results extend to all user requests. The approximate interval in the summary uses the sample standard error of paired correctness differences. Treat it as descriptive only, particularly for correlated template families. No noninferiority margin was declared. No interval is reported for zero observed discordance, which does not imply zero uncertainty. The ARC leading-label check was added after inspecting formatting failures. It accepts the correct leading label followed by a period, closing parenthesis, colon, whitespace or end of string and is excluded from the headline score. Inspect paired wins and losses even if the totals match.

The suite hash is 5bc691b912f396a147716853caa3e2a51c0943946dd26fcc057e647b35a80455. The loader pins revisions and verifies each downloaded Parquet file. Each result includes a prompt digest and the test row ID. The summarizer reconstructs the suite, checks order and cache counts, and independently scores the saved completions. The harness pauses for cooling during quality runs, so their elapsed session times are not throughput benchmarks.

## Thermal design

The [three prompts](trial.py) request a science explanation, a Python LRU cache and fiction, in that order. Each response is capped at 384 tokens. This is a repeated generation workload, not an evaluation of the completeness of those responses. The Python harness samples NVML temperature and graphics clock approximately twice per second. Its 84 C experiment cutoff terminates only its own server. No machine settings are modified. The launchers do not include this guard. Ambient temperature and fan speed were not recorded.

Continuous requests are submitted back-to-back for a planned 300 seconds. A separate paced run targets one request start every 20 seconds for 300 seconds. The wall-clock window starts after warmup. An interrupted request contributes elapsed time but no completed tokens to the delivered metric. A warm start, different airflow or other work on the laptop can materially change the time to cutoff. A shorter or longer run alone cannot establish thermal efficiency.

- Decode rate divides the total generated tokens after the first token of each response by the sum of the server decode times.
- Active output rate divides all completed tokens by the sum of request round-trip times including prompt processing.
- Delivered output rate divides all completed tokens by the complete measurement window including planned idle time and any interrupted work.

## Additional kernel comparison

The eight prompts in release_ab.py were written after the kernel and weight choices had been frozen. These short tests compare Balanced and Control on identical prompts, capped at 160 tokens each. Both configurations use the same binary, weights, sampler and draft settings, with only QWEN75 changed. Order is fixed, with one run per configuration on one device. The measured difference includes any changes in speculative acceptance and output length. It is not a claim about repeated runs, other GPUs, long contexts or coding correctness. As a separate verification, the earlier CPU reference check for the CUDA math is in results/validation.txt.

## Local commands

Use Python 3.13.1 with pyarrow 21.0.0 and the compiled binaries and model files described in CUDA.md. The data loader uses curl.exe. From the repository root run the following commands to re-score and rebuild the HTML report. This fetches the two pinned datasets only if absent. No inference or external service is required for re-scoring once cached.

    python summarize_release.py
    python make_report.py

To run fresh inference, preserve the tracked evidence and use a separate output directory. Run sequentially with other GPU applications closed.

    $env:QWEN_RESULTS = 'results/retest'
    python release_eval.py continuous_balanced balanced 300 0 60
    python release_quality.py original balanced speed control
    python release_eval.py continuous_speed speed 300 0 65
    python release_eval.py paced_balanced balanced 300 20 65
    python release_ab.py control balanced
    python summarize_release.py
    python make_report.py
    Remove-Item Env:QWEN_RESULTS

If the server stops during quality evaluation, completed rows are retained and the suite continues at the next item after cooldown. The thermal tests report any cutoff rather than merging separate attempts.
