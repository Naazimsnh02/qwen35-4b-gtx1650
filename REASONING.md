# Bounded reasoning on Qwen3.5 4B

We ran 390 requests across three configurations on one GTX 1650 laptop. Each received the same 130 prompts in the [direct-answer suite](RELEASE_METHOD.md) after removing the JSON and lookup tasks. No new sampling. No claim of a leaderboard score.

| Configuration | Direct /130 | Thinking /130 | ARC /60 | GSM8K /40 | Python /30 | Median / p95 request, s |
|---|---:|---:|---:|---:|---:|---:|
| Original Q4_K_M | 60 | 83 | 55 | 15 | 13 | 7.45 / 7.77 |
| Balanced, dispatch disabled | 58 | 84 | 58 | 15 | 11 | 5.52 / 5.93 |
| Balanced, dispatch enabled | 58 | 84 | 58 | 15 | 11 | 5.17 / 5.52 |

Task columns are thinking scores. Relative to direct answers, Balanced gained 27 items and lost one. It still missed 25 of 40 math questions and 19 of 30 Python output predictions. Use caution on multi-step arithmetic and code. Original had the best Python score.

## Paired findings

- Comparing identical Balanced weights and toggling the kernel, 117 final strings matched. Enabling it gained GSM8K 629 and ARC 244, lost GSM8K 170 and ARC 527, and changed another nine strings without changing the grade. Median active request latency decreased about 6.4%.
- Against Original, Balanced gained five answers and lost four. This comparison changes quantization, runtime, draft decoding and batch settings. A one-answer difference cannot establish superiority or equivalence.
- Every response included a nonempty reasoning field and a nonempty final answer. No response hit the total length limit. In 385 of 390 responses the total generated token count was at least 256. The count includes final tokens, so it cannot establish how often the thinking budget forced an early transition. No unrestricted reasoning test was run.

## Protocol and limitations

Same pinned test IDs, prompts, greedy seed 42, 4096 context, single slot, prompt cache disabled. We passed `--reasoning on --reasoning-format deepseek --reasoning-budget 256` and set a 320-token total cap. Prior direct runs used smaller answer caps. Score only the final text, with no lenient extraction. Count length stops as failures. Check case hashes and reject cache reuse or absent reasoning. Save the reasoning character count only. The 30 Python exercises share templates. The 100 public examples come from ARC-Challenge and GSM8K test subsets. This is one pass on previously evaluated questions.

Order was Balanced, Control, Original. Wait until at most 75 C before requests with the 84 C harness abort active. Latency is elapsed request time, including prompt processing and generation, excluding startup and cooling waits. Nearest-rank p95. These sessions cannot establish continuous throughput. No energy comparison across reasoning modes.

## Reproduction

From the [prepared repository](README.md), install the pinned dependencies. Use `python score_reasoning.py` to rebuild the [paired results](results/release/thinking_summary.json) from the [saved outputs](results/release). Use `python -m unittest test_evidence` for offline checks. To run inference again with a fresh directory, first create matching direct controls there.

    $env:QWEN_RESULTS = 'results/reasoning-repeat'
    python release_quality.py balanced control original
    python reasoning.py
    python score_reasoning.py
    Remove-Item Env:QWEN_RESULTS

Monitor from a second shell by setting the same QWEN_RESULTS and running `python progress.py`. The reasoning runner checkpoints after each question. Resume only with unchanged scripts and settings. Repeated exits require investigating cooling before rerunning.
