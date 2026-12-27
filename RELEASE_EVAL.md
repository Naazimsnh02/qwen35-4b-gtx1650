# Qwen3.5 4B on the GTX 1650

## Submission recommendation

Publish the CUDA patch, controls and reproducible results as a hardware-specific experiment. Keep the original Q4_K_M launcher available. The longer responses benefit from the kernel, while short requests and continuous load have important limitations.

[Open the offline interactive report](results/release_report.html) or inspect the [scored summary](results/release_summary.json), [raw measurements](results/release/) and [reproduction guide](RELEASE_METHOD.md).

## Kernel-only result

With [custom dispatch off](results/release/ab_control.json), the local build reached 53.99 decode tokens/s. With [custom dispatch on](results/release/ab_balanced.json), it reached 58.95, a **9.2% increase**. Including prompt processing and local HTTP overhead, throughput rose from 47.05 to 50.76 tokens/s (+7.9%). Generation was faster on all eight new prompts, including SQL, debugging, writing and JavaScript. Both runs started at 67 C and used the same binary, Balanced weights and generation settings. Each generated 1280 tokens.

This comparison ran once per condition in fixed order, with output capped at 160 tokens per prompt. It measures short bursts of generation. It does not establish completion quality or continuous performance. Include both the original-dispatch control and the thermal limits in any performance claim.

## Quality

The four configurations answered the same 160 questions, with no cached prompt tokens. Public-dataset scores reflect this direct-answer sample. The generated exercises test Python output prediction, typed JSON extraction and retrieval from a 64-row table. Code generation quality and long contexts remain untested.

| Mode | ARC /60 | GSM8K /40 | Python /30 | JSON /20 | Lookup /10 | Total /160 | Median request |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 52 | 5 | 3 | 20 | 10 | 90 | 735 ms |
| Balanced | 49 | 5 | 4 | 20 | 10 | 88 | 803 ms |
| Speed | 50 | 3 | 6 | 20 | 10 | 89 | 824 ms |
| Balanced with kernel disabled | 49 | 5 | 4 | 20 | 10 | 88 | 844 ms |

Balanced gained one answer and lost three against Original. The difference was -1.25 percentage points with a descriptive paired 95% interval of about -3.7 to +1.2. The test cannot establish equivalent quality. Two losses involved adding punctuation or extra words after the correct label. A secondary leading-label check scored Original 53/60, Balanced 51/60 and Speed 53/60 on ARC. It was added after examining the errors and is separate from the strict totals.

Switching only the kernel changed three strings out of 160. Those questions were wrong in both runs. No answer changed its pass/fail status. This supports a narrow claim about this test set. Numerical agreement and identical text are different properties.

For short requests Original had the lowest median latency. For JSON, Balanced had a median of 968 ms versus 1088 ms for Original. The perfect extraction and lookup scores on these simple templates do not predict behavior on messy production data. Direct-answer arithmetic and Python were weak across all modes. Keep reasoning disabled only when that matches the intended use.

## Thermal limits

| Workload | Start to peak | Test time | Completed replies | Decode t/s | Active t/s | Delivered t/s |
|---|---|---:|---:|---:|---:|---:|
| Balanced continuous | 51 to 84 C | 100.35 s | 14 | 56.83 | 54.33 | 53.57 |
| Speed continuous | 64 to 84 C | 46.29 s | 7 | 61.40 | 58.49 | 58.07 |
| Balanced every 20 seconds | 63 to 81 C | 300.01 s | 15 | 56.41 | 52.11 | 19.20 |

Both continuous runs reached the experiment's 84 C guard before five minutes. The starting temperatures differed. The cutoff times cannot rank thermal efficiency. Balanced slowed from 57.58 to 55.69 decode tokens/s comparing the first and last three completed replies. Speed slowed from 62.15 to 60.76. The guard applies to the test harness. Interactive launchers do not enforce it.

One request every 20 seconds allowed Balanced to finish 5760 tokens in five minutes. Its last three responses averaged 56.02 decode tokens/s, compared with 56.96 for the first three. Active throughput includes prompt processing. Delivered throughput also counts idle time and any interrupted work. The paced result supports intermittent use.

## Scope

Measurements were taken on one Windows laptop on 27 December 2026. Tests used one client, 4096 context, reasoning off and greedy decoding. No other GPU, operating system, concurrent client workload or extended session was tested. The 84 C limit is an experimental stop condition. A public release should state the observed limits and include the kernel-off control.
