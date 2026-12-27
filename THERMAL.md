# Five minutes with temperature-aware pacing

One 4 GB GTX 1650 laptop, one server slot, Balanced weights, thinking off. Both arms use the same server and speculative decoding. Only the QWEN75 dispatch flag changes. The Python client checks the latest temperature before each request. It leaves GPU settings unchanged. This is an experiment, separate from interactive chat.

| 300-second window | Control (0) | Balanced (5) |
|---|---:|---:|
| First sample in window / peak, C | 72 / 82 | 69 / 82 |
| Completed requests | 22 | 25 |
| Generated tokens | 5,632 | 6,400 |
| Decode tokens/s | 51.30 | 55.53 |
| Active tokens/s incl. prompt | 46.38 | 49.93 |
| Delivered tokens/s incl. pauses | 18.77 | 21.33 |
| Seconds outside completed requests | 178.56 | 171.83 |
| Mean GPU power, W | 27.43 | 26.70 |
| GPU joules per generated token | 1.461 | 1.251 |
| Peak sampled device memory, MiB | 3,006.4 | 3,006.4 |

Balanced delivered 13.6% more tokens and used an estimated 14.4% less GPU energy per token in these windows. It started 3 C cooler and ran second. In the final 150 seconds, Control finished nine replies and Balanced ten. One window per arm cannot isolate the impact of starting conditions, fan behavior or background load. Repeat in reverse order with matched initial conditions before making a general efficiency claim. Neither achieved sustained delivery above 50 tokens/s.

## Protocol

- Pilot with restart at or below 78 C reached the 84 C test cutoff after 148.6 s. It completed 24 requests. Aborted work counts against delivered throughput. This pilot ran from a cooler start and is excluded from the paired comparison.
- Both revised runs wait for at most 68 C before server startup. Load and warmup can raise temperature. Restart at or below 75 C between requests. A separate half-second monitor terminates the test server at 84 C or a temperature query failure. Never assume a request cannot cross the threshold.
- Cycle through the three [prompts](trial.py) with caching off, fixed seed, temperature zero and a cap of 256 tokens. These are throughput probes. The scheduler starts no new request in the last seven seconds. Include idle time and any overrun. See [metric definitions](RELEASE_METHOD.md).
- [Power and memory samples](results/release) are device-wide NVML readings, including other GPU use. JSON power_vram rows are elapsed seconds, watts and MiB. Integrate by the trapezoid rule over the window with linear endpoint interpolation. On cutoff only, hold the last reading for at most 250 ms for process shutdown. Exclude startup and warmup. GPU readings do not measure laptop wall power, battery life or energy per correct answer.
- No ambient, fan or room-temperature control. The estimator does not correct sensor latency. Active and delivered rates use all tokens, including the first. Decode excludes the first token of each response.

## Repeat

From a prepared checkout in PowerShell, use a fresh directory. Monitor from a second shell with the same QWEN_RESULTS setting and `python progress.py`. Leave the environment variable unset to inspect published evidence.

    $env:QWEN_RESULTS = 'results/thermal-repeat'
    python efficiency.py adaptive75_control control 300 75
    python efficiency.py adaptive75_balanced balanced 300 75
    python progress.py
    Remove-Item Env:QWEN_RESULTS

Raw data include the [pilot](results/release/adaptive_balanced.json), [control](results/release/adaptive75_control.json), [optimized run](results/release/adaptive75_balanced.json) and matching temperature CSVs.
