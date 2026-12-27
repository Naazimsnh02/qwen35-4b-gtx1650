# Kernel profiling and numerical checks

The [extended test](validate.cu) compares both optimized paths to double-precision CPU accumulation using seeded synthetic packed inputs. It checks 4, 4096, 8192, 9216 and 248320 rows, each with tightly packed and padded column strides, including output padding checks. [All 20 cases](results/validation_extended.txt) passed absolute error <= 1e-4 and relative L2 <= 1e-6. Maximum observed absolute error was 5.66e-6 rounded up. This does not cover dispatch fallback, memory sanitizers, every input distribution or bitwise text equivalence.

## Reading packed weights

The [streaming test](bandwidth.cu) read a 256 MiB allocation using 256 blocks of 256 threads, with 10 warmups and 51 CUDA event timings. [Median throughput](results/bandwidth.txt) was 185.84 decimal GB/s. Treat it as a separate local reference. It is a short read benchmark with a small checksum write, not a physical bus limit.

For Q4_0, each row uses 80 packed blocks of 18 bytes. Divide 1440 times the row count by the median duration and count one copy of the weights even for two vectors. The resulting effective weight rates exclude activations, outputs and cache traffic.

| Rows | Vectors | Stock GB/s | Mode 5 GB/s |
|---:|---:|---:|---:|
| 4096 | 2 | 102.86 | 124.96 |
| 8192 | 2 | 106.67 | 129.87 |
| 9216 | 2 | 109.90 | 133.01 |
| 9216 | 1 | 58.88 | 58.91 |
| 248320 | 1 | 123.51 | 144.13 |
| 248320 | 2 | 120.25 | 145.63 |

The 9216-row single-vector case barely changed. Shape-matched calls accounted for 73.4% of summed recorded MMVQ durations in [stock](results/events_0.timing.json) and 68.8% in [mode 5](results/events_5.timing.json). Select type 2, width 2560, positive row count divisible by four, one or two columns and sum the final field. This is a shape proxy within the instrumented MMVQ subset. It omits other inference work, and the event profile used Head4 with graphs disabled. Never extrapolate these shares to total Balanced inference time.

Run `.\validate.cmd` and `.\bandwidth.cmd` after [building](CUDA.md#reproduce), separately from model measurements.
