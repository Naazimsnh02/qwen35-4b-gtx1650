# GTX 1650 CUDA experiment

This build targets SM 7.5 and llama.cpp b13721 on Windows. It keeps the released binaries in tools and stages the new backend separately in tools/sm75. No global driver or compiler changes are required.

## Implementation

The common 2560-wide projection has 80 Q4_0 blocks per row. A warp handles 16 blocks. In the original two-column path, four warps process 64 blocks and one warp finishes the remaining 16. Mode 5 uses five warps, assigning each one 16 blocks, and processes four rows together. Each warp reuses the activation vectors. The single-column path assigns a whole row to a single warp with five fixed steps. Both paths reuse llama.cpp's quantized dot product. Other tensor types, grouped projections, fused operations, other widths and unsupported shapes use the existing implementation.

See [kernel](qwen75.cuh), [dispatch patch](patch.py) and [numeric test](validate.cu). The single-column and two-column tests use seeded synthetic Q4_0 weights and Q8_1 activations with padded strides. A separate CPU reference accumulates in double precision. Maximum absolute errors were 3.61e-6 and 3.98e-6 respectively over 9216 rows, with relative L2 errors near 1e-7. Greedy text can diverge after small floating-point changes. The optimized text differed from earlier stock responses, so this build does not claim bitwise equivalence.

## Kernel profiling

CUDA event medians in microseconds, using the head4 model. Profiling disables graphs and synchronizes measured operations. It is separate from the normal wall-clock and generation tests. The timer covers individual MMVQ launches. Negative row counts in the JSON identify grouped dispatches.

| Projection | Compiled baseline | One warp per row | Five warps, four rows |
|---|---:|---:|---:|
| 9216 rows, 2 columns | 120.75 | 145.25 | 99.78 |
| 8192 rows, 2 columns | 110.59 | 135.17 | 90.83 |
| 248320 rows, 2 columns | 2973.70 | 3690.50 | 2455.41 |
| 248320 rows, 1 column | 2895.07 | 2440.18 | 2480.91 |

The last column uses the single-warp path for one column. Two rows and one row per five-warp block also ran slower than four. Raw event files are in results/events_*.timing.json with columns for GGML type, width, rows, number of vectors, sample count, median microseconds and total microseconds.

## Reproduce

Use Windows x64 with the VS 2022 Build Tools C++ workload, CMake, Ninja, Python 3.13, gguf, the b13721 Windows CUDA binaries described in README and an NVIDIA driver supporting CUDA 12.6. From the repository root run these commands in PowerShell. The build uses a local NVIDIA toolkit under tools/cuda. Allow time for a full CUDA compile.

    python source.py
    python toolkit.py
    python patch.py
    .\build.cmd
    python stage.py
    .\validate.cmd
    python fetch.py --mtp Q4_0 Q4_K_M
    python head.py
    python mixed.py balanced

The balanced model takes the block weights of MTP Q4_K_M except for FFN gate and up projections. Those and the shared embedding/output matrix come from head4. Both source files use the same Unsloth MTP revision. Head4 uses the Q4_0 MTP checkpoint and a shared embedding/output tensor requantized from Q6_K to Q4_0. Model files and built binaries are local and excluded from Git.


For event profiles, run `python profile_mmvq.py 0 stock_test` and `python profile_mmvq.py 5 custom_test`. Use new labels. Run the matched model tests separately following [the protocol](RELEASE_METHOD.md).
