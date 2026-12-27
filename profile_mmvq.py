"""Build a CUDA-event summary for the llama.cpp MMVQ dispatch, graphs off."""

import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import trial

mode = sys.argv[1]
label = sys.argv[2] if len(sys.argv) > 2 else "events_" + mode
os.environ.update(QWEN75=mode, QWEN_EVENTS="1", GGML_CUDA_DISABLE_GRAPHS="1")
trial.prompts = trial.prompts[:1]
trial.run(label, "head4", "--spec-type draft-mtp --spec-draft-n-max 1 -ub 64", 48)
times = defaultdict(list)
for line in Path(f"results/{label}.log").read_text(errors="replace").splitlines():
    if "Q75," in line:
        typ, k, m, n, us = line.split("Q75,")[-1].split(",")
        times[(int(typ), int(k), int(m), int(n))].append(float(us))
if not times:
    raise RuntimeError("No CUDA event timings recorded")
print("type K rows cols samples median_us total_us")
report = []
for shape, values in sorted(times.items(), key=lambda x: -sum(x[1])):
    row = [
        *shape,
        len(values),
        round(statistics.median(values), 3),
        round(sum(values), 3),
    ]
    print(*row)
    report.append(row)
Path("results/" + label + ".timing.json").write_text(json.dumps(report, indent=2))
