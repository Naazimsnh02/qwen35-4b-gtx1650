"""Read live checkpoints. Integrate sampled device power including idle time."""

import csv
import itertools
import json
import statistics

from release_eval import ROOT


def thermal(path):
    d = json.loads(path.read_bytes())
    rows = d["rows"]
    if not rows:
        return {"status": d["status"], "requests": 0}
    start = d["begin"]
    end = d.get("window_end", d.get("stop", rows[-1]["end"]))
    elapsed = end - start
    assert all(r["cache"] == 0 and r["task"] == i % 3 for i, r in enumerate(rows))
    n = sum(r["n"] for r in rows)
    active = sum(r["end"] - r["start"] for r in rows)
    stats = {
        "status": d["status"],
        "requests": len(rows),
        "tokens": n,
        "seconds": elapsed,
        "decode_tps": (n - len(rows)) * 1000 / sum(r["ms"] for r in rows),
        "active_tps": n / active,
        "delivered_tps": n / elapsed,
        "noncompleted_seconds": elapsed - active,
    }
    if "stop" not in d:
        return stats
    with path.with_suffix(".csv").open() as f:
        temps = [
            int(r["temp_c"])
            for r in csv.DictReader(f)
            if start <= float(r["seconds"]) <= end
        ]
    samples = d["power_vram"]
    stats.update(
        start_c=temps[0],
        peak_c=max(temps),
        last_c=temps[-1],
        peak_device_mib=max(
            (v for t, w, v in samples if start <= t <= end and v is not None),
            default=None,
        ),
    )
    # Only bridge a short process shutdown delay after the cutoff sample.
    if d["status"] == "cutoff" and 0 < end - samples[-1][0] <= 0.25:
        samples.append([end, *samples[-1][1:]])
    if (
        samples[0][0] <= start
        and samples[-1][0] >= end
        and all(w and w > 0 for t, w, v in samples)
    ):
        joules = 0
        for (t, p, _), (u, q, _) in itertools.pairwise(samples):
            a, b = max(start, t), min(end, u)
            if a >= b:
                continue
            if u - t > 1.5:
                return stats
            joules += (b - a) * (p + (q - p) * ((a + b) / 2 - t) / (u - t))
        stats.update(device_w=joules / elapsed, device_j_per_token=joules / n)
    return stats


def main():
    for path in sorted(ROOT.glob("adaptive*.json")):
        print(
            path.stem,
            json.dumps(
                {
                    k: round(v, 4) if type(v) is float else v
                    for k, v in thermal(path).items()
                }
            ),
        )
    for mode in ["original", "control", "balanced"]:
        rows = [
            r
            for p in sorted(ROOT.glob("think_" + mode + "_*.json"))
            for r in json.loads(p.read_bytes())["rows"]
        ]
        if rows:
            print(
                mode,
                len(rows),
                "/130",
                sum(r["ok"] for r in rows),
                "correct, median seconds",
                round(statistics.median(r["end"] - r["start"] for r in rows), 2),
            )


if __name__ == "__main__":
    main()
