"""Re-score every completion from pinned inputs and summarize paired changes."""

import csv
import hashlib
import json
import math
import re
import statistics

from release_quality import ROOT, score, suite

names = ["original", "balanced", "speed", "control"]
categories = ["arc", "gsm", "python", "json", "lookup"]


def read(path):
    return json.loads(path.read_bytes())


def rows_for(variant, cases):
    rows = []
    for path in sorted(ROOT.glob("quality_" + variant + "_*.json")):
        data = read(path)
        assert data["variant"] == variant
        rows.extend(data["rows"])
    assert len(rows) == len(cases), (variant, len(rows))
    for r, (task, i, prompt, answer, cap) in zip(rows, cases, strict=True):
        assert (task, i) == (r["task"], r["id"])
        assert hashlib.sha256(prompt.encode()).hexdigest() == r["prompt_sha"]
        assert r["ok"] == score(task, r["text"], answer)
        assert r["cache"] == 0
    return rows


def rate(rows):
    return 1000 * sum(r["n"] - 1 for r in rows) / sum(r["ms"] for r in rows)


def throughput(rows):
    return sum(r["n"] for r in rows) / sum(r["end"] - r["start"] for r in rows)


def elapsed(rows):
    return statistics.median(r["end"] - r["start"] for r in rows)


def thermal(path):
    d = read(path)
    with path.with_suffix(".csv").open() as f:
        samples = list(csv.DictReader(f))
    temps = [int(s["temp_c"]) for s in samples]
    rows = d["rows"]
    assert all(r["cache"] == 0 for r in rows)
    duration = d["stop"] - d["begin"]
    assert d["status"] == "complete" or d["status"] == "cutoff" and max(temps) >= 84
    assert all(r["task"] == i % 3 for i, r in enumerate(rows))
    first = rows[:3]
    last = rows[-3:]
    return {
        "label": path.stem,
        "completed": d["status"] == "complete",
        "duration": round(duration, 2),
        "start": temps[0],
        "peak": max(temps),
        "requests": len(rows),
        "tokens": sum(r["n"] for r in rows),
        "decode": round(rate(rows), 2),
        "active": round(throughput(rows), 2),
        "delivered": round(sum(r["n"] for r in rows) / duration, 2),
        "first3": round(rate(first), 2),
        "last3": round(rate(last), 2),
        "clock_first3": clocks(samples, first),
        "clock_last3": clocks(samples, last),
    }


def clocks(samples, rows):
    return statistics.median(
        int(s["clock_mhz"])
        for s in samples
        if any(r["start"] <= float(s["seconds"]) <= r["end"] for r in rows)
    )


def paired(a, b):
    wins = [r["task"] + "/" + r["id"] for r, s in zip(a, b) if not r["ok"] and s["ok"]]
    losses = [
        r["task"] + "/" + r["id"] for r, s in zip(a, b) if r["ok"] and not s["ok"]
    ]
    delta = sum(x["ok"] - y["ok"] for x, y in zip(b, a)) / len(a)
    diff = [x["ok"] - y["ok"] for x, y in zip(b, a)]
    se = statistics.stdev(diff) / math.sqrt(len(diff))
    return {
        "wins": wins,
        "losses": losses,
        "delta_pp": round(delta * 100, 2),
        "approx95_pp": [round(100 * (delta + z * se), 2) for z in (-1.96, 1.96)]
        if se
        else None,
        "same_text": sum(r["text"] == s["text"] for r, s in zip(a, b)),
    }


def main():
    cases = suite()
    runs = {k: rows_for(k, cases) for k in names}
    counts = {}
    for name, rows in runs.items():
        counts[name] = {
            k: sum(r["ok"] for r in rows if r["task"] == k) for k in categories
        }
        arc_pairs = [
            (r, case[3])
            for r, case in zip(rows, cases, strict=True)
            if r["task"] == "arc"
        ]
        # Secondary diagnostic added after inspecting formatting errors.
        # Keep the original exact-match scores unchanged.
        counts[name]["arc_leading_label"] = sum(
            bool(
                re.match(
                    r"^" + re.escape(expected) + r"(?=[.)\s:]|$)",
                    r["text"].strip(),
                    re.IGNORECASE,
                )
            )
            for r, expected in arc_pairs
        )
        counts[name]["median_seconds_by_task"] = {
            k: round(elapsed([r for r in rows if r["task"] == k]), 3)
            for k in categories
        }
        counts[name].update(
            total=sum(r["ok"] for r in rows),
            median_request_s=round(elapsed(rows), 3),
            length_stops=sum(r["finish"] == "length" for r in rows),
            empty=sum(not r["text"].strip() for r in rows),
        )
    results = {
        "counts": counts,
        "paired": {
            a + "-to-" + b: paired(runs[a], runs[b])
            for a, b in [
                ("original", "balanced"),
                ("original", "speed"),
                ("control", "balanced"),
            ]
        },
        "thermal": [
            thermal(p)
            for p in sorted(ROOT.glob("*.json"))
            if p.name.startswith(("continuous_", "paced_"))
        ],
    }
    results["ab"] = {}
    for name in ["control", "balanced"]:
        path = ROOT / ("ab_" + name + ".json")
        if not path.exists():
            continue
        raw = read(path)
        rs = raw["rows"]
        assert all(not x["cache"] for x in rs)
        with path.with_suffix(".csv").open() as f:
            temps = [int(x["temp_c"]) for x in csv.DictReader(f)]
        results["ab"][name] = {
            "status": raw["status"],
            "decode": round(rate(rs), 2),
            "active": round(throughput(rs), 2),
            "start": temps[0],
            "peak": max(temps),
            "tokens": sum(r["n"] for r in rs),
            "tasks": {r["task"]: round(rate([r]), 2) for r in rs},
        }
    print(json.dumps(results, indent=2))
    ROOT.with_name(ROOT.name + "_summary.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()
