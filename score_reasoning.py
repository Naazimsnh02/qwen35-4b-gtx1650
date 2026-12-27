"""Independently rescore saved final answers against the frozen suite."""

import json
import statistics

from reasoning import MODES, ROOT, cases, load
from release_quality import score


def compare(a, b):
    pairs = list(zip(a, b, strict=True))
    gains = [f"{x['task']}/{x['id']}" for x, y in pairs if not x["ok"] and y["ok"]]
    losses = [f"{x['task']}/{x['id']}" for x, y in pairs if x["ok"] and not y["ok"]]
    return {
        "gains": gains,
        "losses": losses,
        "identical": sum(x["text"] == y["text"] for x, y in pairs),
    }


def main():
    items = cases()
    if len(items) != 130:
        raise ValueError("case count")
    out = {}
    data = {}
    for mode in MODES:
        _, rows = load(mode, items)
        if len(rows) != len(items):
            raise ValueError(f"{mode} incomplete")
        data[mode] = rows
        direct = [
            r
            for p in sorted(ROOT.glob(f"quality_{mode}_*.json"))
            for r in json.loads(p.read_bytes())["rows"]
            if r["task"] in ("arc", "python", "gsm")
        ]
        for index, (r, c) in enumerate(zip(direct, items, strict=True)):
            if (r["task"], r["id"], r["prompt_sha"]) != (
                c[0],
                c[1],
                rows[index]["prompt_sha"],
            ) or score(c[0], r["text"], c[3]) != r["ok"]:
                raise ValueError("direct mismatch")
        times = sorted(r["end"] - r["start"] for r in rows)
        out[mode] = {
            "scores": {
                name: {
                    t: sum(r["ok"] for r in group if r["task"] == t)
                    for t in ("arc", "gsm", "python")
                }
                for name, group in [("direct", direct), ("thinking", rows)]
            },
            "correct": sum(r["ok"] for r in rows),
            "length_stops": sum(r["finish"] == "length" for r in rows),
            "blank": sum(not r["text"].strip() for r in rows),
            "median_tokens": statistics.median(r["n"] for r in rows),
            "median_seconds": round(statistics.median(times), 3),
            "p95_seconds": round(times[123], 3),
            "thinking_present": sum(r["thought_chars"] > 0 for r in rows),
            "vs_direct": compare(direct, rows),
        }
    for ref in ["control", "original"]:
        out[ref + "_to_balanced"] = compare(data[ref], data["balanced"])
    result = json.dumps(out, indent=2)
    print(result)
    (ROOT / "thinking_summary.json").write_text(result)


if __name__ == "__main__":
    main()
