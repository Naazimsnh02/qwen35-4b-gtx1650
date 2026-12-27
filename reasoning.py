"""Matched, bounded thinking evaluation. Never persist reasoning text."""

import hashlib
import json
import sys
import time

from release_eval import ROOT, server
from release_quality import score, suite

BUDGET = 256
CAP = BUDGET + 64
MODES = ("balanced", "control", "original")


def cases():
    return [c for c in suite() if c[0] in ("arc", "gsm", "python")]


def check(row, case):
    task, i, prompt, expected, _ = case
    if (row["task"], row["id"], row["prompt_sha"]) != (
        task,
        i,
        hashlib.sha256(prompt.encode()).hexdigest(),
    ):
        raise ValueError("case mismatch")
    if (
        row["cache"]
        or not row["thought_chars"]
        or "<think>" in row["text"]
        or "</think>" in row["text"]
    ):
        raise ValueError("cache or reasoning separation failure")
    return row["finish"] == "stop" and score(task, row["text"], expected)


def load(mode, items):
    rows = []
    paths = sorted(ROOT.glob("think_" + mode + "_*.json"))
    for path in paths:
        d = json.loads(path.read_bytes())
        args = d["cmd"]
        if (
            d["variant"] != mode
            or args[args.index("--reasoning-budget") + 1] != str(BUDGET)
            or d["cap"] != CAP
        ):
            raise ValueError(path)
        for r in d["rows"]:
            if check(r, items[len(rows)]) != r["ok"]:
                raise ValueError(path)
            rows.append(r)
    return len(paths), rows


def run(mode, items):
    attempt, rows = load(mode, items)
    while len(rows) < len(items) and attempt < 6:
        attempt += 1
        label = f"think_{mode}_{attempt:02}"
        with server(label, mode, 70, budget=BUDGET) as (d, m, ask, save, _now):
            d["cap"] = CAP
            save()
            for case in items[len(rows) :]:
                deadline = time.monotonic() + 180
                while m.samples[-1][1] > 75:
                    if m.tripped or time.monotonic() > deadline:
                        raise RuntimeError("monitor")
                    time.sleep(0.5)
                task, i, prompt, _expected, _ = case
                r = ask(prompt, CAP)
                r.update(
                    task=task,
                    id=i,
                    prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(),
                )
                r["ok"] = check(r, case)
                d["rows"].append(r)
                rows.append(r)
                save()
                if len(rows) % 10 == 0 or len(rows) == 1:
                    print(
                        label,
                        len(rows),
                        sum(x["ok"] for x in rows),
                        r["n"],
                        m.samples[-1][1],
                        flush=True,
                    )
    if len(rows) != len(items):
        raise RuntimeError("incomplete")


if __name__ == "__main__":
    items = cases()
    for mode in sys.argv[1:] or MODES:
        if mode not in MODES:
            raise ValueError(mode)
        run(mode, items)
