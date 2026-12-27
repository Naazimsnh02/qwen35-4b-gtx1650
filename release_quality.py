"""Frozen 160-case release suite. External prompts stay in the local cache."""

import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from release_eval import ROOT, server

sources = {
    "arc": (
        "allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge",
        "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    ),
    "gsm": (
        "openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main",
        "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    ),
}


def dataset(key):
    import pyarrow.parquet as pq

    path = Path("tools/evaldata") / (key + ".parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    url, sha = sources[key]
    if not path.exists():
        subprocess.run(
            [
                "curl.exe",
                "-fsSL",
                "--retry",
                "3",
                "https://huggingface.co/datasets/"
                + url
                + "/test-00000-of-00001.parquet",
                "-o",
                str(path),
            ],
            check=True,
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(key)
    return pq.read_table(path).to_pylist()


def suite():
    rng = random.Random(20261227)
    cases = []

    def add(task, i, prompt, expected, cap=24):
        cases.append((task, str(i), prompt, expected, cap))

    arc = dataset("arc")
    for i in rng.sample(range(len(arc)), 60):
        q = arc[i]
        c = q["choices"]
        options = "\n".join(
            k + ". " + v for k, v in zip(c["label"], c["text"], strict=True)
        )
        add(
            "arc",
            i,
            q["question"]
            + "\n"
            + options
            + "\nReturn only the label of the correct choice.",
            q["answerKey"],
            8,
        )
    gsm = dataset("gsm")
    for i in rng.sample(range(len(gsm)), 40):
        q = gsm[i]
        add(
            "gsm",
            i,
            q["question"] + "\nReturn only the final number. No units or explanation.",
            q["answer"].split("#### ")[-1].strip().replace(",", ""),
        )
    for i in range(30):
        a = [rng.randrange(-5, 10) for _ in range(8)]
        s = "".join(rng.choices("abcdfhjkmnp", k=11))
        n = rng.randint(2, 4)
        expr, ans = [
            (f"sum(x for x in {a} if x % {n} == 0)", sum(x for x in a if x % n == 0)),
            (f"'{s}'[::-{n}]", s[::-n]),
            (f"sorted(set({a}))[{n - 2}]", sorted(set(a))[n - 2]),
            (f"sum({a}[1::{n}])", sum(a[1::n])),
            (f"len(set('{s}'))", len(set(s))),
            (f"({a[0]} * {a[1]} + {a[2]}) % {n + 3}", (a[0] * a[1] + a[2]) % (n + 3)),
        ][i % 6]
        add(
            "python",
            i,
            "What does this Python 3 code print? Give only the printed text, without quotes or markdown.\nprint("
            + expr
            + ")",
            str(ans),
        )
    for i in range(20):
        code = f"R{rng.randrange(1000, 9999)}"
        units = rng.randint(2, 90)
        state = rng.choice(["arrived", "in transit", "cancelled"])
        p = f"An old order R0001 with 14 items was archived. Current order {code} for {units} items is {state}.\nReturn just one JSON object for the current order. Keys must be id (string), units (integer), delivered (boolean, true only for arrived). No markdown."
        add(
            "json",
            i,
            p,
            {"id": code, "units": units, "delivered": state == "arrived"},
            64,
        )
    for i in range(10):
        keys = rng.sample(range(1000, 9999), 64)
        vals = rng.sample(range(10000, 99999), 64)
        j = [0, 62, 30, 10, 48, 32, 55, 23, 7, 40][i]
        p = "\n".join(f"parcel {a} shelf {b}" for a, b in zip(keys, vals))
        add(
            "lookup",
            i,
            p + f"\nWhich shelf is parcel {keys[j]} on? Return only its shelf number.",
            str(vals[j]),
            12,
        )
    rng.shuffle(cases)
    return cases


def score(task, answer, expected):
    a = answer.strip()
    if task == "arc":
        return a.upper() == expected
    if task == "gsm":
        return a.replace(",", "") == expected
    if task == "json":
        try:
            obj = json.loads(a)
        except ValueError:
            return False
        return (
            obj == expected
            and type(obj["units"]) is int
            and type(obj["delivered"]) is bool
        )
    return a == expected


def evaluate(variant, cases):
    label = "quality_" + variant
    prior = []
    for attempt in range(1, 5):
        path = ROOT / f"{label}_{attempt}.json"
        if path.exists():
            prior += json.loads(path.read_text())["rows"]
            if len(prior) == len(cases):
                return
            continue
        with server(path.stem, variant, 72) as (d, mon, ask, save, now):
            for idx in range(len(prior), len(cases)):
                task, i, prompt, expected, cap = cases[idx]
                if mon.samples[-1][1] >= 80 or (
                    task == "lookup" and mon.samples[-1][1] >= 78
                ):
                    deadline = now() + 90
                    while mon.samples[-1][1] > 76 and now() < deadline:
                        if mon.tripped:
                            raise RuntimeError("monitor")
                        time.sleep(2)
                row = ask(prompt, cap)
                row.update(
                    task=task,
                    id=i,
                    ok=score(task, row["text"], expected),
                    prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(),
                )
                d["rows"].append(row)
                save()
                if (idx + 1) % 20 == 0:
                    print(variant, idx + 1, mon.samples[-1][1], flush=True)
        prior += d["rows"]
        if len(prior) == len(cases):
            return
    raise RuntimeError("incomplete suite")


if __name__ == "__main__":
    cases = suite()
    print(len(cases), hashlib.sha256(json.dumps(cases).encode()).hexdigest())
    for name in sys.argv[1:]:
        evaluate(name, cases)
