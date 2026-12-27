"""Thermally paced generation with per-device energy telemetry."""

import sys
import time

from release_eval import server
from trial import prompts


def run(label, mode, seconds=300, limit=75):
    with server(label, mode, 62 if limit == 78 else 68) as (d, m, ask, save, now):
        d.update(target=seconds, limit=limit)
        end = d["begin"] + seconds
        while now() < end:
            if m.tripped:
                raise RuntimeError("cutoff")
            if m.samples[-1][1] > limit or end - now() < 7:
                time.sleep(min(0.25, max(0, end - now())))
                continue
            i = len(d["rows"]) % 3
            row = ask(prompts[i], 256)
            row.pop("text")
            row["task"] = i
            d["rows"].append(row)
            save()
            print(
                label,
                len(d["rows"]),
                round(now() - d["begin"], 1),
                m.samples[-1][1],
                m.energy[-1][1:],
                flush=True,
            )
        time.sleep(0.6)
        d["window_end"] = max(end, d["rows"][-1]["end"])


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
