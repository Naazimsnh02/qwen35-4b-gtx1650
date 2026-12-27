"""Render a portable HTML view from the scored evidence. No network required."""

import csv
import json
from pathlib import Path

from summarize_release import ROOT, read

d = read(ROOT.with_name(ROOT.name + "_summary.json"))
for run in d["thermal"]:
    stem = ROOT / run["label"]
    raw = read(stem.with_suffix(".json"))
    with stem.with_suffix(".csv").open() as f:
        run["points"] = [
            [
                round(float(r["seconds"]) - raw["begin"], 2),
                int(r["temp_c"]),
                int(r["clock_mhz"]),
            ]
            for r in csv.DictReader(f)
            if float(r["seconds"]) >= raw["begin"]
        ]
    run["rates"] = [
        [
            round(r["start"] - raw["begin"], 2),
            round(r["end"] - raw["begin"], 2),
            round((r["n"] - 1) * 1000 / r["ms"], 2),
        ]
        for r in raw["rows"]
    ]
html = (
    Path("report_template.html")
    .read_text(encoding="utf-8")
    .replace("/*DATA*/", json.dumps(d, separators=(",", ":")))
)
ROOT.with_name(ROOT.name + "_report.html").write_text(html, encoding="utf-8")
