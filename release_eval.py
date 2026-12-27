"""Single-slot, cache-off release checks. Retain partial answers on thermal cutoff."""

import contextlib
import csv
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from monitor_gpu import Monitor
from trial import prompts, temperature

ROOT = Path(os.environ.get("QWEN_RESULTS", "results/release"))
ROOT.mkdir(parents=True, exist_ok=True)


def cool(limit):
    for _ in range(22):
        if temperature() <= limit:
            return
        time.sleep(30)
    raise TimeoutError("starting temperature")


def write(path, d):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(path)


@contextlib.contextmanager
def server(label, variant, start_temp, budget=0):
    path = ROOT / (label + ".json")
    if path.exists():
        raise FileExistsError(path)
    cool(start_temp)
    original = variant == "original"
    quant = {
        "original": "Q4_K_M",
        "control": "balanced",
        "balanced": "balanced",
        "speed": "head4",
    }[variant]
    env = os.environ.copy()
    for k in ("QWEN_EVENTS", "GGML_CUDA_DISABLE_GRAPHS", "QWEN75"):
        env.pop(k, None)
    if not original:
        env["QWEN75"] = "0" if variant == "control" else "5"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        "tools/llama-server.exe" if original else "tools/sm75/llama-server.exe",
        "-m",
        f"models/Qwen3.5-4B-{quant}.gguf",
        "--port",
        str(port),
        *[
            "-ngl",
            "99",
            "-np",
            "1",
            "-fa",
            "on",
            "-c",
            "4096",
            "--reasoning",
            "on" if budget else "off",
            "--no-webui",
            "-ub",
        ],
        "256" if original else "64",
    ]
    if budget:
        cmd.extend(
            ["--reasoning-format", "deepseek", "--reasoning-budget", str(budget)]
        )
    if not original:
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"])
    d = {
        "variant": variant,
        "mode": env.get("QWEN75", "release"),
        "cmd": cmd,
        "rows": [],
        "status": "running",
    }
    with path.with_suffix(".log").open("wb") as log:
        clock = time.monotonic
        p = subprocess.Popen(
            cmd,
            env=env,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        m = None
        try:
            m = Monitor(p)
            zero = m.start

            def request(prompt, cap):
                body = {
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": cap,
                    "cache_prompt": False,
                }
                t = clock()
                with urllib.request.urlopen(
                    urllib.request.Request(
                        url + "/v1/chat/completions",
                        json.dumps(body).encode(),
                        {"Content-Type": "application/json"},
                    ),
                    timeout=120,
                ) as f:
                    r = json.load(f)
                end = clock()
                return {
                    "start": t - zero,
                    "end": end - zero,
                    "n": r["timings"]["predicted_n"],
                    "ms": r["timings"]["predicted_ms"],
                    "pp": r["timings"]["prompt_n"],
                    "cache": r["timings"]["cache_n"],
                    "text": r["choices"][0]["message"].get("content") or "",
                    "thought_chars": len(
                        r["choices"][0]["message"].get("reasoning_content") or ""
                    ),
                    "finish": r["choices"][0]["finish_reason"],
                }

            for _ in range(600):
                if p.poll() is not None:
                    raise RuntimeError("server exit")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as resp:
                        if resp.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise TimeoutError("startup")
            request("Name a fruit.", 8)
            d.update(begin=clock() - zero)
            write(path, d)
            yield d, m, request, lambda: write(path, d), lambda: clock() - zero
            d["status"] = "cutoff" if m.tripped else "complete"
        except Exception:
            if m and m.tripped:
                d["status"] = "cutoff"
            else:
                d["status"] = "error"
                raise
        finally:
            if m:
                m.close()
                d["power_vram"] = m.energy
                d["stop"] = clock() - zero
                with path.with_suffix(".csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["seconds", "temp_c", "clock_mhz"])
                    w.writerows(m.samples)
            p.terminate()
            p.wait()
            write(path, d)
            print(
                label,
                d["status"],
                len(d["rows"]),
                round(d.get("stop", 0) - d.get("begin", 0), 2),
                flush=True,
            )


def thermal(name, variant, seconds=300, period=0, limit=60):
    with server(name, variant, limit) as (d, m, ask, save, now):
        d.update(target=seconds, period=period)
        i = 0
        while now() - d["begin"] < seconds:
            if m.tripped:
                raise RuntimeError("monitor")
            row = ask(prompts[i % 3], 384)
            row.update(task=i % 3)
            d["rows"].append(row)
            save()
            print(
                name,
                i,
                round(row["end"] - d["begin"], 1),
                round(1000 * (row["n"] - 1) / row["ms"], 2),
                m.samples[-1][1],
                flush=True,
            )
            i += 1
            if period:
                time.sleep(
                    max(0, min(d["begin"] + seconds, row["start"] + period) - now())
                )


if __name__ == "__main__":
    thermal(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
