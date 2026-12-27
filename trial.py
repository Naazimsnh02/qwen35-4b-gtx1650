import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from monitor_gpu import Monitor

prompts = [
    "Explain why the sky is blue to a curious ten year old. Include an experiment and explain sunsets in about 400 words.",
    "Write Python code for an LRU cache with capacity validation, get and put methods, and unit tests. Include comments.",
    "Write a vivid 400 word story about a radio operator in the middle of a desert who hears a message from the future.",
]


def temperature():
    return int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
        ).strip()
    )


def run(label, quant, extra, tokens=160, repeats=1):
    model = {
        "mtp": "MTP-Qwen3.5-4B-Q4_K_M.gguf",
        "fast": "MTP-Qwen3.5-4B-Q4_0.gguf",
    }.get(quant, "Qwen3.5-4B-" + quant + ".gguf")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        "tools/sm75/llama-server.exe"
        if "QWEN75" in os.environ
        else "tools/llama-server.exe",
        "-m",
        "models/" + model,
        "--port",
        str(port),
        *[
            "-ngl",
            "99",
            "-np",
            "1",
            "-fa",
            "on",
            *([] if "-ub" in extra.split() else ["-ub", "256"]),
            "-c",
            "4096",
            "--reasoning",
            "off",
            "--no-webui",
        ],
        *extra.split(),
    ]
    path = Path("results") / label
    if path.with_suffix(".json").exists():
        raise FileExistsError("Use a new result label")
    rows = []
    if temperature() > 75:
        print("Waiting for GPU cooldown", flush=True)
        for _ in range(14):
            time.sleep(25)
            if temperature() <= 75:
                break
        else:
            raise RuntimeError("GPU did not cool within six minutes")
    with path.with_suffix(".log").open("wb") as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW
        )
        monitor = None
        try:
            monitor = Monitor(proc)
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError("Check " + label + ".log")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as res:
                        if res.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise TimeoutError(label)
            for i, prompt in enumerate(["Name a fruit."] + prompts * repeats):
                if temperature() >= 84:
                    raise RuntimeError("Stopping benchmark to cool down")
                body = {
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": tokens if i else 8,
                    "cache_prompt": False,
                }
                start = time.perf_counter()
                with urllib.request.urlopen(
                    urllib.request.Request(
                        url + "/v1/chat/completions",
                        json.dumps(body).encode(),
                        {"Content-Type": "application/json"},
                    ),
                    timeout=120,
                ) as res:
                    reply = json.load(res)
                elapsed = time.perf_counter() - start
                t = reply["timings"]
                n = t["predicted_n"]
                print(
                    label,
                    i,
                    n,
                    round(t["predicted_per_second"], 2),
                    round(n / elapsed, 2),
                    t.get("draft_n"),
                    t.get("draft_n_accepted"),
                    flush=True,
                )
                rows.append(
                    {
                        "prompt": prompt,
                        "elapsed": elapsed,
                        "timings": t,
                        "text": reply["choices"][0]["message"]["content"],
                    }
                )
                path.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "cmd": cmd,
                            "mode": os.getenv("QWEN75", "release"),
                            "rows": rows,
                        },
                        indent=2,
                    )
                )
        finally:
            if monitor:
                monitor.close()
                path.with_suffix(".temps.csv").write_text(
                    "seconds,temp_c,clock_mhz\n"
                    + "".join(f"{s},{t},{c}\n" for s, t, c in monitor.samples)
                )
            proc.terminate()
            proc.wait()
            if monitor and monitor.tripped:
                raise RuntimeError("GPU temperature guard stopped the trial")


if __name__ == "__main__":
    run(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3] if len(sys.argv) > 3 else "",
        *map(int, sys.argv[4:]),
    )
