import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

Path("models").mkdir(exist_ok=True)
repo = "unsloth/Qwen3.5-4B-GGUF"
rev = "e87f176479d0855a907a41277aca2f8ee7a09523"
mtp = "--mtp" in sys.argv
if mtp:
    sys.argv.remove("--mtp")
    repo = "unsloth/Qwen3.5-4B-MTP-GGUF"
    rev = "86835bf9949e4d14d6860f7910b1340ad4f271a9"
files = json.load(
    urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
    )
)["siblings"]
for q in sys.argv[1:]:
    name = f"Qwen3.5-4B-{q}.gguf"
    target = Path("models") / (("MTP-" if mtp else "") + name)
    meta = next(i for i in files if i["rfilename"] == name)
    tmp = target if target.exists() else target.with_suffix(".part")
    if not target.exists():
        subprocess.run(
            [
                "curl.exe",
                "-fsSL",
                "--retry",
                "3",
                "-C",
                "-",
                "-o",
                str(tmp),
                f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
            ],
            check=True,
        )
    with tmp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != meta["lfs"]["sha256"]:
        raise ValueError(name)
    if tmp != target:
        tmp.rename(target)
    print(name, digest, flush=True)
