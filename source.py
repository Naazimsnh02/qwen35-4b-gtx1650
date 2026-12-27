import hashlib
import subprocess
from pathlib import Path

archive = Path("tools/src.tar.gz")
archive.parent.mkdir(exist_ok=True)
if not archive.exists():
    subprocess.run(
        [
            "curl.exe",
            "-fsSL",
            "--retry",
            "3",
            "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13721",
            "-o",
            str(archive),
        ],
        check=True,
    )
with archive.open("rb") as f:
    if (
        hashlib.file_digest(f, "sha256").hexdigest()
        != "9e90a833fc0f54b0fa29fd51b6589048c8566c303c1bc4f559c4147dc101a482"
    ):
        raise ValueError("llama.cpp source hash mismatch")
if not Path("tools/src").exists():
    Path("tools/src").mkdir()
    subprocess.run(
        ["tar.exe", "-xf", str(archive), "-C", "tools/src", "--strip-components=1"],
        check=True,
    )
