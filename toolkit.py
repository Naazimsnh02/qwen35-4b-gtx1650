import hashlib
import json
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

base = "https://developer.download.nvidia.com/compute/cuda/redist/"
root = Path("tools/cuda")
root.mkdir(parents=True, exist_ok=True)
manifest = json.load(urllib.request.urlopen(base + "redistrib_12.6.3.json"))
for key in [
    "cuda_nvml_dev",
    "cuda_cudart",
    "cuda_cccl",
    "cuda_nvtx",
    "cuda_nvcc",
    "libcublas",
]:
    item = manifest[key]["windows-x86_64"]
    dest = root / (key + ".zip")
    if not dest.exists():
        subprocess.run(
            [
                "curl.exe",
                "-fsSL",
                "--retry",
                "3",
                base + item["relative_path"],
                "-o",
                str(dest),
            ],
            check=True,
        )
    with dest.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(key)
    with zipfile.ZipFile(dest) as z:
        for entry in z.infolist():
            parts = Path(entry.filename).parts[1:]
            if (
                entry.is_dir()
                or not parts
                or parts[0] not in ("include", "bin", "lib", "nvvm", "extras")
            ):
                continue
            path = root.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as f, path.open("wb") as out:
                shutil.copyfileobj(f, out)
    print(key, flush=True)
