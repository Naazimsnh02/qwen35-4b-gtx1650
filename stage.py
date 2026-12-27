"""Stage an isolated Windows build. Originals in tools/ stay untouched."""

import shutil
from pathlib import Path

tools = Path("tools")
dest = tools / "sm75"
dest.mkdir(exist_ok=True)
for pattern in [
    "llama-server*",
    "llama-cli*",
    "llama.dll",
    "llama-common.dll",
    "mtmd.dll",
    "libomp.dll",
    "ggml.dll",
    "ggml-base.dll",
    "ggml-cpu-*.dll",
]:
    for path in tools.glob(pattern):
        if not (dest / path.name).exists():
            shutil.copy2(path, dest / path.name)
for name in ["cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"]:
    if not (dest / name).exists():
        shutil.copy2(tools / "cuda" / "bin" / name, dest / name)
backend = tools / "build" / "bin" / "ggml-cuda.dll"
if backend.exists():
    shutil.copy2(backend, dest / backend.name)
else:
    print("Staged dependencies only. Rerun after compilation.")
