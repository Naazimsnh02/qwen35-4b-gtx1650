import subprocess
import sys
from pathlib import Path

source = "models/MTP-Qwen3.5-4B-Q4_0.gguf"
kind = sys.argv[1] if len(sys.argv) > 1 else "head4"
if kind == "khead":
    source = source.replace("Q4_0", "Q4_K_M")
dtype = {"khead": "Q4_0", "head4": "Q4_0", "head5": "Q5_0", "head41": "Q4_1"}[kind]
target = f"models/Qwen3.5-4B-{kind}.gguf"
args = [
    "tools/llama-quantize.exe",
    "--allow-requantize",
    "--token-embedding-type",
    dtype,
    "--output-tensor-type",
    dtype,
]
for rule in [
    "ssm_alpha=f32",
    "ssm_beta=f32",
    "ssm_out=q5_k",
    "nextn.eh_proj=q8_0",
    r"blk\.(0|1|2|3)\.ffn_down=q4_1",
]:
    if kind == "khead" and "ffn_down" in rule:
        continue
    args.extend(["--tensor-type", rule])
args.extend([source, target, "Q4_K_M" if kind == "khead" else "Q4_0", "4"])
dry = subprocess.check_output(
    [args[0], "--dry-run", *args[1:]], stderr=subprocess.STDOUT, text=True
)
changes = [line for line in dry.splitlines() if "MiB ->" in line]
print(*changes, sep="\n", flush=True)
if len(changes) != 1 or "token_embd.weight" not in changes[0]:
    raise RuntimeError("Unexpected tensor changes")
if not Path(target).exists():
    with open(f"results/{kind}.log", "wb") as log:
        tmp = Path(target).with_suffix(".part")
        args[-3] = str(tmp)
        subprocess.run(args, stdout=log, stderr=log, check=True)
        tmp.rename(target)
