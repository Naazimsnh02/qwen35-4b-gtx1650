"""Build a mixed GGUF from two quantizations of the same MTP revision.
Copy selected prequantized tensors without requantizing them again.
"""

import struct
import sys
from pathlib import Path

import gguf

base = gguf.GGUFReader("models/Qwen3.5-4B-head4.gguf")
donor = gguf.GGUFReader("models/MTP-Qwen3.5-4B-Q4_K_M.gguf")
name = sys.argv[1] if len(sys.argv) > 1 else "mixed"
if name not in ("mixed", "down", "mlp", "balanced"):
    raise ValueError(name)
out = Path(f"models/Qwen3.5-4B-{name}.gguf")
if out.exists():
    raise FileExistsError(out)
header = bytearray(base.data[: base.data_offset])
donors = {t.name: t for t in donor.tensors}
offset = 0
selected = []
for t in base.tensors:
    d = donors[t.name]
    assert list(t.shape) == list(d.shape) + [1] * (len(t.shape) - len(d.shape))
    if t.tensor_type.name == "F32" and t.data.tobytes() != d.data.tobytes():
        raise ValueError(t.name)
    use = d.tensor_type.name == "Q6_K" and t.name.endswith(
        (".attn_qkv.weight", ".attn_v.weight")
    )
    if name == "down":
        use = t.name.endswith(".ffn_down.weight")
    if name == "mlp":
        use = t.name.endswith(
            (".ffn_down.weight", ".ffn_gate.weight", ".ffn_up.weight")
        )
    if name == "balanced":
        use = t.name.startswith("blk.") and not t.name.endswith(
            (".ffn_gate.weight", ".ffn_up.weight")
        )
    src = d if use else t
    if use:
        print(t.name, src.tensor_type.name)
    pos = int(t.field.offset) + sum(part.nbytes for part in t.field.parts[:4])
    assert struct.unpack_from("<IQ", header, pos) == (
        t.tensor_type.value,
        t.data_offset - base.data_offset,
    )
    struct.pack_into("<IQ", header, pos, src.tensor_type.value, offset)
    selected.append(src)
    offset += src.n_bytes
    assert offset % base.alignment == 0
tmp = out.with_suffix(".part")
with tmp.open("xb") as f:
    f.write(header)
    for t in selected:
        f.write(memoryview(t.data).cast("B"))
assert tmp.stat().st_size == offset + base.data_offset
tmp.rename(out)
