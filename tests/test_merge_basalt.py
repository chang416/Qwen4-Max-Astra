# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
# ─── How to run ───
# python tests/test_merge_basalt.py /path/to/basalt/tools
"""Merge a tiny v2 pack with a real checkout of either Basalt 0.7.3 or 0.8.0."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MERGER = Path(__file__).resolve().parents[1] / "tools" / "merge_trinity_basalt.py"
HEADER = struct.Struct("<8sIIQ40s")
ENTRY = struct.Struct("<64sQQ32s16s")


def v2_pack(dense: bytes) -> bytes:
    """Build the wire image independently of the installed Basalt tools."""
    sections = {
        "meta": b'{"dense_i8":{"scale":"fp32","tensors":{}}}',
        "dense_i8": b"unchanged",
        "dense.index": b"blk.0.ffn_up_shexp.weight 0 4 0 4 0 0 2 1\n",
        "dense": dense,
        "head_i8": b"original head",
        "experts": b"original experts",
    }
    pack = bytearray(65536)
    for i, (name, data) in enumerate(sections.items()):
        ENTRY.pack_into(pack, HEADER.size + i * ENTRY.size, name.encode(), len(pack),
                        len(data), hashlib.sha256(data).digest(), b"")
        pack.extend(data)
    HEADER.pack_into(pack, 0, b"BASALTMF", 2, len(sections), len(pack), b"")
    return bytes(pack)


def check_merge(tools: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base.basalt"
        adapter = Path(td) / "adapter.safetensors"
        out = Path(td) / "merged.basalt"
        original = v2_pack(struct.pack("<HH", 0x3f80, 0x4000))  # BF16 [1, 2]
        _ = base.write_bytes(original)
        prefix = "model.layers.0.mlp.shared_expert.up_proj"
        header = json.dumps({
            f"{prefix}.lora_A.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]},
            f"{prefix}.lora_B.weight": {"dtype": "F32", "shape": [1, 1], "data_offsets": [8, 12]},
        }).encode()
        header += b" " * (-len(header) % 8)
        _ = adapter.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<fff", 1, 2, 2))
        _ = subprocess.run(
            [sys.executable, str(MERGER), "--basalt-tools-dir", str(tools), "--base",
             str(base), "--out", str(out), "--lora", str(adapter)],
            check=True, timeout=60,
        )
        assert base.read_bytes() == original
        # Only the BF16 values [3, 6] and their section digest may change.
        assert out.read_bytes() == v2_pack(struct.pack("<HH", 0x4040, 0x40c0))


if __name__ == "__main__":
    check_merge(Path(sys.argv[1]))
