"""End-to-end test of tools/merge_trinity_hf.py on a tiny synthetic Qwen4-style checkpoint.

Builds a 2-shard BF16 checkpoint with Qwen4 tensor names (text layers, MTP, vision),
three PEFT adapters in the three real-world spellings (PEFT, pilot_lora_v1, rsLoRA with
alpha_pattern) plus an lm_head base-lora, runs the merger and checks every tensor against
an independent numpy reference. Run: python tests/test_merge_hf.py
"""
from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import merge_trinity_hf as M  # noqa: E402
from astra_merge_core import (  # noqa: E402
    bf16_to_f32,
    canonical_module,
    f32_to_bf16,
    merge_factors_tsv,
    parse_lora_spec,
    protection_multiplier,
)

HID, QDIM, KV, INTER, VOCAB = 32, 64, 16, 24, 50
rng = np.random.default_rng(7)


def write_st(path: Path, tensors: dict[str, tuple[str, np.ndarray]], meta: dict | None = None) -> None:
    hdr, blobs, off = {}, [], 0
    for name, (dtype, arr) in tensors.items():
        raw = f32_to_bf16(arr) if dtype == "BF16" else np.ascontiguousarray(arr, dtype="<f4").tobytes()
        hdr[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    if meta:
        hdr["__metadata__"] = meta
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def read_st(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        out = {}
        for k, v in hdr.items():
            a, b = v["data_offsets"]
            f.seek(8 + n + a)
            out[k] = bf16_to_f32(f.read(b - a), tuple(v["shape"]))
        return out


def bf16_round(x: np.ndarray) -> np.ndarray:
    return bf16_to_f32(f32_to_bf16(x), x.shape)


def build_base(d: Path) -> dict[str, np.ndarray]:
    P = "model.language_model."
    shapes = {
        # L18 is a QSA full-attention layer inside the Heretic range; L19 is a GDN layer
        f"{P}layers.18.self_attn.q_proj.weight": (QDIM, HID),
        f"{P}layers.18.self_attn.o_proj.weight": (HID, QDIM),
        f"{P}layers.18.mlp.shared_expert.down_proj.weight": (HID, INTER),
        f"{P}layers.19.linear_attn.in_proj_a.weight": (4, HID),
        f"{P}layers.19.linear_attn.out_proj.weight": (HID, QDIM),
        f"{P}layers.2.mlp.shared_expert.up_proj.weight": (INTER, HID),
        f"{P}layers.2.mlp.experts.down_proj": (4, HID, INTER),
        f"{P}layers.2.linear_attn.norm.weight": (HID,),
        "lm_head.weight": (VOCAB, HID),
        "mtp.layers.0.self_attn.q_proj.weight": (QDIM, HID),
        "model.visual.blocks.0.attn.qkv.weight": (3 * HID, HID),
    }
    W = {k: bf16_round(rng.standard_normal(s).astype(np.float32)) for k, s in shapes.items()}
    names = list(W)
    shard1, shard2 = names[:5], names[5:]
    write_st(d / "model-00001-of-00002.safetensors", {k: ("BF16", W[k]) for k in shard1})
    write_st(d / "model-00002-of-00002.safetensors", {k: ("BF16", W[k]) for k in shard2})
    wm = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (d / "config.json").write_text('{"model_type": "qwen4_moe"}')
    return W


def lora(r: int, out: int, inp: int) -> tuple[np.ndarray, np.ndarray]:
    return (rng.standard_normal((r, inp)).astype(np.float32) * 0.1,
            rng.standard_normal((out, r)).astype(np.float32) * 0.1)


class MergeHFTest(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            base, out, lo = td / "base", td / "out", td / "loras"
            base.mkdir(), lo.mkdir()
            W = build_base(base)
            pe = "base_model.model.model.language_model.layers."

            # 1) PEFT, lora_alpha=16, r=4 -> scale 4
            a1 = {"18.self_attn.q_proj": lora(4, QDIM, HID), "18.self_attn.o_proj": lora(4, HID, QDIM),
                  "19.linear_attn.in_proj_a": lora(4, 4, HID)}
            write_st(lo / "pi_adapter.safetensors",
                     {f"{pe}{k}.lora_{t}.weight": ("F32", ab[i]) for k, ab in a1.items() for i, t in ((0, "A"), (1, "B"))})
            (lo / "pi_config.json").write_text(json.dumps({"lora_alpha": 16, "r": 4}))
            # 2) pilot_lora_v1 spelling (model.layers.N...lora_A, alpha in metadata), BF16
            a2 = {"18.self_attn.q_proj": lora(2, QDIM, HID), "18.mlp.shared_expert.down_proj": lora(2, HID, INTER),
                  "19.linear_attn.out_proj": lora(2, HID, QDIM), "2.mlp.shared_expert.up_proj": lora(2, INTER, HID)}
            a2 = {k: (bf16_round(A), bf16_round(B)) for k, (A, B) in a2.items()}
            write_st(lo / "fable5_adapter.safetensors",
                     {f"model.layers.{k}.lora_{t}": ("BF16", ab[i]) for k, ab in a2.items() for i, t in ((0, "A"), (1, "B"))},
                     meta={"format": "pilot_lora_v1", "alpha": "8"})
            # 3) rsLoRA + alpha_pattern
            a3 = {"18.self_attn.q_proj": lora(4, QDIM, HID)}
            write_st(lo / "memcit_adapter.safetensors",
                     {f"{pe}{k}.lora_{t}.weight": ("F32", ab[i]) for k, ab in a3.items() for i, t in ((0, "A"), (1, "B"))})
            (lo / "memcit_config.json").write_text(json.dumps({
                "lora_alpha": 48.0, "r": 4, "use_rslora": True,
                "alpha_pattern": {"model.language_model.layers.18.self_attn.q_proj": 2.0}}))
            # base-lora on lm_head (Multilingual-Fix style), separate folder + adapter_config.json
            (lo / "mlfix").mkdir()
            A4, B4 = lora(3, VOCAB, HID)
            write_st(lo / "mlfix" / "adapter_model.safetensors",
                     {"base_model.model.lm_head.lora_A.weight": ("F32", A4),
                      "base_model.model.lm_head.lora_B.weight": ("F32", B4)})
            (lo / "mlfix" / "adapter_config.json").write_text(json.dumps({"lora_alpha": 3, "r": 3}))

            rc = M.main([
                "--base", str(base), "--out", str(out),
                "--base-lora", f"{lo / 'mlfix' / 'adapter_model.safetensors'}:0.8",
                "--lora", f"{lo / 'fable5_adapter.safetensors'}:1.0",
                "--lora", f"{lo / 'pi_adapter.safetensors'}:0.5",
                "--lora", f"{lo / 'memcit_adapter.safetensors'}:0.45",
            ])
            self.assertEqual(rc, 0)

            # independent reference
            scale1 = 16 / 4 * 0.5
            scale2 = 8 / 2 * 1.0
            scale3 = 2.0 / math.sqrt(4) * 0.45
            per_mod: dict[str, list] = {}
            for src, s in ((a2, scale2), (a1, scale1), (a3, scale3)):
                for k, (A, B) in src.items():
                    per_mod.setdefault(k, []).append((B * np.float32(s), A))
            got = {}
            got.update(read_st(out / "model-00001-of-00002.safetensors"))
            got.update(read_st(out / "model-00002-of-00002.safetensors"))
            P = "model.language_model.layers."
            expected = dict(W)
            for k, fl in per_mod.items():
                dW = merge_factors_tsv(fl) if len(fl) >= 2 else (fl[0][0] @ fl[0][1])
                dW = dW * protection_multiplier(f"layers.{k}", 0.20, 0.65, 0.25, False)
                expected[f"{P}{k}.weight"] = bf16_round(W[f"{P}{k}.weight"] + dW)
            expected["lm_head.weight"] = bf16_round(W["lm_head.weight"] + (B4 * np.float32(0.8)) @ A4)

            for name, ref in expected.items():
                np.testing.assert_allclose(got[name], ref, rtol=0, atol=1e-2, err_msg=name)
            # damping really applied: q_proj (QSA) delta is 0.65x the undamped TSV delta
            fl = per_mod["18.self_attn.q_proj"]
            undamped = merge_factors_tsv(fl)
            d_got = got[f"{P}18.self_attn.q_proj.weight"] - W[f"{P}18.self_attn.q_proj.weight"]
            self.assertLess(np.linalg.norm(d_got - 0.65 * undamped), 0.05 * np.linalg.norm(undamped))
            # untouched tensors are byte-identical; MTP / vision / experts never modified
            for name in ("mtp.layers.0.self_attn.q_proj.weight", "model.visual.blocks.0.attn.qkv.weight",
                         f"{P}2.mlp.experts.down_proj", f"{P}2.linear_attn.norm.weight"):
                np.testing.assert_array_equal(got[name], W[name], err_msg=name)
            man = json.loads((out / "astra_merge_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(man["tensors"]), 7)
            self.assertTrue((out / "config.json").exists())
            # base untouched
            np.testing.assert_array_equal(read_st(base / "model-00002-of-00002.safetensors")["lm_head.weight"], W["lm_head.weight"])

    def test_unmapped_module_fails(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "base").mkdir()
            build_base(td / "base")
            A, B = lora(2, HID, HID)
            write_st(td / "x_adapter.safetensors",
                     {"base_model.model.model.language_model.layers.7.self_attn.q_proj.lora_A.weight": ("F32", A),
                      "base_model.model.model.language_model.layers.7.self_attn.q_proj.lora_B.weight": ("F32", B)})
            rc = M.main(["--base", str(td / "base"), "--lora", str(td / "x_adapter.safetensors"), "--dry-run"])
            self.assertEqual(rc, 2)

    def test_helpers(self):
        self.assertEqual(parse_lora_spec(r"C:\loras\a.safetensors"), (Path(r"C:\loras\a.safetensors"), 1.0))
        self.assertEqual(parse_lora_spec(r"C:\loras\a.safetensors:0.45"), (Path(r"C:\loras\a.safetensors"), 0.45))
        self.assertEqual(parse_lora_spec("loras/a.safetensors:2"), (Path("loras/a.safetensors"), 2.0))
        self.assertEqual(canonical_module("base_model.model.model.language_model.layers.3.self_attn.q_proj"), "layers.3.self_attn.q_proj")
        self.assertEqual(canonical_module("model.layers.3.linear_attn.out_proj"), "layers.3.linear_attn.out_proj")
        self.assertEqual(canonical_module("base_model.model.lm_head"), "lm_head")
        self.assertEqual(canonical_module("mtp.layers.0.self_attn.q_proj.weight"), "mtp.layers.0.self_attn.q_proj")
        self.assertAlmostEqual(protection_multiplier("layers.20.self_attn.o_proj", 0.2, 0.65, 0.25, False), 0.13)
        self.assertAlmostEqual(protection_multiplier("layers.10.linear_attn.in_proj_b", 0.2, 0.65, 0.25, False), 0.25)
        self.assertEqual(protection_multiplier("lm_head", 0.2, 0.65, 0.25, True), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
