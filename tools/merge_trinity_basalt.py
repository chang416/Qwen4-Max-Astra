# Qwen4-Max-Astra (Formosa Edition) — Pure-CPU FP32 TSV-M + DAQ LoRA-to-Basalt Merger
"""Surgically fuse multiple pure-Dense LoRA adapters (Safetensors or GGUF) in FP32 into a
Basalt v2 (.basalt) Qwen4-35B-A3B pack without touching NVFP4 routed experts or head_i8.

Features:
  - Exact PEFT rsLoRA (`alpha / sqrt(r)`), `alpha_pattern`, and `rank_pattern` support.
  - Exact Qwen4 Gated DeltaNet (GDN) V-head permutations matching Basalt checkpoint.py.
  - Architecture-aware protection masks:
      * `--heretic-damping`  : protects L18..39 Heretic v3 refusal-removal writers (keeps 0% refusal).
      * `--qsa-damping`      : damps the 10 QSA full-attention layers (L3,7,...,39).
      * `--gdn-gate-damping` : protects BF16 GDN forget gates (`ssm_alpha`/`ssm_beta`) for 192K+ stability.
      * `--edge-decay`       : optional cosine decay on bottom (L0..5) and top (L37..39) layers.
  - `--merge-mode tsv`: TSV-M polar orthogonalization of low-rank subspaces via fast QR-based thin SVD.
  - `--daq`: 21-point Delta-Aware per-row int8 scale line-search preserving base MSE & delta cosine direction.
  - Single-pass FP32 merge from base pack (zero chained int8 drift) + full SHA-256 section verification.

Example (reproducing Qwen4-35B-Max-Astra-TW-Uncensored.basalt):
  python tools/merge_trinity_basalt.py \
      --basalt-tools-dir /path/to/basalt/src/tools \
      --base Swift-Qwen4-35B-A3B-Heretic-NVFP4-Multilingual-Fix.basalt \
      --out Qwen4-35B-Max-Astra-TW-Uncensored.basalt \
      --lora loras/fable5_adapter.safetensors:1.0 \
      --lora loras/pi_v4_adapter.safetensors:0.5 \
      --lora loras/memcit_m6_adapter.safetensors:0.45 \
      --merge-mode tsv --heretic-damping 0.20 --qsa-damping 0.65 --gdn-gate-damping 0.25 --daq
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path
import numpy as np

HF_MAP = {
    "linear_attn.in_proj_qkv": ("attn_qkv.weight", "vrows"),
    "linear_attn.in_proj_z": ("attn_gate.weight", "zrows"),
    "linear_attn.out_proj": ("ssm_out.weight", "vcols"),
    "linear_attn.in_proj_a": ("ssm_alpha.weight", "heads"),
    "linear_attn.in_proj_b": ("ssm_beta.weight", "heads"),
    "self_attn.q_proj": ("attn_q.weight", "id"),
    "self_attn.k_proj": ("attn_k.weight", "id"),
    "self_attn.v_proj": ("attn_v.weight", "id"),
    "self_attn.o_proj": ("attn_output.weight", "id"),
    "mlp.shared_expert.gate_proj": ("ffn_gate_shexp.weight", "id"),
    "mlp.shared_expert.up_proj": ("ffn_up_shexp.weight", "id"),
    "mlp.shared_expert.down_proj": ("ffn_down_shexp.weight", "id"),
}

# The 44 OS-Software Heretic v3 refusal-removal writers (L18..39 out_proj/o_proj + shared_expert.down_proj)
HERETIC_WRITERS = set()
for _L in range(18, 40):
    HERETIC_WRITERS.add(f"blk.{_L}.ffn_down_shexp.weight")
    HERETIC_WRITERS.add(f"blk.{_L}.ssm_out.weight")
    HERETIC_WRITERS.add(f"blk.{_L}.attn_output.weight")

QSA_SUFFIXES = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")
GDN_GATE_SUFFIXES = ("ssm_alpha.weight", "ssm_beta.weight")


def bf16_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return u16.view(np.float32).reshape(shape)


def f32_to_bf16(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16).tobytes()


def _match_pattern_dict(pat_dict: dict, module_key: str):
    if not pat_dict:
        return None
    if module_key in pat_dict:
        return pat_dict[module_key]
    for pat, val in pat_dict.items():
        if module_key.endswith(pat) or re.search(pat, module_key):
            return val
    return None


def load_safetensors_factors(
    path: Path, user_scale: float, idx_vrows, idx_zrows, idx_vcols, idx_heads
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {gguf_tensor_name: (B_eff, A_eff)} where dW = B_eff @ A_eff (already permuted & scaled)."""
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
        base = 8 + n
        meta = hdr.pop("__metadata__", {})

        cfg_candidates = [
            path.parent / (path.stem.replace("_adapter", "_config") + ".json"),
            path.parent / "adapter_config.json",
        ]
        cfg = {}
        for cp in cfg_candidates:
            if cp.exists():
                cfg = json.loads(cp.read_text(encoding="utf-8"))
                break
        default_alpha = float(cfg["lora_alpha"]) if "lora_alpha" in cfg else (float(meta["alpha"]) if "alpha" in meta else None)
        use_rslora = bool(cfg.get("use_rslora", False))
        alpha_pat = cfg.get("alpha_pattern") or {}

        def read_t(k: str) -> np.ndarray:
            v = hdr[k]
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            dt = v["dtype"]
            if dt == "BF16":
                return bf16_to_f32(raw, tuple(v["shape"]))
            if dt == "F16":
                return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(v["shape"])
            if dt == "F32":
                return np.frombuffer(raw, dtype=np.float32).astype(np.float32).reshape(v["shape"])
            raise RuntimeError(f"Unsupported dtype {dt} for {k}")

        factors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for k in hdr:
            if ".lora_A" not in k:
                continue
            bk = k.replace(".lora_A", ".lora_B")
            if bk not in hdr:
                continue
            m = re.search(r"layers\.(\d+)\.(.+?)\.lora_A", k)
            if not m:
                continue
            L = int(m.group(1))
            kind = m.group(2)
            if kind not in HF_MAP:
                continue
            gg_suffix, perm = HF_MAP[kind]
            mod_key = k.split(".lora_A")[0]
            if mod_key.startswith("base_model.model."):
                mod_key = mod_key[len("base_model.model."):]

            A = read_t(k)
            B = read_t(bk)
            r = A.shape[0]
            pat_alpha = _match_pattern_dict(alpha_pat, mod_key)
            eff_alpha = float(pat_alpha) if pat_alpha is not None else (default_alpha if default_alpha is not None else float(r))
            denom = math.sqrt(float(r)) if use_rslora else float(r)
            scale = (eff_alpha / denom) * user_scale

            B_eff = B * scale
            A_eff = A
            if perm == "vrows":
                B_eff = B_eff[idx_vrows]
            elif perm == "zrows":
                B_eff = B_eff[idx_zrows]
            elif perm == "vcols":
                A_eff = A_eff[:, idx_vcols]
            elif perm == "heads":
                B_eff = B_eff[idx_heads]
            factors[f"blk.{L}.{gg_suffix}"] = (B_eff, A_eff)
        print(f"  [{path.name}] rslora={use_rslora}, default_alpha={default_alpha}, tensors={len(factors)}", flush=True)
        return factors


def load_gguf_factors(GR, path: Path, user_scale: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    gf = GR.GGUFFile(str(path))
    alpha = float(gf.metadata.get("adapter.lora.alpha", 16.0))
    by_name = {t.name: t for t in (gf.tensors.values() if isinstance(gf.tensors, dict) else gf.tensors)}

    def read_t(ti) -> np.ndarray:
        with path.open("rb") as f:
            f.seek(gf.data_start + ti.offset)
            rows, cols = ti.shape[1], ti.shape[0]
            if ti.type_name == "F16":
                return np.frombuffer(f.read(rows * cols * 2), dtype=np.float16).astype(np.float32).reshape(rows, cols)
            if ti.type_name == "F32":
                return np.frombuffer(f.read(rows * cols * 4), dtype=np.float32).reshape(rows, cols)
            if ti.type_name == "BF16":
                return bf16_to_f32(f.read(rows * cols * 2), (rows, cols))
            raise RuntimeError(f"Unsupported GGUF LoRA type {ti.type_name}")

    factors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, ti_a in by_name.items():
        if not name.endswith(".lora_a"):
            continue
        base = name[:-7]
        ti_b = by_name.get(base + ".lora_b")
        if ti_b is None:
            continue
        A = read_t(ti_a)
        B = read_t(ti_b)
        r = A.shape[0]
        B_eff = B * ((alpha / float(r)) * user_scale)
        m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha)\.weight", base)
        if m:
            pref, kind = m.group(1), m.group(2)
            if kind == "attn_qkv_gate":
                factors[pref + "attn_qkv.weight"] = (B_eff[:8192], A)
                factors[pref + "attn_gate.weight"] = (B_eff[8192:], A)
            elif kind == "ssm_beta_alpha":
                factors[pref + "ssm_beta.weight"] = (B_eff[:32], A)
                factors[pref + "ssm_alpha.weight"] = (B_eff[32:], A)
        else:
            factors[base] = (B_eff, A)
    print(f"  [{path.name}] gguf alpha={alpha}, tensors={len(factors)}", flush=True)
    return factors


def thin_svd_lowrank(B: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact thin SVD of M = B @ A (m x r @ r x n) in O((m+n)*r^2) via reduced QR."""
    Qb, Rb = np.linalg.qr(B.astype(np.float64), mode="reduced")
    Qa, Ra = np.linalg.qr(A.T.astype(np.float64), mode="reduced")
    core = Rb @ Ra.T
    Uc, S, Vct = np.linalg.svd(core, full_matrices=False)
    return Qb @ Uc, S, Qa @ Vct.T


def polar_orthogonalize(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = s > (eps * max(float(s[0]), 1e-12))
    if not np.all(keep):
        U = U[:, keep]
        Vt = Vt[keep, :]
    return U @ Vt


def merge_factors_tsv(factor_list: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """TSV-M polar orthogonal subspace merge for K>=2 LoRAs touching one dense projection."""
    if len(factor_list) == 1:
        B, A = factor_list[0]
        return (B @ A).astype(np.float32)
    Us, Ss, Vs = [], [], []
    for B, A in factor_list:
        U, S, V = thin_svd_lowrank(B, A)
        if S.size == 0 or S[0] <= 1e-12:
            continue
        keep = S > (1e-5 * S[0])
        Us.append(U[:, keep])
        Ss.append(S[keep])
        Vs.append(V[:, keep])
    if not Us:
        B0, A0 = factor_list[0]
        return np.zeros((B0.shape[0], A0.shape[1]), dtype=np.float32)
    if len(Us) == 1:
        return ((Us[0] * Ss[0][None, :]) @ Vs[0].T).astype(np.float32)
    U_cat = np.concatenate(Us, axis=1)
    V_cat = np.concatenate(Vs, axis=1)
    S_cat = np.concatenate(Ss, axis=0)
    m, n = U_cat.shape[0], V_cat.shape[0]
    if U_cat.shape[1] > min(m, n):
        out = np.zeros((m, n), dtype=np.float32)
        for B, A in factor_list:
            out += (B @ A).astype(np.float32)
        return out
    U_orth = polar_orthogonalize(U_cat)
    V_orth = polar_orthogonalize(V_cat)
    if min(U_orth.shape[1], V_orth.shape[1]) < S_cat.shape[0]:
        out = np.zeros((m, n), dtype=np.float32)
        for B, A in factor_list:
            out += (B @ A).astype(np.float32)
        return out
    return ((U_orth * S_cat[None, :]) @ V_orth.T).astype(np.float32)


def daq_i8_quantize(w0: np.ndarray, dW: np.ndarray, n_grid: int = 21, cos_weight: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Delta-Aware per-row symmetric int8 quantization via 21-point scale line-search."""
    w = (w0 + dW).astype(np.float32, copy=False)
    amax = np.max(np.abs(w), axis=1)
    s_max = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)

    best_q = np.clip(np.rint(w / s_max[:, None]), -127.0, 127.0).astype(np.int8)
    best_s = s_max.copy()

    dw_norm = np.linalg.norm(dW, axis=1) + 1e-12
    dw_active = dw_norm > 1e-7

    def row_metrics(q_cand: np.ndarray, s_cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_hat = q_cand.astype(np.float32) * s_cand[:, None]
        err = w_hat - w
        mse = np.mean(err * err, axis=1)
        rd = w_hat - w0
        rd_norm = np.linalg.norm(rd, axis=1) + 1e-12
        cos = np.clip(np.sum(rd * dW, axis=1) / (rd_norm * dw_norm), -1.0, 1.0)
        return mse, cos

    base_mse, base_cos = row_metrics(best_q, best_s)
    best_obj = base_mse * (1.0 + np.where(dw_active, cos_weight * (1.0 - base_cos), 0.0))
    mse_cap = base_mse * 1.01

    for alpha in np.linspace(0.90, 0.995, n_grid - 1, dtype=np.float32):
        s_cand = s_max * alpha
        q_cand = np.clip(np.rint(w / s_cand[:, None]), -127.0, 127.0).astype(np.int8)
        mse, cos = row_metrics(q_cand, s_cand)
        obj = mse * (1.0 + np.where(dw_active, cos_weight * (1.0 - cos), 0.0))
        better = (mse <= mse_cap) & (obj < best_obj)
        if np.any(better):
            best_obj = np.where(better, obj, best_obj)
            best_q[better] = q_cand[better]
            best_s[better] = s_cand[better]
    return best_q, best_s


def parse_dense_index(raw: bytes) -> dict[str, tuple[int, int, int, int, int]]:
    out = {}
    for line in raw.decode("utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        name = parts[0]
        dtype, off, nbytes, ne0, ne1 = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[7]), int(parts[8])
        if nbytes > 0:
            out[name] = (dtype, off, nbytes, ne0, ne1)
    return out


def sha256_range(f, off: int, sz: int) -> bytes:
    h = hashlib.sha256()
    f.seek(off)
    rem = sz
    while rem > 0:
        b = f.read(min(32 << 20, rem))
        if not b:
            break
        h.update(b)
        rem -= len(b)
    return h.digest()


def edge_layer_mult(layer_idx: int) -> float:
    if layer_idx <= 5:
        return 0.50 + 0.50 * 0.5 * (1.0 - math.cos(math.pi * layer_idx / 5.0))
    if layer_idx >= 37:
        return 1.0 - 0.15 * (layer_idx - 36)
    return 1.0


def main():
    ap = argparse.ArgumentParser(description="Qwen4-Max-Astra FP32 TSV-M + DAQ LoRA-to-Basalt Merger")
    ap.add_argument("--basalt-tools-dir", required=True, type=Path, help="Path to Basalt repo's src/tools directory")
    ap.add_argument("--base", required=True, type=Path, help="Base .basalt model file (never modified in place)")
    ap.add_argument("--out", type=Path, help="Output .basalt model path")
    ap.add_argument("--lora", action="append", default=[], help="LoRA adapter path:scale (repeatable)")
    ap.add_argument("--merge-mode", choices=("linear", "tsv"), default="tsv")
    ap.add_argument("--heretic-damping", type=float, default=0.20, help="Multiplier on 44 Heretic L18..39 writers")
    ap.add_argument("--qsa-damping", type=float, default=0.65, help="Multiplier on 10 QSA full-attention layers")
    ap.add_argument("--gdn-gate-damping", type=float, default=0.25, help="Multiplier on BF16 ssm_alpha/ssm_beta")
    ap.add_argument("--edge-decay", action="store_true", help="Apply cosine decay on L0..5 and L37..39")
    ap.add_argument("--daq", action="store_true", help="Enable 21-point DAQ per-row int8 scale line-search")
    ap.add_argument("--winsor", type=float, default=0.0, help="Optional quantile clip on |dW| (e.g. 0.999)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(args.basalt_tools_dir))
    sys.path.insert(0, str(args.basalt_tools_dir / "convert"))
    import checkpoint as C
    import gguf_reader as GR
    import model_file as MF
    import model_sections as S

    # Qwen4-35B-A3B exact GDN geometry: k_heads=16, v_heads=32, head=128
    K_HEADS, V_HEADS, HEAD = 16, 32, 128
    idx_vrows = S.gdn_index(2 * K_HEADS * HEAD + V_HEADS * HEAD, 2 * K_HEADS * HEAD, V_HEADS, K_HEADS, HEAD)
    idx_zrows = S.gdn_index(V_HEADS * HEAD, 0, V_HEADS, K_HEADS, HEAD)
    idx_vcols = idx_zrows
    idx_heads = S.gdn_block_source(V_HEADS, K_HEADS)

    t0 = time.time()
    m = MF.ModelFile(str(args.base))
    meta = json.loads(m.read("meta"))
    di8_recs = meta["dense_i8"]["tensors"]
    assert meta["dense_i8"].get("scale") == "fp32"
    di8_off, di8_sz = m.section("dense_i8")
    dense_off, dense_sz = m.section("dense")
    dense_map = parse_dense_index(m.read("dense.index"))

    if args.self_test:
        rng = np.random.default_rng(42)
        B1, A1 = rng.standard_normal((128, 8)).astype(np.float32) * 0.01, rng.standard_normal((8, 64)).astype(np.float32) * 0.01
        B2, A2 = rng.standard_normal((128, 8)).astype(np.float32) * 0.01, rng.standard_normal((8, 64)).astype(np.float32) * 0.01
        M_tsv = merge_factors_tsv([(B1, A1), (B2, A2)])
        assert M_tsv.shape == (128, 64) and np.all(np.isfinite(M_tsv))
        with args.base.open("rb") as f:
            g = next(iter(di8_recs.keys()))
            rec = di8_recs[g]
            k, n = rec["in"], rec["out"]
            f.seek(di8_off + rec["offset"])
            c0 = np.frombuffer(f.read(k * n), dtype=np.int8).reshape(n, k)
            f.seek(di8_off + rec["scales_offset"])
            s0 = np.frombuffer(f.read(n * 4), dtype=np.float32)
            w0 = c0.astype(np.float32) * s0[:, None]
            c_id, s_id = C.i8_quantize(w0, "fp32")
            assert np.array_equal(c0, c_id) and np.array_equal(s0, s_id), "Roundtrip bitwise check failed"
            print(f"SELF-TEST PASS | TSV ok | Bitwise dense_i8 roundtrip verified on {g}")
        return

    assert args.out is not None
    by_tensor: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for spec in args.lora:
        p_str, _, s_str = spec.rpartition(":")
        p = Path(p_str)
        sc = float(s_str)
        print(f"Loading LoRA {p.name} (scale={sc})...", flush=True)
        facs = (load_gguf_factors(GR, p, sc) if p.suffix == ".gguf"
                else load_safetensors_factors(p, sc, idx_vrows, idx_zrows, idx_vcols, idx_heads))
        for k, pair in facs.items():
            by_tensor.setdefault(k, []).append(pair)

    combined: dict[str, np.ndarray] = {}
    tsv_used = 0
    for g, flist in sorted(by_tensor.items()):
        if args.merge_mode == "tsv" and len(flist) >= 2:
            dW = merge_factors_tsv(flist)
            tsv_used += 1
        else:
            dW = np.zeros((flist[0][0].shape[0], flist[0][1].shape[1]), dtype=np.float32)
            for B, A in flist:
                dW += (B @ A).astype(np.float32)

        mult = 1.0
        m_blk = re.match(r"blk\.(\d+)\.(.+)", g)
        if m_blk:
            L, suf = int(m_blk.group(1)), m_blk.group(2)
            if args.edge_decay:
                mult *= edge_layer_mult(L)
            if suf in QSA_SUFFIXES and args.qsa_damping < 1.0:
                mult *= args.qsa_damping
            if suf in GDN_GATE_SUFFIXES and args.gdn_gate_damping < 1.0:
                mult *= args.gdn_gate_damping
        if g in HERETIC_WRITERS and args.heretic_damping < 1.0:
            mult *= args.heretic_damping
        if mult != 1.0:
            dW *= np.float32(mult)
        if args.winsor > 0.0 and dW.size > 0:
            cap = float(np.quantile(np.abs(dW), args.winsor))
            if cap > 0.0:
                np.clip(dW, -cap, cap, out=dW)
        combined[g] = dW

    print(
        f"Prepared {len(combined)} tensors (mode={args.merge_mode}, tsv_merged={tsv_used}, "
        f"heretic={args.heretic_damping}, qsa={args.qsa_damping}, gdn_gate={args.gdn_gate_damping}, daq={args.daq})",
        flush=True,
    )

    tmp = Path(str(args.out) + ".partial")
    print(f"Copying base pack -> {tmp.name} ...", flush=True)
    shutil.copyfile(args.base, tmp)

    di8_patched, dense_patched = 0, 0
    rel_norms, cos_list = [], []
    with tmp.open("r+b") as f:
        for g, dW in sorted(combined.items()):
            if g in di8_recs:
                rec = di8_recs[g]
                k, n = rec["in"], rec["out"]
                assert dW.shape == (n, k), f"{g}: dW {dW.shape} != pack ({n}, {k})"
                f.seek(di8_off + rec["offset"])
                c0 = np.frombuffer(f.read(k * n), dtype=np.int8).reshape(n, k)
                f.seek(di8_off + rec["scales_offset"])
                s0 = np.frombuffer(f.read(n * 4), dtype=np.float32)
                w0 = c0.astype(np.float32) * s0[:, None]
                rel_norms.append(float(np.linalg.norm(dW) / (np.linalg.norm(w0) + 1e-12)))
                c1, s1 = daq_i8_quantize(w0, dW) if args.daq else C.i8_quantize(w0 + dW, "fp32")
                w1 = c1.astype(np.float32) * s1[:, None]
                rd = w1 - w0
                cos_list.append(float(np.sum(rd * dW) / (np.linalg.norm(rd) * np.linalg.norm(dW) + 1e-12)))
                f.seek(di8_off + rec["offset"])
                f.write(np.ascontiguousarray(c1, dtype=np.int8).tobytes())
                f.seek(di8_off + rec["scales_offset"])
                f.write(np.ascontiguousarray(s1, dtype="<f4").tobytes())
                di8_patched += 1
            elif g in dense_map:
                dtype, off, nbytes, ne0, ne1 = dense_map[g]
                assert dtype == 4, f"Expected BF16 (4) for {g}, got {dtype}"
                assert dW.shape == (ne1, ne0), f"{g}: dW {dW.shape} != dense ({ne1}, {ne0})"
                f.seek(dense_off + off)
                w0 = bf16_to_f32(f.read(nbytes), (ne1, ne0))
                rel_norms.append(float(np.linalg.norm(dW) / (np.linalg.norm(w0) + 1e-12)))
                f.seek(dense_off + off)
                f.write(f32_to_bf16(w0 + dW))
                dense_patched += 1

        f.flush()
        os.fsync(f.fileno())

        updated_secs = {}
        if di8_patched:
            updated_secs[b"dense_i8"] = sha256_range(f, di8_off, di8_sz)
        if dense_patched:
            updated_secs[b"dense"] = sha256_range(f, dense_off, dense_sz)

        f.seek(0)
        head = bytearray(f.read(MF.HEADER_BYTES))
        _, _, count, _, _ = MF.HEADER.unpack_from(head, 0)
        for i in range(count):
            at = MF.HEADER.size + i * MF.ENTRY.size
            nm, o, sz, dg, pad = MF.ENTRY.unpack_from(head, at)
            key = nm.rstrip(b"\0")
            if key in updated_secs:
                MF.ENTRY.pack_into(head, at, nm, o, sz, updated_secs[key], pad)
        f.seek(0)
        f.write(head)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, args.out)
    m2 = MF.ModelFile(str(args.out))
    for sec in ("dense_i8", "dense", "meta", "head_i8"):
        assert m2.verify(sec), f"SHA-256 verify failed for {sec}"
    mean_cos = float(np.mean(cos_list)) if cos_list else 1.0
    print(
        f"DONE -> {args.out.name} in {time.time() - t0:.1f}s | di8={di8_patched}, dense={dense_patched} "
        f"| mean ||dW||/||W||={np.mean(rel_norms):.4%} (max={np.max(rel_norms):.4%}) | delta-cos={mean_cos:.4f} | verify=PASS",
        flush=True,
    )


if __name__ == "__main__":
    main()
