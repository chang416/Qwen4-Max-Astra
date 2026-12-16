# Qwen4-Max-Astra — shared LoRA-merge math used by both the Basalt and the HF/GGUF mergers.
"""Pure numpy helpers shared by `merge_trinity_basalt.py` and `merge_trinity_hf.py`.

Everything here works in the Hugging Face (PEFT) tensor layout. Format-specific
permutations (e.g. Basalt's Gated-DeltaNet V-head order) are applied by the callers.
"""
from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- dtype helpers


def bf16_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return u16.view(np.float32).reshape(shape)


def f32_to_bf16(x: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 (matches torch's .to(torch.bfloat16))."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16).tobytes()


def decode_tensor(raw: bytes, dtype: str, shape) -> np.ndarray:
    shape = tuple(shape)
    if dtype == "BF16":
        return bf16_to_f32(raw, shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(shape)
    raise RuntimeError(f"Unsupported safetensors dtype {dtype}")


def encode_tensor(x: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        return f32_to_bf16(x)
    if dtype == "F16":
        return np.ascontiguousarray(x, dtype="<f2").tobytes()
    if dtype == "F32":
        return np.ascontiguousarray(x, dtype="<f4").tobytes()
    raise RuntimeError(f"Unsupported safetensors dtype {dtype}")


# ---------------------------------------------------------------- safetensors


def read_safetensors_header(path: Path) -> tuple[dict, dict, int]:
    """Return (tensors, metadata, data_start) without reading any tensor data."""
    with Path(path).open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    meta = hdr.pop("__metadata__", {}) or {}
    return hdr, meta, 8 + n


# ---------------------------------------------------------------- CLI helpers


def parse_lora_spec(spec: str) -> tuple[Path, float]:
    """`path[:scale]` -> (Path, scale). Safe for Windows drive letters (C:\\...)."""
    head, sep, tail = spec.rpartition(":")
    if sep and head and not re.fullmatch(r"[A-Za-z]", head):
        try:
            return Path(head), float(tail)
        except ValueError:
            pass
    return Path(spec), 1.0


# ---------------------------------------------------------------- PEFT LoRA loading

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")


def canonical_module(key: str) -> str:
    """Normalise a module path across PEFT / HF / pilot-LoRA spellings.

    `base_model.model.model.language_model.layers.7.self_attn.q_proj` -> `layers.7.self_attn.q_proj`
    `model.layers.7.self_attn.q_proj`                                 -> `layers.7.self_attn.q_proj`
    `base_model.model.lm_head`                                        -> `lm_head`
    Anything under `mtp.` or `visual` keeps its full path so it never aliases a text layer.
    """
    k = key
    for pref in ("base_model.model.",):
        if k.startswith(pref):
            k = k[len(pref):]
    if k.endswith(".weight"):
        k = k[: -len(".weight")]
    if k.startswith("mtp.") or ".visual." in f".{k}" or k.startswith("visual."):
        return k
    m = _LAYER_RE.search(k)
    if m:
        return f"layers.{int(m.group(1))}.{m.group(2)}"
    for pref in ("model.language_model.", "model.", "language_model."):
        if k.startswith(pref):
            return k[len(pref):]
    return k


def _match_pattern(pat_dict: dict, module_key: str):
    """PEFT-style lookup: exact key, then `.*\\.{pattern}$` regex match."""
    if not pat_dict:
        return None
    if module_key in pat_dict:
        return pat_dict[module_key]
    for pat, val in pat_dict.items():
        if re.fullmatch(rf"(?:.*\.)?{pat}", module_key):
            return val
    return None


def find_adapter_config(path: Path) -> Path | None:
    for cp in (
        path.parent / (path.stem.replace("_adapter", "_config") + ".json"),
        path.parent / "adapter_config.json",
    ):
        if cp != path and cp.exists():
            return cp
    return None


def load_peft_factors(path: Path, user_scale: float, log=print) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {canonical_module: (B_eff, A)} with dW = B_eff @ A in HF (out, in) layout.

    Honours PEFT `lora_alpha`, `use_rslora`, `alpha_pattern`; falls back to the
    safetensors `__metadata__["alpha"]` (pilot_lora_v1 adapters such as Fable-5), then to r.
    """
    path = Path(path)
    hdr, meta, data_start = read_safetensors_header(path)
    cfg_path = find_adapter_config(path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else {}
    if "lora_alpha" in cfg:
        default_alpha = float(cfg["lora_alpha"])
    elif "alpha" in meta:
        default_alpha = float(meta["alpha"])
    else:
        default_alpha = None
    use_rslora = bool(cfg.get("use_rslora", False))
    alpha_pat = cfg.get("alpha_pattern") or {}

    factors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with path.open("rb") as f:

        def read_t(k: str) -> np.ndarray:
            v = hdr[k]
            a, b = v["data_offsets"]
            f.seek(data_start + a)
            return decode_tensor(f.read(b - a), v["dtype"], v["shape"])

        for k in hdr:
            if ".lora_A" not in k:
                continue
            bk = k.replace(".lora_A", ".lora_B")
            if bk not in hdr:
                continue
            raw_mod = k.split(".lora_A")[0]
            peft_mod = raw_mod[len("base_model.model."):] if raw_mod.startswith("base_model.model.") else raw_mod
            A = read_t(k)
            B = read_t(bk)
            r = A.shape[0]
            pat_alpha = _match_pattern(alpha_pat, peft_mod)
            eff_alpha = float(pat_alpha) if pat_alpha is not None else (default_alpha if default_alpha is not None else float(r))
            denom = math.sqrt(float(r)) if use_rslora else float(r)
            scale = (eff_alpha / denom) * user_scale
            factors[canonical_module(raw_mod)] = (B * np.float32(scale), A)
    log(f"  [{path.name}] rslora={use_rslora}, default_alpha={default_alpha}, "
        f"config={cfg_path.name if cfg_path else '-'}, modules={len(factors)}")
    return factors


# ---------------------------------------------------------------- TSV-M merge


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


def linear_sum(factor_list: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    B0, A0 = factor_list[0]
    out = np.zeros((B0.shape[0], A0.shape[1]), dtype=np.float32)
    for B, A in factor_list:
        out += (B @ A).astype(np.float32)
    return out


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
        return linear_sum(factor_list)
    U_orth = polar_orthogonalize(U_cat)
    V_orth = polar_orthogonalize(V_cat)
    if min(U_orth.shape[1], V_orth.shape[1]) < S_cat.shape[0]:
        return linear_sum(factor_list)
    return ((U_orth * S_cat[None, :]) @ V_orth.T).astype(np.float32)


# ---------------------------------------------------------------- protection masks

HERETIC_LAYERS = range(18, 40)
HERETIC_KINDS = ("self_attn.o_proj", "linear_attn.out_proj", "mlp.shared_expert.down_proj")
QSA_KINDS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
GDN_GATE_KINDS = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")


def edge_layer_mult(layer_idx: int) -> float:
    if layer_idx <= 5:
        return 0.50 + 0.50 * 0.5 * (1.0 - math.cos(math.pi * layer_idx / 5.0))
    if layer_idx >= 37:
        return 1.0 - 0.15 * (layer_idx - 36)
    return 1.0


def protection_multiplier(canon: str, heretic: float, qsa: float, gdn_gate: float, edge_decay: bool) -> float:
    """Damping factor applied to the merged Trinity delta of one canonical module."""
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", canon)
    if not m:
        return 1.0
    L, kind = int(m.group(1)), m.group(2)
    mult = 1.0
    if edge_decay:
        mult *= edge_layer_mult(L)
    if kind in QSA_KINDS:
        mult *= qsa
    if kind in GDN_GATE_KINDS:
        mult *= gdn_gate
    if L in HERETIC_LAYERS and kind in HERETIC_KINDS:
        mult *= heretic
    return mult
