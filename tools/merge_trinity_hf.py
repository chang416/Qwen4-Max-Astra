# Qwen4-Max-Astra (Formosa Edition) — FP32 TSV-M LoRA merger for Hugging Face BF16 checkpoints
"""Apply the Qwen4-Max-Astra LoRA recipe to a sharded Hugging Face BF16 checkpoint.

This is the non-Blackwell path: the output is an ordinary `safetensors` model directory
that llama.cpp's `convert_hf_to_gguf.py` can turn into a GGUF (see docs/GGUF.md).

Two kinds of adapters:
  --base-lora PATH[:SCALE]   plain linear add, no damping (e.g. the Multilingual-Fix LoRAs
                             that the CreeJee Basalt base already contains)
  --lora      PATH[:SCALE]   the Trinity adapters: TSV-M orthogonal merge + Heretic/QSA/GDN
                             protection masks, identical to merge_trinity_basalt.py

Every touched tensor is computed as  W_bf16 -> FP32 + dW_base + dW_trinity -> BF16 (RNE)
in a single pass. Untouched tensors are byte-identical to the base. Routed experts,
MTP and vision weights are never modified.

The base directory is never modified. Shards that receive no delta are copied
(or hard-linked with --link-unchanged, which saves ~100 GB on the same volume).

Example (reproduces the Qwen4-Max-Astra weights in BF16):
  python tools/merge_trinity_hf.py \
      --base ./hf/Swift-Qwen4-35B-A3B-Uncensored-Heretic \
      --out  ./hf/Qwen4-35B-Max-Astra-TW-Uncensored-BF16 \
      --base-lora ./loras/langleak/adapter_model.safetensors:1.0 \
      --base-lora ./loras/multilingual-fix/adapter_model.safetensors:0.80 \
      --lora ./loras/fable5_adapter.safetensors:1.0 \
      --lora ./loras/pi_v4_adapter.safetensors:0.5 \
      --lora ./loras/memcit_m6_adapter.safetensors:0.45 \
      --merge-mode tsv --heretic-damping 0.20 --qsa-damping 0.65 --gdn-gate-damping 0.25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from astra_merge_core import (  # noqa: E402
    canonical_module,
    decode_tensor,
    encode_tensor,
    linear_sum,
    load_peft_factors,
    merge_factors_tsv,
    parse_lora_spec,
    protection_multiplier,
    read_safetensors_header,
)

SUPPORTED_DTYPES = ("BF16", "F16", "F32")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(32 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_weight_map(base: Path) -> dict[str, str]:
    idx = base / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
    single = base / "model.safetensors"
    if single.exists():
        hdr, _, _ = read_safetensors_header(single)
        return {k: single.name for k in hdr}
    raise SystemExit(f"No model.safetensors(.index.json) in {base}")


def build_target_map(weight_map: dict[str, str]) -> dict[str, str]:
    """canonical module -> full tensor name, for text-model `.weight` tensors only."""
    out: dict[str, str] = {}
    for name in weight_map:
        if not name.endswith(".weight"):
            continue
        canon = canonical_module(name)
        if canon.startswith("mtp.") or "visual" in canon:
            continue
        if canon in out:
            raise SystemExit(f"Ambiguous module {canon}: {out[canon]} vs {name}")
        out[canon] = name
    return out


def collect(specs: list[str], label: str) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    by_mod: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for spec in specs:
        p, sc = parse_lora_spec(spec)
        if not p.exists():
            raise SystemExit(f"{label} not found: {p}")
        print(f"Loading {label} {p.name} (scale={sc}) ...", flush=True)
        for mod, pair in load_peft_factors(p, sc).items():
            by_mod.setdefault(mod, []).append(pair)
    return by_mod


def link_or_copy(src: Path, dst: Path, link: bool) -> str:
    if link:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copyfile(src, dst)
    return "copy"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4-Max-Astra FP32 TSV-M LoRA merger for HF BF16 checkpoints (GGUF path)")
    ap.add_argument("--base", required=True, type=Path, help="HF model directory (safetensors + config); never modified")
    ap.add_argument("--out", type=Path, help="Output HF model directory (must not exist or be empty)")
    ap.add_argument("--base-lora", action="append", default=[], help="Linear pre-merge adapter PATH[:SCALE] (repeatable)")
    ap.add_argument("--lora", action="append", default=[], help="Trinity adapter PATH[:SCALE] (repeatable)")
    ap.add_argument("--merge-mode", choices=("linear", "tsv"), default="tsv")
    ap.add_argument("--heretic-damping", type=float, default=0.20)
    ap.add_argument("--qsa-damping", type=float, default=0.65)
    ap.add_argument("--gdn-gate-damping", type=float, default=0.25)
    ap.add_argument("--edge-decay", action="store_true")
    ap.add_argument("--winsor", type=float, default=0.0, help="Optional quantile clip on |dW_trinity| (e.g. 0.999)")
    ap.add_argument("--link-unchanged", action="store_true", help="Hard-link shards that receive no delta instead of copying")
    ap.add_argument("--dry-run", action="store_true", help="Only check that every adapter module maps onto a base tensor")
    args = ap.parse_args(argv)

    t0 = time.time()
    weight_map = load_weight_map(args.base)
    targets = build_target_map(weight_map)
    base_by_mod = collect(args.base_lora, "base-lora")
    tri_by_mod = collect(args.lora, "lora")
    if not base_by_mod and not tri_by_mod:
        raise SystemExit("Nothing to merge: pass at least one --lora or --base-lora")

    unmapped = sorted((set(base_by_mod) | set(tri_by_mod)) - set(targets))
    if unmapped:
        print("ERROR: adapter modules with no matching base tensor:", file=sys.stderr)
        for m in unmapped[:20]:
            print(f"  {m}", file=sys.stderr)
        if len(unmapped) > 20:
            print(f"  ... {len(unmapped) - 20} more", file=sys.stderr)
        return 2

    touched = sorted(set(base_by_mod) | set(tri_by_mod))
    by_shard: dict[str, list[str]] = {}
    for mod in touched:
        by_shard.setdefault(weight_map[targets[mod]], []).append(mod)
    print(f"Mapped {len(touched)} modules onto {len(by_shard)} shard(s) "
          f"(base-lora modules={len(base_by_mod)}, trinity modules={len(tri_by_mod)})", flush=True)

    if args.dry_run:
        for shard, mods in sorted(by_shard.items()):
            print(f"  {shard}: {len(mods)} tensors")
        print("DRY-RUN OK")
        return 0

    if args.out is None:
        raise SystemExit("--out is required unless --dry-run")
    if args.out.resolve() == args.base.resolve():
        raise SystemExit("--out must differ from --base")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"--out {args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    shard_names = sorted(set(weight_map.values()))
    for item in sorted(args.base.iterdir()):
        if item.is_file() and item.name not in shard_names:
            shutil.copyfile(item, args.out / item.name)
    for shard in shard_names:
        if shard not in by_shard:
            how = link_or_copy(args.base / shard, args.out / shard, args.link_unchanged)
            print(f"  {how:4s} {shard} (unchanged)", flush=True)

    report: dict[str, dict] = {}
    tsv_used = 0
    for shard, mods in sorted(by_shard.items()):
        src, dst = args.base / shard, args.out / shard
        tmp = dst.with_name(dst.name + ".partial")
        shutil.copyfile(src, tmp)
        hdr, _, data_start = read_safetensors_header(tmp)
        written: dict[str, str] = {}
        with tmp.open("r+b") as f:
            for mod in mods:
                name = targets[mod]
                info = hdr[name]
                if info["dtype"] not in SUPPORTED_DTYPES:
                    raise SystemExit(f"{name}: unsupported base dtype {info['dtype']}")
                a, b = info["data_offsets"]
                f.seek(data_start + a)
                w0 = decode_tensor(f.read(b - a), info["dtype"], info["shape"])

                dW = np.zeros_like(w0, dtype=np.float32)
                if mod in base_by_mod:
                    dW += linear_sum(base_by_mod[mod])
                mult = 1.0
                if mod in tri_by_mod:
                    flist = tri_by_mod[mod]
                    if args.merge_mode == "tsv" and len(flist) >= 2:
                        dT = merge_factors_tsv(flist)
                        tsv_used += 1
                    else:
                        dT = linear_sum(flist)
                    mult = protection_multiplier(mod, args.heretic_damping, args.qsa_damping,
                                                 args.gdn_gate_damping, args.edge_decay)
                    if mult != 1.0:
                        dT *= np.float32(mult)
                    if args.winsor > 0.0 and dT.size > 0:
                        cap = float(np.quantile(np.abs(dT), args.winsor))
                        if cap > 0.0:
                            np.clip(dT, -cap, cap, out=dT)
                    dW += dT
                if dW.shape != w0.shape:
                    raise SystemExit(f"{name}: delta {dW.shape} != base {w0.shape}")

                new_raw = encode_tensor(w0 + dW, info["dtype"])
                assert len(new_raw) == b - a
                f.seek(data_start + a)
                f.write(new_raw)
                written[name] = hashlib.sha256(new_raw).hexdigest()
                report[name] = {
                    "module": mod,
                    "rel_norm": float(np.linalg.norm(dW) / (np.linalg.norm(w0) + 1e-12)),
                    "damping": mult,
                    "sources": ("base" if mod in base_by_mod else "") + ("+trinity" if mod in tri_by_mod else ""),
                }
                del w0, dW
            f.flush()
            os.fsync(f.fileno())
        # read back every patched tensor before publishing the shard
        with tmp.open("rb") as f:
            for name, digest in written.items():
                a, b = hdr[name]["data_offsets"]
                f.seek(data_start + a)
                if hashlib.sha256(f.read(b - a)).hexdigest() != digest:
                    raise SystemExit(f"Read-back verify failed for {name} in {shard}")
        os.replace(tmp, dst)
        print(f"  patched {shard}: {len(mods)} tensors, verify=PASS", flush=True)

    rel = [r["rel_norm"] for r in report.values()]
    manifest = {
        "tool": "merge_trinity_hf.py",
        "base": str(args.base),
        "base_lora": args.base_lora,
        "lora": args.lora,
        "merge_mode": args.merge_mode,
        "heretic_damping": args.heretic_damping,
        "qsa_damping": args.qsa_damping,
        "gdn_gate_damping": args.gdn_gate_damping,
        "edge_decay": args.edge_decay,
        "winsor": args.winsor,
        "adapter_sha256": {spec: sha256_file(parse_lora_spec(spec)[0]) for spec in args.base_lora + args.lora},
        "patched_shard_sha256": {s: sha256_file(args.out / s) for s in sorted(by_shard)},
        "tensors": report,
    }
    (args.out / "astra_merge_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        f"DONE -> {args.out} in {time.time() - t0:.1f}s | tensors={len(report)} tsv_merged={tsv_used} "
        f"| mean ||dW||/||W||={np.mean(rel):.4%} (max={np.max(rel):.4%})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
