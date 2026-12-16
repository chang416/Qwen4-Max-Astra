# Qwen4-Max-Astra — download every adapter used by the recipe, pinned and SHA-256 verified.
"""Fetch the exact LoRA files the Qwen4-Max-Astra weights were built from.

Revisions are pinned to Hugging Face commits, so later uploads to those repos
(e.g. Pi-Agent v5.0 replacing the root adapter on 2026-12-15) cannot silently change
the merge. Every file is checked against the SHA-256 it had when Qwen4-Max-Astra was built.

  python tools/fetch_loras.py --out ./loras            # Trinity adapters (Basalt + GGUF path)
  python tools/fetch_loras.py --out ./loras --with-base-fixes   # + Multilingual-Fix LoRAs (GGUF path)

Pure stdlib. Set HF_TOKEN if you hit rate limits. Already-verified files are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"

# (local name, repo, revision, path in repo, sha256)
TRINITY = [
    ("fable5_adapter.safetensors", "banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF",
     "d08636e859248c83d79e0e66c6d08d1d73f89e2f", "adapter_bf16.safetensors",
     "2691eb93222cb60cbac8e424f2a3652b2da60872242eff4f02b5543747c330df"),
    ("pi_v4_adapter.safetensors", "jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA",
     "8c7bd7f57076db42e5ad9b14f41d3978f774b081", "adapter_model.safetensors",
     "493cc0ada64318ce11e1d0c137da5e1488b2e8d57c6fe2d85985bf95382e99ed"),
    ("pi_v4_config.json", "jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA",
     "8c7bd7f57076db42e5ad9b14f41d3978f774b081", "adapter_config.json",
     "6b4c91ed7bc0b580b156a794eb825e54425ce137b1d222b9aa4ddc9997598d45"),
    ("memcit_m6_adapter.safetensors", "RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA",
     "028db36c49e5125fea525dbf0868d3fa91d0cfb9", "peft/M6_Soup35/adapter_model.safetensors",
     "9bb51e702d23bf275f9c681ca4d39a52c92d73dd3801617d3bc898068a8d6cff"),
    ("memcit_m6_config.json", "RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA",
     "028db36c49e5125fea525dbf0868d3fa91d0cfb9", "peft/M6_Soup35/adapter_config.json",
     "7c541a94757f40db7555426986df40c9d461107aec0fdfa9acbd2b99d78e83ff"),
]

# Already inside the CreeJee .basalt base; needed only when starting from the BF16 HF checkpoint.
BASE_FIXES = [
    ("langleak/adapter_model.safetensors", "Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA",
     "7a6aac2b46415f6058193c5b953793ccaa2b018f", "adapter_model.safetensors",
     "26cc0abf8e4db25ec36a34a6f38bcb9f0604ec149896260757d0464d4b1c3c74"),
    ("langleak/adapter_config.json", "Baguvics/Qwen4-35B-A3B-langleak-fix-LoRA",
     "7a6aac2b46415f6058193c5b953793ccaa2b018f", "adapter_config.json",
     "e12f13e85a52277816af0e05d6e35522b1d845037dd91294c1511885ba221bda"),
    ("multilingual-fix/adapter_model.safetensors", "LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA",
     "b34eb577a3a488f593a992c8f7a2f82cbf940a67", "peft/adapter_model.safetensors",
     "44c9f9d63173599aee0dc6cde6e71a9063450079a50f1046540afb52ec2b6ba7"),
    ("multilingual-fix/adapter_config.json", "LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA",
     "b34eb577a3a488f593a992c8f7a2f82cbf940a67", "peft/adapter_config.json",
     "aa79c150693c7b0d4fa69472814c90bf78683917240e6b8702ce205b285f8544"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(entry, out: Path) -> None:
    name, repo, rev, path, sha = entry
    dst = out / name
    if dst.exists() and sha256_file(dst) == sha:
        print(f"  ok    {name} (already verified)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF}/{repo}/resolve/{rev}/{path}"
    headers = {"User-Agent": "qwen4-max-astra-fetch/1.0"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    tmp = dst.with_name(dst.name + ".part")
    print(f"  get   {name}  <-  {repo}@{rev[:12]}/{path}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r, tmp.open("wb") as f:
        while True:
            chunk = r.read(8 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = sha256_file(tmp)
    if got != sha:
        tmp.unlink()
        raise SystemExit(f"SHA-256 mismatch for {name}: expected {sha}, got {got}")
    os.replace(tmp, dst)
    print(f"  ok    {name}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("loras"))
    ap.add_argument("--with-base-fixes", action="store_true", help="Also fetch the langleak + Multilingual-Fix LoRAs")
    ap.add_argument("--list", action="store_true", help="Print the pinned sources and exit")
    args = ap.parse_args(argv)
    entries = TRINITY + (BASE_FIXES if args.with_base_fixes else [])
    if args.list:
        for name, repo, rev, path, sha in TRINITY + BASE_FIXES:
            print(f"{name}\n    https://huggingface.co/{repo}/blob/{rev}/{path}\n    sha256 {sha}")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for e in entries:
        fetch(e, args.out)
    print(f"All {len(entries)} files verified in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
