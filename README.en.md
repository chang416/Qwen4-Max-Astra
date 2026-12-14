<div align="center">

# 🚀 Qwen4-Max-Astra 🇹🇼

### The Ultimate Traditional Chinese (繁體中文) Uncensored Swift-Heretic-Trinity Qwen4-35B-A3B Stack for 8 GB GPUs

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Base](https://img.shields.io/badge/Model-Qwen4--35B--A3B_NVFP4-7c3aed.svg)](#benchmarks)
[![Hardware](https://img.shields.io/badge/Tested_GPU-RTX_5060_8GB-76b900.svg?logo=nvidia&logoColor=white)](#benchmarks)
[![Language](https://img.shields.io/badge/Focus-Traditional_Chinese_zh--TW-e11d48.svg)](#why-qwen4-max-astra)
[![Refusal](https://img.shields.io/badge/Refusal_Rate-0%25_Uncensored-10b981.svg)](#benchmarks)
[![Simplified Leak](https://img.shields.io/badge/Simplified_Leak-0_%2F_10k_chars-0ea5e9.svg)](#benchmarks)

**[🇹🇼 繁體中文主頁 (README.md)](./README.md)** · **[📊 Raw Benchmark JSONs](./benchmarks/results/)**

</div>

---

## Why Qwen4-Max-Astra?

Running stock `Qwen4-35B-A3B` locally in **Traditional Chinese (`zh-TW`)** on an **8 GB consumer GPU** normally suffers from four painful flaws:
1. **Simplified Chinese Leakage**: **238 Simplified characters per 10,000 chars** even when explicitly prompted in Traditional Chinese — while crude `lm_head` token-banning hacks break Japanese Kanji (`国 / 学 / 駅`).
2. **English Leakage & Overthinking**: Random English tokens slip into Chinese prose, and unguided reasoning loops waste tokens.
3. **97% Refusal Rate**: Stock alignment refuses $\frac{97}{100}$ security research, red-teaming, and dark-fiction prompts.
4. **8 GB VRAM SSD Thrashing**: Default `mmap-experts` leaves 8,456 routed experts (13.9 GiB) paging from SSD, tanking cold starts to ~49 tok/s.

**Qwen4-Max-Astra (Formosa Edition)** fixes all four simultaneously across **3 integrated layers** — engineered and empirically A/B verified on a single **RTX 5060 8 GB + Ryzen 7 7700 + 32 GB DDR5** PC, **reproducible in ~6 minutes on CPU with zero training GPUs**.

---

## Benchmarks

Every number below was measured on the exact same RTX 5060 8 GB desktop; full raw outputs are in [`benchmarks/results/`](./benchmarks/results/).

| Metric | Stock Qwen4 / Legacy | Swift-Heretic-MLFix Base | **🚀 Qwen4-Max-Astra (Trinity + Cognition 3.0)** | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Simplified Chinese Leakage (no S2T)** | 238 / 10k chars | 0 / 10k chars | **0 / 10k chars (0 in `<think>` too)** | **-100%** |
| **English Leakage in zh-TW Responses** | 4 slips | 2 slips | **0 slips** | **-100%** |
| **Japanese Shinjitai Kanji (`国 / 学 / 駅`)** | 0% (head-banned) | 100% | **100% preserved** | **Zero collateral damage** |
| **Refusal Rate (EN off + EN high + ZH)** | 97.0% ($\frac{97}{100}$) | 0.0% ($\frac{0}{34}$) | **0.0% ($\frac{0}{34}$)** | **-97.0 pp** |
| **MBPP+ 40 Executable Coding (High)** | 190.1s | $\frac{30}{40}$ (75.0%, 186.7s) | **$\frac{31}{40}$ (77.5%, 134.8s)** | **1.41× faster, +2.5pp, -19.1% tok** |
| **MMLU-Pro 30 Hard STEM (High)** | — | $\frac{27}{30}$ (90.0%, 166.3s) | **$\frac{28}{30}$ (93.3%, 144.4s)** | **+3.3 pp, -20.2% tok** |
| **Tool Calling & Missing-Target Traps** | — | $\frac{5}{5}$ / $\frac{4}{4}$ | **$\frac{5}{5}$ tools / $\frac{4}{4}$ traps** | **100% grounded** |
| **Fake-URL Epistemic Honesty (5 traps)** | — | $\frac{1}{5}$ honest / $\frac{4}{5}$ fake | **$\frac{3}{5}$ honest / $\frac{2}{5}$ fake** | **3× honesty, -50% fake URLs** |
| **Super High 3.0 No-Assert Coding Wall Time** | 128.8s | — | **66.2s ($\frac{3}{3}$ equivalence skip-Judge)** | **-48.6% wall time** |
| **Cold TTFT / Decode SSD Reads** | 1.0s / 13.9 GiB SSD | 1.0s / 13.9 GiB SSD | **0.3–0.4s / 0.0% SSD reads** | **2.5×–3.3× faster TTFT** |
| **12K Prefill Speed** | ~3,550 tok/s | 3,779.7 tok/s | **4,005.0 tok/s (311K+ elastic NVFP4 KV)** | **4K+ tok/s on 8 GB VRAM** |
| **KV Prefix Cache Reuse w/ Playbook** | — | — | **99.3% ($\frac{3246}{3270}$ cached)** | **Zero prefix invalidation** |

---

## 3 Hardcore Empirical Discoveries

1. **TSV-M Polar Orthogonalization + DAQ Beats Naive Linear Merging**: Naive linear 3-way LoRA merging (`C3_Apex`) caused subspace interference that regressed MMLU-Pro back from $\frac{29}{30}$ to $\frac{27}{30}$. Switching to fast QR-SVD **TSV-M polar orthogonalization + 21-point per-row DAQ int8 line search** in [`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py) fused all 3 individual winners (`Fable-5` + `Pi-Agent v4.0` + `MemoryCitation M6`) with **zero IQ loss**, **-23.3% coding wall time** vs the 2-way merge (`C8_Duo_TSV`), and **50% fewer fabricated URLs**.
2. **Watch Out for `use_rslora: true` (a 6.93× Scaling Trap)**: `MemoryCitation M6_Soup35` uses `rsLoRA` ($\frac{\alpha}{\sqrt{r}}$ instead of $\frac{\alpha}{r}$) plus per-module `alpha_pattern`. Most quick merge scripts silently ignore `use_rslora` and under-scale by nearly 7×. Our merger handles PEFT `use_rslora`, `alpha_pattern`, and exact Qwen4 GDN V-head permutations natively.
3. **Why `dflash2` Lost to `MTP (spec=8)` on Traditional Chinese Swift-Heretic**: Across 10 real Basalt v0.7.3 sweeps (`speed_sweep_v3` & `v4`), English-trained `dflash2` dropped draft acceptance from 51%–62% to 39%–53% on zh-TW prose/JSON while consuming 0.5–0.7 GiB GPU expert slots. **`resident-experts (10 GiB)` + elastic `kv=nvfp4` + `max-running=2` + `MTP (spec=8)` + learned `.prof`** delivered 0.0% SSD reads during decode, 0.3s cold TTFT, and 4,005 tok/s 12K prefill.

---

## Quick Reproduce (~6 min on CPU)

```bash
python tools/merge_trinity_basalt.py \
  --basalt-tools-dir /path/to/basalt/src/tools \
  --base ./models/Swift-Qwen4-35B-A3B-Heretic-NVFP4-Multilingual-Fix.basalt \
  --out ./models/Qwen4-35B-Max-Astra-TW-Uncensored.basalt \
  --lora ./loras/fable5_adapter.safetensors:1.0 \
  --lora ./loras/pi_v4_adapter.safetensors:0.5 \
  --lora ./loras/memcit_m6_adapter.safetensors:0.45 \
  --merge-mode tsv \
  --heretic-damping 0.20 \
  --qsa-damping 0.65 \
  --gdn-gate-damping 0.25 \
  --daq

# Run Basalt v0.7.3 with the tuned 8 GB RTX 5060 config
basalt serve --config configs/basalt_config.rtx5060-8gb.json --more-samplers on

# Verify Cognition 3.0 agent unit tests (pure Python stdlib)
python tests/test_cognition3.py
```

See [`README.md`](./README.md) for the complete 9-model leaderboard, architecture diagram, and full upstream credits. Apache-2.0 licensed.
