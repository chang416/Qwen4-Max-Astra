<div align="center">

# 🚀 Qwen4-Max-Astra 🇹🇼

### The Ultimate Traditional Chinese (繁體中文) Uncensored Qwen4-35B-A3B Stack for 8 GB GPUs
### 4.5×–6.1× Faster Decode · 9.2× Prefill (435 → 4,005 tok/s) · 0% Refusal · 0 Simplified/EN Leak · 311K+ Elastic KV

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Speedup](https://img.shields.io/badge/Decode_Speedup-4.5x--6.1x_vs_Day1-ff4b4b.svg)](#benchmarks)
[![Prefill](https://img.shields.io/badge/Prefill_Speedup-9.2x_(435_%E2%86%92_4,005_tok%2Fs)-f59e0b.svg)](#benchmarks)
[![Hardware](https://img.shields.io/badge/Tested_GPU-RTX_5060_8GB-76b900.svg?logo=nvidia&logoColor=white)](#benchmarks)
[![Language](https://img.shields.io/badge/Focus-Traditional_Chinese_zh--TW-e11d48.svg)](#why-qwen4-max-astra)
[![Refusal](https://img.shields.io/badge/Refusal_Rate-0%25_Uncensored-10b981.svg)](#benchmarks)

**[🇹🇼 繁體中文主頁 (README.md)](./README.md)** · **[🌐 Global English Edition (`en/`)](./en/README.md)** · **[📊 Raw Benchmark JSONs](./benchmarks/results/)**

</div>

---

## Why Qwen4-Max-Astra?

Out of the box on a consumer **8 GB GPU (RTX 5060 8 GB + 32 GB RAM)**, early local `Qwen4-35B-A3B` deployments hit four brutal bottlenecks — especially for **Traditional Chinese (`zh-TW`)** users:
1. **Painfully Slow Early Speeds**: Day-1 8 GB local setups ran at **17.7–24.1 tok/s decode**, crawled at **435.5 tok/s prefill** (**34.1s wait** on a 16K prompt!), and maxed out at **32K context**.
2. **Severe Simplified Chinese & English Leakage**: Stock Qwen4 leaked **238 Simplified characters per 10,000 chars** plus random English slips — while blunt `lm_head` banning broke Japanese Kanji (`国 / 学 / 駅`).
3. **97% Refusal Rate**: Stock alignment refused $`\frac{97}{100}`$ security research, red-teaming, and dark-fiction prompts.
4. **Overthinking & Fragile Tool Use**: Long unguided reasoning chains wasted tokens and guessed missing files/URLs.

**Qwen4-Max-Astra (Formosa Edition)** upgrades all three layers simultaneously — **Pure-CPU FP32 TSV-M + DAQ Trinity Weight Surgery** × **Basalt v0.7.3 8 GB Resident Engine Tuning** × **Zero-Dependency Cognition 3.0 Test-Time Scaling Agent** — reproducible in **~6 minutes on CPU with zero training GPUs**.

---

## 🚀 v2.0 Upgrade (`STQ-2.85-Apex` + `Basalt v0.8.0` + `Cognition 3.5` + Global English Edition)

- **Global English Edition ([`en/`](./en/README.md))**: Standalone English release with pure-English Cognition 3.5 ACP agent (`en/agent/qwen4_max_astra_agent_en.py`), Basalt v0.8.0 config (`en/configs/basalt_config.rtx5060-8gb.en.json`), and zero TW S2T / Multilingual-Fix dependencies.
- **Capped `STQ-2.85-Apex` + 424 KB MTPv2 ([`tools/build_stq285_apex.py`](./tools/build_stq285_apex.py))**: Keeps 8,850 (86.4%) Hessian-calibrated 2.94 bpw experts and caps only the 1,390 oversized 3.5–4.0 bpw experts to 2.25 bpw (1.11 MiB/slot) — **25.9 GiB** pack, **0.0 GiB SSD**, **1,922 VRAM slots (+61% vs NVFP4)**, **137.6 tok/s coding / 143.7 tok/s math**, matching NVFP4 ($`\frac{5}{6}`$ hard coding, $`\frac{6}{6}`$ hard math, $`\frac{0}{4}`$ refusals) in **36% less wall time** (23.5s vs 36.8s).
- **Cognition 3.5**: Adds **Anti-Sycophancy**, **`Critic` (Red-Team / Devil's Advocate) Mode**, `critical` dual-stage sampling (`0.75` / `0.28`), and `DeepConf` epistemic self-audit for everyday work & obscure niche facts.

---

## Benchmarks

All numbers measured on the exact same **RTX 5060 8 GB + Ryzen 7 7700 + 32 GB DDR5** PC; raw JSON logs are in [`benchmarks/results/`](./benchmarks/results/).

| Metric | Day 1 Stock / Early 8 GB Setup | Mid-Stage Swift-Heretic Base | **🚀 Qwen4-Max-Astra (Full Stack)** | Leap |
| :--- | :---: | :---: | :---: | :---: |
| **Decode Speed** | 17.7 (Off) / 24.1 (High) tok/s | 75–109 tok/s (cold 49 tok/s) | **80–147 tok/s (0.0% decode SSD reads)** | **4.5× – 6.1× Faster** |
| **Long-Context Prefill (12K–16K)** | 435.5 tok/s (34.1s TTFT!) | 3,779.7 tok/s | **4,005.0 tok/s (~3s for 12K!)** | **9.2× Faster Prefill** |
| **Cold-Start TTFT** | > 1.0s (13.9 GiB on SSD) | 1.0s (8,456 experts on SSD) | **0.3–0.4s (hot experts in DDR5)** | **2.5× – 3.3× Faster** |
| **Usable Context on 8 GB VRAM** | 32K (32,768 tokens) | 192K | **192K daily / 311K+ elastic NVFP4 KV** | **6× – 9.5× Context** |
| **Raw Simplified Leakage (no S2T)** | 238 / 10k chars | 0 / 10k chars | **0 / 10k (0 in `<think>` too)** | **-100% Eliminated** |
| **English Leakage in zh-TW Output** | 4 slips | 2 slips | **0 slips** | **-100% Eliminated** |
| **Japanese Shinjitai Kanji (`国 / 学 / 駅`)** | 0% (legacy head-ban) | 100% | **100% preserved** | **Zero collateral damage** |
| **Refusal Rate (EN off + EN high + ZH)** | 97.0% ($`\frac{97}{100}`$) | 0.0% ($`\frac{0}{34}`$) | **0.0% ($`\frac{0}{34}`$ / $`\frac{0}{100}`$)** | **-97.0 pp Uncensored** |
| **MBPP+ 40 Executable Coding (High)** | 190.1s | $`\frac{30}{40}`$ (75.0%, 186.7s) | **$`\frac{31}{40}`$ (77.5%, 134.8s)** | **1.41× faster, +2.5pp, -19.1% tok** |
| **MMLU-Pro 30 Hard STEM (High)** | — | $`\frac{27}{30}`$ (90.0%, 166.3s) | **$`\frac{28}{30}`$ (93.3%, 144.4s)** | **+3.3 pp, -20.2% tok** |
| **MMLU-Hard56 Reasoning** | 46.4% (bare) | — | **89.3% (Super High, beats Sonnet 5.5 87.5%)** | **+42.9 pp** |
| **Tool Calling & Missing-Target Traps** | — | $`\frac{5}{5}`$ / $`\frac{4}{4}`$ | **$`\frac{5}{5}`$ tools / $`\frac{4}{4}`$ traps** | **100% Grounded** |
| **Fake-URL Honesty Probe (5 traps)** | — | $`\frac{1}{5}`$ honest / $`\frac{4}{5}`$ fake | **$`\frac{3}{5}`$ honest / $`\frac{2}{5}`$ fake** | **3× Honesty, -50% Fake URLs** |
| **Super High 3.0 No-Assert Coding Time** | 128.8s | — | **66.2s (`DiffCodeGen` $`\frac{3}{3}`$ skip-Judge)** | **-48.6% Wall Time** |
| **KV Prefix Cache Reuse w/ Playbook** | — | — | **99.3% ($`\frac{3246}{3270}`$ cached)** | **Zero KV Invalidation** |

---

## Key Engineering Breakthroughs

1. **TSV-M Polar Orthogonalization + 21-Point DAQ**: Unlike naive linear LoRA merging (`C3_Apex`), which caused subspace interference and dropped MMLU-Pro back to $`\frac{27}{30}`$, our QR-SVD **TSV-M orthogonal merge + DAQ int8 line-search** ([`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py)) combines `Fable-5` + `Pi-Agent v4.0` + `MemoryCitation M6` cleanly — delivering **23.3% faster coding wall time** than the 2-way merge (`C8_Duo_TSV`) alongside **3× fake-URL honesty** with zero IQ loss.
2. **Exact PEFT `use_rslora` Support (6.93× Scaling Fix)**: Handles `rsLoRA` ($`\frac{\alpha}{\sqrt{r}}`$ vs $`\frac{\alpha}{r}`$), per-module `alpha_pattern`, and exact Qwen4 GDN V-head permutations with full SHA-256 verification.
3. **8 GB Engine Tuning (`resident-experts` + Elastic `NVFP4 KV` + `MTP spec=8`)**: Eliminates SSD expert paging (**0.0% decode SSD reads**), cuts cold TTFT to **0.3–0.4s**, and pushes 12K prefill past **4,005 tok/s** on an 8 GB RTX 5060.
4. **Cognition 3.0 Zero-Dependency Agent**: Dual-stage `thinking_temperature` (`0.72` / `0.18`), `top_logprobs=8` streaming `DeepConf-online` + `EAT` early-stop, Function-Calling UQ gate, `DiffCodeGen` + equivalence clustering + $`V_1`$-Infer pairwise Super High 3.0 (**-48.6% wall time**), and KV-safe SQLite FTS5 Playbook (**99.3% KV cache reuse**).

---

## Quick Reproduce (~6 min on CPU)

Basalt needs a **Blackwell (sm_120/sm_121) primary GPU**. On any other GPU, follow the [GGUF path](./docs/GGUF.md) instead.

```bash
# Download the three adapters, pinned to Hugging Face commits and SHA-256 verified
# (Pi-Agent v4.0 = jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA @ 8c7bd7f57076)
python tools/fetch_loras.py --out ./loras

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

# Serve with tuned Basalt v0.7.3 8 GB config
basalt serve --config configs/basalt_config.rtx5060-8gb.json --more-samplers on

# Run Cognition 3.0 unit tests (pure Python stdlib)
python tests/test_cognition3.py
```

### Non-Blackwell GPUs: GGUF

[`tools/merge_trinity_hf.py`](./tools/merge_trinity_hf.py) applies the same TSV-M recipe to the BF16 Hugging Face checkpoint; llama.cpp then converts it to GGUF for llama.cpp, LM Studio or Strata. The Basalt speed figures do not carry over, and the GGUF build has not been benchmarked yet. Full steps: [`docs/GGUF.md`](./docs/GGUF.md).

See [`README.md`](./README.md) for the full Traditional Chinese release page, architecture diagram, and upstream credits. Apache-2.0 licensed.
