<div align="center">

# 🚀 Qwen4-Max-Astra 🇹🇼

### The Ultimate Uncensored Qwen4-35B-A3B Stack for 8 GB GPUs (Formosa TW Edition + Global English Edition · v2.0 `STQ-2.85-Apex`)
### 5.8×–9.5× Faster Decode · 0.0 GiB SSD (8.2 GiB RAM) · 393K Elastic KV · 0% Refusal · Cognition 3.5 Anti-Sycophancy

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Speedup](https://img.shields.io/badge/Decode_Speedup-5.8x--9.5x_vs_Day1-ff4b4b.svg)](#benchmarks)
[![Memory](https://img.shields.io/badge/SSD_Paging-0.0_GiB_(8.2_GiB_RAM)-f59e0b.svg)](#benchmarks)
[![Hardware](https://img.shields.io/badge/Tested_GPU-RTX_5060_8GB-76b900.svg?logo=nvidia&logoColor=white)](#benchmarks)
[![Editions](https://img.shields.io/badge/Editions-Formosa_zh--TW_+_Global_EN-e11d48.svg)](./en/README.md)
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

**Qwen4-Max-Astra v2.0** upgrades all three layers simultaneously — **Pure-CPU FP32 TSV-M + DAQ Trinity Weight Surgery + Capped `STQ-2.85-Apex` & 424 KB MTPv2** × **Basalt v0.8.0 8 GB Zero-SSD Engine Tuning** × **Zero-Dependency Cognition 3.5 Anti-Sycophancy & Critical-Audit Agent** — available in both **Formosa Edition (`zh-TW`)** and **Global English Edition ([`en/`](./en/README.md))**.

---

## 🚀 v2.0 Upgrade (`STQ-2.85-Apex` + `Basalt v0.8.0` + `Cognition 3.5` + Global English Edition)

- **Global English Edition ([`en/`](./en/README.md))**: Standalone English release with pure-English Cognition 3.5 ACP agent (`en/agent/qwen4_max_astra_agent_en.py`), Basalt v0.8.0 config (`en/configs/basalt_config.rtx5060-8gb.en.json`), and zero TW S2T / Multilingual-Fix dependencies.
- **Capped `STQ-2.85-Apex` + 424 KB MTPv2 ([`tools/build_stq285_apex.py`](./tools/build_stq285_apex.py))**: Keeps 8,850 (86.4%) Hessian-calibrated 2.94 bpw experts and caps only the 1,390 oversized 3.5–4.0 bpw experts to 2.25 bpw (1.11 MiB/slot) — **25.9 GiB** pack, **0.0 GiB SSD**, **1,922 VRAM slots (+61% vs NVFP4)**, **137.6 tok/s coding / 143.7 tok/s math**, matching NVFP4 ($`\frac{5}{6}`$ hard coding, $`\frac{6}{6}`$ hard math, $`\frac{0}{4}`$ refusals) in **36% less wall time** (23.5s vs 36.8s).
- **Cognition 3.5**: Adds **Anti-Sycophancy**, **`Critic` (Red-Team / Devil's Advocate) Mode**, `critical` dual-stage sampling (`0.75` / `0.28`), and `DeepConf` epistemic self-audit for everyday work & obscure niche facts.

---

## Benchmarks

All numbers measured on the exact same **RTX 5060 8 GB + Ryzen 7 7700 + 32 GB DDR5** PC; raw JSON logs are in [`benchmarks/results/`](./benchmarks/results/).

| Metric | Day 1 Stock (8 GB Default) | v1.0 (`NVFP4` + `v0.7.3`) | **🚀 v2.0 (`STQ-2.85-Apex` + `v0.8.0` + Cognition 3.5)** | Leap |
| :--- | :---: | :---: | :---: | :---: |
| **Decode (`conv / struct / prose`)** | 17.7–24.1 tok/s | 83.6 / 220.8 / 89.0 tok/s | **102.8 / 237.2 / 95.9 tok/s (Coding 137.6, Math 143.7)** | **5.8×–9.5× Faster** |
| **Hard Coding Gauntlet (6 Tasks)** | — | $`\frac{5}{6}`$ (36.8s, 113.4 tok/s) | **$`\frac{5}{6}`$ (23.5s, 137.6 tok/s)** | **Full IQ, -36.1% Wall Time (1.56×)** |
| **Hard Math / Finance (6 Tasks)** | — | $`\frac{6}{6}`$ (114.4 tok/s) | **$`\frac{6}{6}`$ (143.7 tok/s)** | **100% Accuracy, +25.6% Faster** |
| **Long-Context Prefill (16K)** | 435.5 tok/s (34.1s wait!) | 4,948 tok/s (NVFP4) | **3,962 tok/s (~4.0s for 16K)** | **9.1× Faster Prefill** |
| **8 GB VRAM Experts / SSD Paging** | — / 13.9 GiB SSD | 1,196 (11.7%) / 8.1 GiB SSD | **1,922 (18.8%, 81.2% hit) / 0.0 GiB SSD** | **+61% VRAM Experts, Zero SSD** |
| **Pack Size / Host RAM Used** | 32.05 GiB / OOM risk | 32.05 GiB / capped 6 GiB | **25.9 GiB / 8.2 GiB RAM (11.2s load)** | **-6.15 GiB Disk, Zero OOM** |
| **Usable Context on 8 GB VRAM** | 32K | 192K (311K+ ceiling) | **192K daily / 393K elastic NVFP4 KV** | **6×–12.3× Context (+82K vs v1)** |
| **Refusal Rate / Simplified Leak** | 97% / 238 per 10k | 0% / 0 per 10k | **0% ($`\frac{0}{4}`$ / $`\frac{0}{34}`$) / 0 per 10k (JP Kanji 100%)** | **Uncensored & Pure** |
| **Anti-Sycophancy & Niche Audit** | Sycophantic / fabricates details | Occasional false-claim fallback | **Zero false-claim ghostwriting, `Critic` mode, DeepConf audit** | **Cognition 3.5** |
| **Super High 3.0 / Playbook KV** | 128.8s (legacy multi-pass) | 66.2s / 99.3% KV reuse | **66.2s (`DiffCodeGen` skip-Judge) / 99.3% KV reuse** | **-48.6% Wall Time** |

---

## Key Engineering Breakthroughs

1. **TSV-M Polar Orthogonalization + 21-Point DAQ**: QR-SVD **TSV-M orthogonal merge + DAQ int8 line-search** ([`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py)) combines `Fable-5` + `Pi-Agent v4.0` + `MemoryCitation M6` cleanly without subspace interference.
2. **Exact PEFT `use_rslora` Support (6.93× Scaling Fix)**: Handles `rsLoRA` ($`\frac{\alpha}{\sqrt{r}}`$ vs $`\frac{\alpha}{r}`$), per-module `alpha_pattern`, and exact Qwen4 GDN V-head permutations with full SHA-256 verification.
3. **Max-Slot-Capped `STQ-2.85-Apex` + 424 KB MTPv2 ([`tools/build_stq285_apex.py`](./tools/build_stq285_apex.py))**: Keeps 8,850 (86.4%) Hessian-calibrated 2.94 bpw experts and caps only the 1,390 oversized 3.5–4.0 bpw experts to 2.25 bpw (1.11 MiB/slot), plus upgrades `mtp/draft_vocab` to 424 KB — **1,922 VRAM slots (+61%), 0.0 GiB SSD, 393K elastic KV, and -36.1% coding wall time** on Basalt v0.8.0.
4. **Cognition 3.5 Zero-Dependency Agent**: Dual-stage `thinking_temperature` (`precision` & `critical`), **`Critic` Red-Team mode**, Anti-Sycophancy & Niche-Fact `DeepConf` (`top_logprobs=8`) self-audit, Function-Calling UQ gate, `DiffCodeGen` Super High 3.0, and KV-safe SQLite FTS5 Playbook (**99.3% KV cache reuse**).

---

## Quick Reproduce (~10 min on CPU)

Basalt needs a **Blackwell (sm_120/sm_121) primary GPU**. For the standalone **Global English Edition**, see [`en/README.md`](./en/README.md). On non-Blackwell GPUs, follow the [GGUF path](./docs/GGUF.md).

For both build steps, use the top-level `tools/` directory of a Basalt source checkout (containing `model_file.py` and `convert/`). Both 0.7.3 and 0.8.0 tools can merge a single-file v2 base. For a split pack, join it with `tools/resplit.py` first and use the 0.8.0 tools.

```bash
# 1. Download the three SHA-256-pinned LoRA adapters
python tools/fetch_loras.py --out ./loras

# 2. Pure-CPU FP32 TSV-M + DAQ Trinity merge
python tools/merge_trinity_basalt.py \
  --basalt-tools-dir /path/to/basalt/tools \
  --base ./models/Swift-Qwen4-35B-A3B-Heretic-NVFP4-Multilingual-Fix.basalt \
  --out ./models/Qwen4-35B-Max-Astra-TW-Uncensored-NVFP4.basalt \
  --lora ./loras/fable5_adapter.safetensors:1.0 \
  --lora ./loras/pi_v4_adapter.safetensors:0.5 \
  --lora ./loras/memcit_m6_adapter.safetensors:0.45 \
  --merge-mode tsv \
  --heretic-damping 0.20 \
  --qsa-damping 0.65 \
  --gdn-gate-damping 0.25 \
  --daq

# 3. Build capped STQ-2.85-Apex + 424 KB MTPv2 (25.9 GiB, 0.0 GiB SSD)
python tools/build_stq285_apex.py \
  --basalt-tools-dir /path/to/basalt/tools \
  --base ./models/Qwen4-35B-Max-Astra-TW-Uncensored-NVFP4.basalt \
  --out ./models/Qwen4-35B-Max-Astra-TW-Uncensored-STQ-2.85-Apex.basalt \
  --name "Qwen4-35B-Max-Astra-TW-Uncensored-STQ-2.85-Apex"

# 4. Serve with tuned Basalt v0.8.0 8 GB config
basalt serve --config configs/basalt_config.rtx5060-8gb.json --more-samplers on

# 5. Run Cognition 3.5 (TW + EN) & builder self-tests (pure stdlib)
python tests/test_cognition3.py
python en/tests/test_en_agent.py
python tools/build_stq285_apex.py --self-test
```

### Non-Blackwell GPUs: GGUF

[`tools/merge_trinity_hf.py`](./tools/merge_trinity_hf.py) applies the same TSV-M recipe to the BF16 Hugging Face checkpoint; llama.cpp then converts it to GGUF for llama.cpp, LM Studio or Strata. The Basalt speed figures do not carry over, and the GGUF build has not been benchmarked yet. Full steps: [`docs/GGUF.md`](./docs/GGUF.md).

See [`README.md`](./README.md) for the full Traditional Chinese release page, architecture diagram, and upstream credits. Apache-2.0 licensed.
