# 🌐 Qwen4-Max-Astra — Global English Edition (`STQ-2.85-Apex` + `Basalt v0.8.0` + `Cognition 3.5`)

> Looking for the Traditional Chinese (`zh-TW`) Formosa Edition? See [`../README.md`](../README.md).

The **Global English Edition** brings the exact same 3-layer engineering breakthroughs of **Qwen4-Max-Astra** — **TSV-M + DAQ Trinity Weight Surgery**, **max_blob_bytes-capped `STQ-2.85-Apex` + 424 KB MTPv2**, and the **Zero-Dependency Cognition 3.5 Anti-Sycophancy & Critical-Audit Agent** — tailored cleanly for English & international workflows (no Traditional Chinese `Multilingual-Fix` or OpenCC S2T dependency).

---

## Why `STQ-2.85-Apex` + `Cognition 3.5` on an 8 GB GPU?

1. **Solves the 8 GB VRAM `max_blob_bytes` Slot Bottleneck**:
   - Standard NVFP4 packs (`32.05 GiB`, `16.88 GiB` experts) spill up to `8.1 GiB` of experts to SSD on 32 GB Windows desktops (or OOM if uncapped).
   - Off-the-shelf `STQ-3.00` packs include 1,390 oversized 3.5–4.0 bpw experts (`1.51 MiB`/slot), which forces Basalt to shrink 8 GB VRAM expert capacity from `1,922` down to `1,374` slots.
   - Pure `STQ-2.25` fits `2,395` slots, but degrades hard edge-case algorithmic coding ($`\frac{3}{6}`$ vs $`\frac{5}{6}`$).
   - **`STQ-2.85-Apex`** keeps all **8,850 (86.4%) Hessian-calibrated 2.94 bpw (`n46_d48`, `1.11 MiB`) experts** and caps only the 1,390 oversized experts to 2.25 bpw (`n36_d36`, abliterated), plus upgrades `mtp/draft_vocab` from `96 KB` → **`424 KB`** (4.4× larger draft vocab, lossless speedup).
   - **Result on RTX 5060 8 GB + 32 GB RAM**: **25.9 GiB** pack, **0.0 GiB SSD**, **8.2 GiB RAM**, **1,922 VRAM slots (+61% vs NVFP4)**, **393K elastic NVFP4 KV ceiling**, **137.6 tok/s coding / 143.7 tok/s math**, matching NVFP4 accuracy ($`\frac{5}{6}`$ hard coding, $`\frac{6}{6}`$ hard math, $`\frac{0}{4}`$ refusals) in **36% less wall time**.
2. **Cognition 3.5 — Built for Everyday Work, Pushback, and Niche Knowledge**:
   - **Anti-Sycophancy & Premise Audit**: Audits user premises, numbers, and causal chains before agreeing; refuses to ghostwrite factually wrong claims even under social/authority pressure.
   - **`Critic` (Red-Team / Devil's Advocate) Mode**: 1-click mode for stress-testing proposals, pitch decks, business models, and technical designs (flaws → steelman counter-argument → hidden risks → concrete fixes).
   - **Niche-Fact Epistemic Calibration + `DeepConf` Audit**: Dual-stage Basalt sampling (`thinking_temperature: 0.75`, `temperature: 0.28`) for `critical` turns plus automatic `top_logprobs=8` low-confidence self-audit to prevent mid-sentence attribution or scale hallucinations.

---

## Quick Reproduce (~10 min on CPU, Zero Training GPUs)

### Path A — NVIDIA Blackwell (`sm_120` / `sm_121`: RTX 50-Series, RTX PRO Blackwell, GB10)

#### 1. Prepare Base Pack & Trinity LoRAs
- Base uncensored `.basalt` pack (English — no TW Multilingual-Fix needed): build from [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic) (or use any Heretic/Abliterated `Swift-Qwen4-35B-A3B` NVFP4 `.basalt` base pack).
- Engine: **[Basalt v0.8.0](https://github.com/jesdga95/basalt/tree/v0.8.0)**. Use the checkout's top-level `tools/` directory containing `model_file.py` and `convert/` for both build steps. If the pack comes in parts, join them first with `tools/resplit.py`.
- Fetch the 3 SHA-256-pinned pure-Dense LoRAs:
  ```bash
  python ../tools/fetch_loras.py --out ../loras
  ```

#### 2. Merge Trinity LoRAs (Pure CPU FP32 TSV-M + 21-Point DAQ)
```bash
python ../tools/merge_trinity_basalt.py \
  --basalt-tools-dir /path/to/basalt/tools \
  --base ./models/Swift-Qwen4-35B-A3B-Heretic-NVFP4.basalt \
  --out  ./models/Qwen4-35B-Max-Astra-EN-Uncensored-NVFP4.basalt \
  --lora ../loras/fable5_adapter.safetensors:1.0 \
  --lora ../loras/pi_v4_adapter.safetensors:0.5 \
  --lora ../loras/memcit_m6_adapter.safetensors:0.45 \
  --merge-mode tsv \
  --heretic-damping 0.20 \
  --qsa-damping 0.65 \
  --gdn-gate-damping 0.25 \
  --daq
```

#### 3. Build `STQ-2.85-Apex` + 424 KB MTPv2 (25.9 GiB, 0 SSD on 8 GB + 32 GB)
```bash
python ../tools/build_stq285_apex.py \
  --basalt-tools-dir /path/to/basalt/tools \
  --base ./models/Qwen4-35B-Max-Astra-EN-Uncensored-NVFP4.basalt \
  --out  ./models/Qwen4-35B-Max-Astra-EN-Uncensored-STQ-2.85-Apex.basalt \
  --name "Qwen4-35B-Max-Astra-EN-Uncensored-STQ-2.85-Apex"
```

#### 4. Launch Basalt v0.8.0 & English Cognition 3.5 Agent
```bash
# Serve on 8 GB Blackwell + 32 GB RAM (0 SSD experts, 192K context, Vision enabled)
basalt serve --config en/configs/basalt_config.rtx5060-8gb.en.json --more-samplers on

# Run the standalone pure-English Cognition 3.5 ACP Agent
python en/agent/qwen4_max_astra_agent_en.py

# Run English Edition unit tests (pure stdlib)
python en/tests/test_en_agent.py
```

---

### Path B — Non-Blackwell GPUs (RTX 40/30, AMD, Apple Silicon): GGUF

Use [`../tools/merge_trinity_hf.py`](../tools/merge_trinity_hf.py) **without** `--base-lora` (skipping the TW Multilingual-Fix adapters):

```bash
python ../tools/merge_trinity_hf.py \
  --base ./hf/Swift-Qwen4-35B-A3B-Uncensored-Heretic \
  --out  ./hf/Qwen4-35B-Max-Astra-EN-Uncensored-BF16 \
  --lora ../loras/fable5_adapter.safetensors:1.0 \
  --lora ../loras/pi_v4_adapter.safetensors:0.5 \
  --lora ../loras/memcit_m6_adapter.safetensors:0.45 \
  --merge-mode tsv --heretic-damping 0.20 --qsa-damping 0.65 --gdn-gate-damping 0.25 \
  --link-unchanged
```
Then convert to GGUF (`IQ3_XXS` / `UD-Q4_K_XL`) with `llama.cpp` as detailed in [`../docs/GGUF.md`](../docs/GGUF.md).

---

## English Edition Layout

| Path | Description |
|---|---|
| [`en/agent/qwen4_max_astra_agent_en.py`](./agent/qwen4_max_astra_agent_en.py) | Pure-English Cognition 3.5 ACP agent (Anti-Sycophancy, `Critic` Red-Team mode, `DeepConf` epistemic self-audit, Super High 3.0, KV-Safe SQLite FTS5 Playbook, zero external deps) |
| [`en/configs/basalt_config.rtx5060-8gb.en.json`](./configs/basalt_config.rtx5060-8gb.en.json) | Tuned Basalt v0.8.0 config for `STQ-2.85-Apex` on 8 GB VRAM + 32 GB RAM |
| [`en/tests/test_en_agent.py`](./tests/test_en_agent.py) | Unit tests for the English Cognition 3.5 agent |
| [`../tools/build_stq285_apex.py`](../tools/build_stq285_apex.py) | Reproducible `STQ-2.85-Apex` + 424 KB MTPv2 pack builder |
