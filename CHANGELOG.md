# Changelog

## 2026-12-16 — v2.0 (`STQ-2.85-Apex` + `Basalt v0.8.0` + `Cognition 3.5` + Global English Edition)

### Added
- **Global English Edition (`en/`)**: Complete standalone English Edition for GitHub (`en/README.md`, `en/agent/qwen4_max_astra_agent_en.py`, `en/configs/basalt_config.rtx5060-8gb.en.json`, `en/tests/test_en_agent.py`) with zero Traditional Chinese S2T / Multilingual-Fix dependencies.
- **`tools/build_stq285_apex.py`**: Reproducible `max_blob_bytes`-capped **STQ-2.85-Apex + 424 KB MTPv2** pack builder (keeps 8,850 Hessian-calibrated 2.94 bpw `n46_d48` experts and caps only the 1,390 oversized 3.5–4.0 bpw experts to 2.25 bpw `n36_d36`, locking VRAM slots to 1.11 MiB → 1,922 VRAM slots (+61% vs NVFP4), 0.0 GiB SSD paging on 32 GB RAM, matching NVFP4 5/6 hard coding & 6/6 hard math in 36% less wall time at 137.6 tok/s).
- **Cognition 3.5 (Anti-Sycophancy, `Critic` Red-Team Mode & Niche-Fact Epistemic Calibration)**:
  - New `Critic` mode for brutal proposal/deck/business-plan critique (flaws, steelman counter-argument, hidden risks, concrete fixes).
  - New `critical` task regime with dual-stage Basalt v0.8.0 sampling (`thinking_temperature: 0.75`, `temperature: 0.28`, `min_p: 0.035`).
  - Expanded `DeepConf` streaming `top_logprobs=8` self-audit to catch sycophancy and niche-fact attribution/scale slips automatically.
- **Basalt v0.8.0 config tuning**: Removed the legacy 6 GiB RAM budget cap (0.0 GiB SSD), raised `adapt-swaps` to `96`, `prefill-cpu-share` to `0.6`.

## 2026-12-16 — v1.1 (GGUF Path)

### Added
- `tools/merge_trinity_hf.py`: the Qwen4-Max-Astra TSV-M recipe for BF16 Hugging Face checkpoints, so non-Blackwell
  GPUs can get the same weights through llama.cpp GGUF (#1). Single-pass FP32 merge, read-back verification of every
  patched tensor, `--dry-run` mapping check, `--link-unchanged`, and an `astra_merge_manifest.json` with adapter and
  shard SHA-256s. Tested on the real `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic` shards: 306 tensors patched,
  all untouched tensors byte-identical.
- `tools/fetch_loras.py`: downloads every adapter pinned to a Hugging Face commit and verifies SHA-256.
- `docs/GGUF.md`: full GGUF build guide (zh-TW + English).
- `tests/test_merge_hf.py`: end-to-end merger test on a synthetic Qwen4-layout checkpoint (PEFT, pilot_lora_v1,
  rsLoRA + `alpha_pattern`, `lm_head` base-LoRA, MTP/vision/expert isolation).
- CI now runs on Ubuntu and Windows and covers the merger.

### Fixed
- README named the wrong source for two adapters and none for the third: Fable-5 lives in the `-GGUF` repo as
  `adapter_bf16.safetensors`; MemoryCitation M6 is under `peft/M6_Soup35/`; Pi-Agent v4.0 is
  `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` @ `8c7bd7f57076` (the repo root became v5.0 on 2026-12-15).
- `--lora C:\path\adapter.safetensors` without a scale was split at the drive-letter colon.
- `--self-test` now explains that it needs an unmodified upstream pack instead of failing with a bare assertion.

### Changed
- Shared math (PEFT loading, TSV-M, protection masks) moved to `tools/astra_merge_core.py`; the Basalt merger imports it.
