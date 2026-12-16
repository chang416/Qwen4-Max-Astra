# Changelog

## 2026-12-16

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
