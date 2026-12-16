# Qwen4-Max-Astra 的 GGUF 流程（非 Blackwell 顯卡）／GGUF path for non-Blackwell GPUs

> 回應 [#1](https://github.com/chang416/Qwen4-Max-Astra/issues/1)。Basalt 只支援 Blackwell（sm_120／sm_121）主卡，
> 所以 `.basalt` 包在 RTX 40 系列、AMD、Apple 上都不能用。這份文件給出**同一份權重配方**輸出成 GGUF 的步驟，
> 讓 llama.cpp、LM Studio、Strata 這類讀 GGUF 的引擎都能載入。

**先講清楚會變的東西**：README 的速度數字（NVFP4、MTP spec=8、resident experts、80–147 tok/s）來自 Blackwell＋Basalt，
換成 GGUF 不會有同樣的速度。GGUF 流程保留的是**權重本身**的修改（三顆 LoRA 的 TSV-M 正交合併與 Heretic／QSA／GDN 保護）。
另外，`.basalt` 版本最後一步是 21 點 DAQ int8 再量化；GGUF 版本改由 llama.cpp 自己量化，所以兩者不會逐位元相同。
GGUF 版本的品質（簡體洩漏、拒答率、寫碼分數）**尚未實測**，跑過的人歡迎回報。

## 需要的東西

| 項目 | 大小／需求 |
| :--- | :--- |
| BF16 基底 [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic)（revision `957ef262b83d`） | 約 114 GB 下載（34 個分片，含 PLE、MTP、視覺塔） |
| 合併輸出（BF16 safetensors） | 約 114 GB；同一顆硬碟加 `--link-unchanged` 只多寫約 23 GB（7 個被修改的分片） |
| BF16 GGUF 中間檔 | 與基底同級（約 110 GB，轉完量化後可刪） |
| RAM | 16 GB 以上即可（一次只處理一個張量；最大的是 `lm_head` 約 2 GB FP32） |
| Python | 3.10+、`numpy`；llama.cpp 轉檔另需 `torch`、`gguf`（見 llama.cpp 的 `requirements.txt`） |
| llama.cpp | 2026-12 之後的 master（需含 `conversion/qwen4exp.py`，支援 `Qwen4MoeForConditionalGeneration`） |

## 步驟

### 1. 下載 LoRA（釘死版本、自動驗 SHA-256）

```bash
python tools/fetch_loras.py --out ./loras --with-base-fixes
```

會下載 5 個 Trinity 檔與 4 個 Multilingual-Fix 檔，每個都對照建置當時的 SHA-256。
用 `python tools/fetch_loras.py --list` 可以看每個檔案的原始 Hugging Face 連結與 commit。

> Pi-Agent 的 repo 在 2026-12-15 把根目錄的 adapter 換成 v5.0，所以**不要直接抓 `main`**；
> 本專案用的是 v4.0，固定在 commit `8c7bd7f57076`。

### 2. 下載 BF16 基底

```bash
hf download OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic \
  --revision 957ef262b83d3512d6b193741c1046c667105d21 \
  --local-dir ./hf/Swift-Qwen4-35B-A3B-Uncensored-Heretic
```

### 3. 合併（純 CPU，FP32 一次合併）

`.basalt` 基底（CreeJee）已經內含 langleak-fix（1.0）與 Multilingual-Fix v3.2（`lm_head`，0.80），
BF16 基底沒有，所以這裡用 `--base-lora` 先線性加上，再套 Trinity：

```bash
python tools/merge_trinity_hf.py \
  --base ./hf/Swift-Qwen4-35B-A3B-Uncensored-Heretic \
  --out  ./hf/Qwen4-35B-Max-Astra-TW-Uncensored-BF16 \
  --base-lora ./loras/langleak/adapter_model.safetensors:1.0 \
  --base-lora ./loras/multilingual-fix/adapter_model.safetensors:0.80 \
  --lora ./loras/fable5_adapter.safetensors:1.0 \
  --lora ./loras/pi_v4_adapter.safetensors:0.5 \
  --lora ./loras/memcit_m6_adapter.safetensors:0.45 \
  --merge-mode tsv --heretic-damping 0.20 --qsa-damping 0.65 --gdn-gate-damping 0.25 \
  --link-unchanged
```

想先確認對得上再下載 114 GB？只放 `model.safetensors.index.json` 在 `--base` 目錄裡，加 `--dry-run`，
它會檢查每個 LoRA 模組都找得到對應的基底張量（實測：311 個模組、分布在 7 個分片）。

輸出目錄會多一個 `astra_merge_manifest.json`，記錄所有參數、每顆 LoRA 的 SHA-256、
每個被改的張量的 ‖ΔW‖／‖W‖，以及被改分片的 SHA-256。路由專家、MTP、視覺塔一律不動。

### 4. 轉成 GGUF 並量化

```bash
python llama.cpp/convert_hf_to_gguf.py ./hf/Qwen4-35B-Max-Astra-TW-Uncensored-BF16 \
  --outtype bf16 --outfile Qwen4-Max-Astra-BF16.gguf

# IQ3_XXS 這種低位元量化強烈建議先做 importance matrix（用繁中＋程式碼混合語料較好）
llama.cpp/build/bin/llama-imatrix -m Qwen4-Max-Astra-BF16.gguf -f calibration.txt -o imatrix.dat
llama.cpp/build/bin/llama-quantize --imatrix imatrix.dat \
  Qwen4-Max-Astra-BF16.gguf Qwen4-Max-Astra-IQ3_XXS.gguf IQ3_XXS
```

視覺功能需要另外用 `convert_hf_to_gguf.py --mmproj` 輸出 mmproj 檔。

### 5. 執行（以 6 GB 顯卡＋30 GB RAM 為例）

```bash
llama.cpp/build/bin/llama-server -m Qwen4-Max-Astra-IQ3_XXS.gguf \
  -c 32768 -ngl 99 --n-cpu-moe 40 --jinja
```

`--n-cpu-moe` 把路由專家留在 RAM，顯卡只放注意力與共享專家；依自己的 VRAM 往下調。

## 不想合併？用 llama.cpp 的 `--lora` 先試

llama.cpp 可以在執行時直接疊 LoRA，不用重做整個模型。拿任何一個 Heretic＋Multilingual-Fix 的 GGUF
（例如 `CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-GGUF`），把三顆 LoRA 用
`llama.cpp/convert_lora_to_gguf.py` 轉成 GGUF 後：

```bash
llama-server -m <base>.gguf \
  --lora-scaled fable5.gguf 1.0 --lora-scaled pi_v4.gguf 0.5 --lora-scaled memcit_m6.gguf 0.45
```

這是**線性疊加**，沒有 TSV-M 正交化，也沒有 Heretic／QSA／GDN 保護。README 的實驗裡線性疊加（`C3_Apex`）
在 MMLU-Pro 上比 TSV-M 版本差，所以這只適合先試手感。Strata 目前不支援執行時載入 LoRA。

---

## English summary

Basalt requires a Blackwell primary GPU, so `.basalt` packs do not run on RTX 40-series, AMD or Apple hardware.
`tools/merge_trinity_hf.py` applies the identical recipe (TSV-M orthogonal merge, Heretic/QSA/GDN-gate damping,
exact PEFT rsLoRA / `alpha_pattern`) to the BF16 Hugging Face checkpoint, producing a safetensors directory that
llama.cpp's `convert_hf_to_gguf.py` converts to GGUF. `tools/fetch_loras.py` downloads every adapter pinned to a
Hugging Face commit and verifies SHA-256. Pi-Agent v4.0 is
[`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` @ `8c7bd7f57076`](https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA/tree/8c7bd7f57076db42e5ad9b14f41d3978f774b081)
(the repo's root adapter became v5.0 on 2026-12-15). The Basalt speed numbers do not carry over to GGUF, and the
GGUF build's quality has not been benchmarked yet; reports are welcome.
