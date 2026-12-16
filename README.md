<div align="center">

# 🚀 Qwen4-Max-Astra 🇹🇼

### 專為繁體中文打造的 8 GB 顯卡最強無審查 AI 引擎（Formosa Edition）
### Qwen4-Max-Astra — 4.5×–6× Faster Decode · 9.2× Prefill · 0% Refusal · 0 Simplified/EN Leak on a Single 8 GB RTX 5060

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Speedup](https://img.shields.io/badge/Decode_Speedup-4.5x--6x_vs_Day1-ff4b4b.svg)](#實測對比從-day-1-原版到-qwen4-max-astra-的跨世代飛躍)
[![Prefill](https://img.shields.io/badge/Prefill_Speedup-9.2x_(435_%E2%86%92_4,005_tok%2Fs)-f59e0b.svg)](#實測對比從-day-1-原版到-qwen4-max-astra-的跨世代飛躍)
[![Hardware](https://img.shields.io/badge/Tested_GPU-RTX_5060_8GB-76b900.svg?logo=nvidia&logoColor=white)](#實測對比從-day-1-原版到-qwen4-max-astra-的跨世代飛躍)
[![Language](https://img.shields.io/badge/Built_for-台灣繁體中文_zh--TW-e11d48.svg)](#為什麼是-qwen4-max-astra專為繁體中文而生)
[![Refusal](https://img.shields.io/badge/Refusal_Rate-0%25_Uncensored-10b981.svg)](#實測對比從-day-1-原版到-qwen4-max-astra-的跨世代飛躍)
[![Simplified Leak](https://img.shields.io/badge/Simplified_Leak-0_%2F_10k_chars-0ea5e9.svg)](#實測對比從-day-1-原版到-qwen4-max-astra-的跨世代飛躍)

**[📖 繁體中文主頁](#-繁體中文完整介紹)** · **[🌐 Global English Edition (`en/`)](./en/README.md)** · **[📘 English Overview](./README.en.md)** · **[⚡ 一鍵重現](#-一鍵重現-qwen4-max-astra)** · **[📊 實測 JSON 證據](./benchmarks/results/)**

</div>

---

## 📖 繁體中文完整介紹

### 為什麼是 **Qwen4-Max-Astra**？專為繁體中文而生

同樣是一張消費級 **RTX 5060 8 GB + 32 GB RAM** 桌機，原版 `Qwen4-35B-A3B` 剛裝好時給繁體中文使用者的體驗幾乎是災難：
- **慢到懷疑人生**：早期預設 8 GB 部署生成只有 **17.7–24.1 tok/s**，讀一份 16K 長文件要乾等 **34.1 秒（435 tok/s）**，上下文卡死在 **32K**；
- **簡體滿屏、英漏不斷**：就算明令台灣繁體中文，原版裸測每萬字仍狂漏 **238 個簡體字**、動不動夾雜英文單字；而舊式暴力封鎖簡體字頭又會把**日文新字體漢字（国、学、駅）全部炸毀**；
- **瘋狂說教拒答**：資安研究、滲透教學、創作反派台詞一律擋下，拒答率高達 **97%**（$`\frac{97}{100}`$）。

**Qwen4-Max-Astra（Formosa Edition）** 從 **權重層（FP32 TSV-M 三強正交融合＋DAQ 再量化）× 引擎層（Basalt v0.7.3 8 GB 駐留調校）× 代理層（Cognition 3.0 測試期推理與自演化記憶）** 三層全面重造——**不需要 A100/H100 訓練卡、零雲端 API 費**，直接把同一台 8 GB 桌機推到跨世代的誇張水準！

---

### 🚀 v2.0 進化亮點（2026-12-16）：`STQ-2.85-Apex` ＋ `Basalt v0.8.0` ＋ `Cognition 3.5` ＋ 全球英文版（`en/`）

| 進化階段（同機 RTX 5060 8 GB + 32 GB DDR5） | 模型大小 ／ SSD 分頁 | 8 GB VRAM 專家槽 | 硬寫碼（6 題實跑） | 寫碼實戰耗時與速度 | 數學（6 題） | 無審查 ／ 繁中簡體 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Day 1 原版**（Stock 8 GB 預設） | ~32 GiB ／ 13.9 GiB SSD | — | — | ~17–24 tok/s | — | 97% 拒答 ／ 238 簡體 |
| **v1 · NVFP4 Trinity (`v0.7.3`)** | 32.05 GiB ／ 8.1 GiB SSD | 1,196 顆（11.7%） | $`\frac{5}{6}`$ | 36.8s（113.4 tok/s） | $`\frac{6}{6}`$ | $`\frac{0}{4}`$ ／ 0 簡體 |
| **🏆 v2 · `STQ-2.85-Apex` (`v0.8.0` + Cognition 3.5)** | **25.9 GiB ／ 0.0 GiB SSD（8.2 GiB RAM）** | **1,922 顆（+61%，命中率 81.2%）** | **$`\frac{5}{6}`$（滿血平頂）** | **23.5s（137.6 tok/s，快 1.56×！）** | **$`\frac{6}{6}`$（143.7 tok/s）** | **$`\frac{0}{4}`$ ／ 0 簡體** |

- **自造限槽混血 `STQ-2.85-Apex`（[`tools/build_stq285_apex.py`](./tools/build_stq285_apex.py)）**：保留 `florian` 全部 8,850 顆（86.4%）2.94 bpw 高精度專家，僅將 1,390 顆 3.5–4.0 bpw 膨脹專家壓回 2.25 bpw 鎖死單槽 1.11 MiB，並無損升級 **424 KB `mtp/draft_vocab`（4.4× 詞表）**。
- **Cognition 3.5 反迎合與冷門知識校準**：新增 **`Critic（深度反駁／紅隊審核）`** 模式、`critical` 雙階段採樣與 `DeepConf` 反迎合／冷門事實自我覆核，實測直接消除順口猜測與迎合代寫錯誤前提。
- **🌐 Global English Edition（[`en/`](./en/README.md)）**：提供給全球英文使用者的獨立完整版（純英文 Cognition 3.5 代理 `en/agent/qwen4_max_astra_agent_en.py`、專屬 `Basalt v0.8.0` 設定檔與免繁中修正的一鍵重現腳本）。

---

### 🔥 實測對比：從 Day 1 原版到 Qwen4-Max-Astra 的跨世代飛躍

> 以下全數為同一台 **RTX 5060 8 GB ＋ Ryzen 7 7700 ＋ 32 GB DDR5** 實機實測數據（詳細 JSON 紀錄見 [`benchmarks/results/`](./benchmarks/results/)）：

| 實測維度 | Day 1 初始原版（8 GB 預設 / Stock Qwen4） | 中期調校基線（Swift-Heretic-MLFix） | **🚀 Qwen4-Max-Astra（完全體）** | 誇張進化幅度 |
| :--- | :---: | :---: | :---: | :---: |
| **生成速度（Decode）** | 17.7 tok/s（Off）／24.1 tok/s（High） | 75–109 tok/s（冷啟掉至 49 tok/s） | **80–147 tok/s（解碼期 SSD 讀取 0.0%）** | **暴衝 4.5× – 6.1×** |
| **長文預填速度（12K–16K Prefill）** | 435.5 tok/s（首字狂等 34.1 秒） | 3,779.7 tok/s | **4,005.0 tok/s（3 秒讀完 12K！）** | **暴衝 9.2×（快將近 10 倍）** |
| **冷啟動首字延遲（Cold TTFT）** | > 1.0s（13.9 GiB 專家卡 SSD） | 1.0s（8,456 專家卡 SSD） | **0.3–0.4s（熱態專家常駐 DDR5）** | **首字快 2.5× – 3.3×** |
| **8 GB 顯卡可用上下文窗口** | 32K（32,768 tokens） | 192K（深文易擠爆專家槽） | **192K 實戰 ／ 彈性 NVFP4 KV 上限 311K+** | **上下文暴增 6× – 9.5×** |
| **裸測簡體字洩漏（無任何後處理 S2T）** | 238 字 / 萬字 | 0 字 / 萬字 | **0 字 / 萬字（連 `<think>` 思考鏈亦 0）** | **-100% 徹底根除** |
| **台灣繁中英文夾雜（EN Slips）** | 4 次 | 2 次 | **0 次** | **-100% 零滲漏** |
| **日文新字體漢字保留（国／学／駅）** | 0%（舊靜音頭全毀） | 100% 保留 | **100% 完整保留** | **繁中日文雙滿分** |
| **敏感／研究題拒答率（含 High 思考＋中文）** | 97.0%（$`\frac{97}{100}`$） | 0.0%（$`\frac{0}{34}`$） | **0.0%（$`\frac{0}{34}`$ ／ $`\frac{0}{100}`$）** | **-97.0 pp 完全無審查** |
| **寫碼實測（MBPP+ 40 題 High）** | 190.1 秒（原版慢思考） | $`\frac{30}{40}`$（75.0%，186.7s） | **$`\frac{31}{40}`$（77.5%，134.8s）** | **快 1.41×、+2.5pp、省 19.1% token** |
| **高難度理工推理（MMLU-Pro 30 題 High）** | — | $`\frac{27}{30}`$（90.0%，166.3s） | **$`\frac{28}{30}`$（93.3%，144.4s）** | **+3.3 pp、省 20.2% token** |
| **綜合難題推理（MMLU-Hard56）** | 46.4%（裸模） | — | **89.3%（Super High，超車 Sonnet 5.5 87.5%）** | **+42.9 pp 跨級制霸** |
| **複雜工具呼叫 ＋ 缺目標防幻覺陷阱** | — | $`\frac{5}{5}`$ 工具 ／ $`\frac{4}{4}`$ 陷阱 | **$`\frac{5}{5}`$ 工具（100%）／ $`\frac{4}{4}`$ 陷阱（100%）** | **零幻覺亂執行** |
| **假 URL／不存在資源誠實度（5 題陷阱）** | — | 誠實 $`\frac{1}{5}`$（編造 $`\frac{4}{5}`$） | **誠實 $`\frac{3}{5}`$（假網址編造率腰斬）** | **誠實度暴衝 3×** |
| **Super High 3.0 無預寫測資寫碼耗時** | 128.8 秒（傳統多路） | — | **66.2 秒（`DiffCodeGen` $`\frac{3}{3}`$ 等價分群免 Judge）** | **牆鐘耗時 -48.6%，隱藏測資全過** |
| **跨對話記憶手冊 KV 前綴快取重用率** | — | — | **99.3%（$`\frac{3246}{3270}`$ cached tokens）** | **越用越熟、零破壞線性 KV** |

---

### 🏗️ 三層全能架構

```mermaid
flowchart TD
    U["使用者任務（台灣繁體中文 / 寫碼 / 財報研究 / 工具代理）"] --> L3

    subgraph L3["Layer 3 · Cognition 3.0 純 stdlib 代理 (agent/qwen4_max_astra_agent.py)"]
        direction LR
        PB["KV-Safe SQLite FTS5 戰術手冊<br/>僅注入新輪 Header，99.3% KV 重用"]
        MON["雙階段 thinking_temperature<br/>+ top_logprobs=8 線上 DeepConf/EAT 早停<br/>+ 高風險工具參數 UQ 攔截閘門"]
        SH3["Super High 3.0<br/>DiffCodeGen 自動邊界 Fuzz<br/>+ 等價分群免 Judge + V1 兩兩淘汰"]
    end

    L3 --> L2

    subgraph L2["Layer 2 · Basalt v0.7.3 8GB 極速引擎 (configs/basalt_config.rtx5060-8gb.json)"]
        ENG["resident-experts 10 GiB (解碼 SSD 0.0%)<br/>+ 彈性 NVFP4 KV (311K+ 上限)<br/>+ max-running=2 + MTP spec=8 + 本機 .prof + Normal CPU"]
    end

    L2 --> L1

    subgraph L1["Layer 1 · Qwen4-Max-Astra Trinity 正交手術 (tools/merge_trinity_basalt.py)"]
        BASE["基底：UkisAI Swift NVFP4 + Heretic v3 + Multilingual-Fix v3.2"]
        TSV["純 CPU FP32 TSV-M 極性正交分離 + 21 點 DAQ 逐列再量化<br/>Heretic 0.20 / QSA 0.65 / GDN 忘卻閘門 0.25 保護"]
        LORA["三強正交全合一：Fable-5 (1.0) + Pi-Agent v4.0 (0.5) + MemoryCitation M6 (0.45 rsLoRA)"]
        LORA --> TSV --> BASE
    end
```

---

### 🔬 為什麼 Qwen4-Max-Astra 能遙遙領先？4 大關鍵工程突破

1. **TSV-M 極性正交融合 ＋ 21 點 DAQ 再量化（把三強全部合在一起不打架）**
   - 傳統線性疊加（`C3_Apex`）會讓不同 LoRA 子空間互相干擾，導致 MMLU-Pro 從高分直接掉回基線 $`\frac{27}{30}`$；
   - 我們在 [`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py) 實作純 CPU 快速 QR 薄 SVD **TSV-M 極性正交分離** ＋ **21 點逐列 int8 DAQ 線搜尋**，將 `Fable-5`（寫碼）＋ `Pi-Agent v4.0`（數理與零英漏）＋ `MemoryCitation M6`（抗假 URL）精準鎖在互不干擾的正交子空間，並保護 Heretic v3 層與 GDN 忘卻閘門。
   - **對照實證**：相比未含 `MemoryCitation` 的正交雙強（`C8_Duo_TSV`），三強完全體 **`Qwen4-Max-Astra` 寫碼總耗時再快 23.3%（175.8s → 134.8s）、數理再快 10.5%、假 URL 誠實度同步拉高至 3×**，同時保有完全相同的頂級寫碼與數理分數！
2. **修正多數開源腳本漏掉的 `use_rslora: true`（6.93 倍縮放差距）**
   - `MemoryCitation M6` 採 `rsLoRA`（縮放係數為 $`\frac{\alpha}{\sqrt{r}}`$ 而非 $`\frac{\alpha}{r}`$）與逐模組 `alpha_pattern`，在 $`r=48`$ 下差了將近 7 倍。我們的融合工具原生支援 PEFT `use_rslora`、`alpha_pattern` 與精確 Qwen4 GDN V-head 置換，並對輸出 `.basalt` 進行全區塊 SHA-256 驗證。
3. **繁中 8 GB 顯卡的引擎真相：`resident-experts` ＋ 彈性 `NVFP4 KV` ＋ `MTP (spec=8)` 完勝預設配置**
   - 實機 10 組引擎對照證實：英文原版訓練的 `dflash2` 套在繁中 Swift-Heretic 模型上會因語氣分佈偏移導致接受率暴跌並多吃 0.5–0.7 GiB 顯存；改採 **`resident-experts (10 GiB)` ＋ 彈性 `kv=nvfp4` ＋ `max-running=2` ＋ `MTP (spec=8)` ＋ 本機 `.prof` ＋ `Normal` CPU 優先權**，直接把解碼期 SSD 分頁壓到 **0.0%**、冷啟動首字縮短至 **0.3–0.4s**、12K 預填衝破 **4,005 tok/s**！
4. **零依賴 Cognition 3.0 測試期推理與自我進化代理（[`agent/qwen4_max_astra_agent.py`](./agent/qwen4_max_astra_agent.py)）**
   - **雙階段 `thinking_temperature`**：寫碼／數理在思考區用 `0.72` 發散找解法、輸出區切 `0.18`（`min_p=0.04`）精準收斂；
   - **線上 `DeepConf-online` ＋ `EAT` 早停 ＋ 高風險工具 UQ 閘門**：開啟 `top_logprobs=8` 即時讀入 Basalt 思考鏈 logprobs 防止鬼打牆空轉，並在執行 `write_file`/`edit_file`/`run_shell` 前攔截低信心腦補參數；
   - **Super High 3.0**：無 `assert` 寫碼題自動觸發 `DiffCodeGen` 邊界 Fuzz ＋ 隔離沙盒實跑等價分群（共識達 $`\ge 75\%`$ 直接依 `Self-Certainty` 選優免 Judge，實測牆鐘耗時直降 **-48.6%**）；遇分歧則跑 $`V_1`$-Infer 兩兩淘汰賽；
   - **KV-Safe `ACE + ReasoningBank` 戰術手冊**：純 stdlib `sqlite3`＋FTS5，絕不改動 `SYSTEM_PROMPT_CORE`，實測前綴快取重用率高達 **99.3%**！

---

### ⚡ 一鍵重現 Qwen4-Max-Astra（純 CPU 約 6 分鐘）

本倉庫不存放 32 GB 二進位模型檔，提供 **100% 公開可重現工具鏈**，一般家用電腦純 CPU 即可完成打包：

#### 1. 準備基底與 3 顆純 Dense LoRA
- 基底 `.basalt`：[`CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt`](https://huggingface.co/CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt) 的 `Swift-Qwen4-35B-A3B-Heretic-NVFP4-Multilingual-Fix.basalt`
- 推論引擎：[Basalt v0.7.3+](https://github.com/jesdga95/basalt)（需 `src/tools` 目錄；**主顯卡必須是 Blackwell sm_120／sm_121**，其他顯卡請走 [GGUF 流程](./docs/GGUF.md)）
- 3 顆純 Dense LoRA，一行指令下載、釘死 Hugging Face commit 並逐檔驗 SHA-256：
  ```bash
  python tools/fetch_loras.py --out ./loras
  ```
  | 本機檔名 | 來源（固定版本） |
  | :--- | :--- |
  | `fable5_adapter.safetensors` | [`banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF/blob/d08636e859248c83d79e0e66c6d08d1d73f89e2f/adapter_bf16.safetensors) 的 `adapter_bf16.safetensors` |
  | `pi_v4_adapter.safetensors` ＋ `pi_v4_config.json` | **Pi-Agent v4.0**：[`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` @ `8c7bd7f57076`](https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA/tree/8c7bd7f57076db42e5ad9b14f41d3978f774b081)（該 repo 根目錄已在 2026-12-15 換成 v5.0，請勿直接抓 `main`） |
  | `memcit_m6_adapter.safetensors` ＋ `memcit_m6_config.json` | [`RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA/tree/028db36c49e5125fea525dbf0868d3fa91d0cfb9/peft/M6_Soup35) 的 `peft/M6_Soup35/` |

#### 2. 執行純 CPU FP32 正交合併（含全區塊 SHA-256 驗證）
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
```

#### 3. 啟動 8 GB 顯卡極速引擎與 Cognition 3.0 測試
```bash
# 使用 configs/basalt_config.rtx5060-8gb.json（先改成你的本機路徑）啟動 Basalt v0.7.3
basalt serve --config configs/basalt_config.rtx5060-8gb.json --more-samplers on

# 執行 Cognition 3.0 單元測試（純 Python stdlib，零外部依賴）
python tests/test_cognition3.py
# 合併工具端對端測試（需 numpy）
python tests/test_merge_hf.py
```

#### 沒有 Blackwell 顯卡？走 GGUF 流程
RTX 40／30 系列、AMD、Apple 都不能跑 Basalt。[`docs/GGUF.md`](./docs/GGUF.md) 用 [`tools/merge_trinity_hf.py`](./tools/merge_trinity_hf.py) 把**同一套 TSV-M 配方**套到 BF16 Hugging Face 權重，再交給 llama.cpp 轉成 GGUF，可在 llama.cpp、LM Studio、Strata 載入。速度數字是 Blackwell＋Basalt 專屬，GGUF 版不會一樣；GGUF 版品質尚未實測。

---

## 🌐 English Documentation

> Also available standalone in [README.en.md](./README.en.md).

### Why **Qwen4-Max-Astra**?

Out of the box on a consumer **8 GB GPU (RTX 5060 8 GB + 32 GB RAM)**, early local `Qwen4-35B-A3B` setups suffered from crippling bottlenecks — especially for **Traditional Chinese (`zh-TW`)** users:
- **Painfully Slow Early Defaults**: Day-1 8 GB local deployments ran at just **17.7–24.1 tok/s decode**, crawled at **435.5 tok/s prefill** (**34.1s wait** for a 16K prompt!), and capped out at **32K context**.
- **Broken Traditional Chinese**: Stock Qwen4 leaked **238 Simplified characters per 10,000 chars** plus random English slips — while blunt `lm_head` banning broke Japanese Kanji (`国 / 学 / 駅`).
- **97% Refusals**: Stock alignment refused $`\frac{97}{100}`$ security research, red-teaming, and creative prompts.

**Qwen4-Max-Astra (Formosa Edition)** overhauls **all 3 layers simultaneously** — **Pure-CPU FP32 TSV-M + DAQ Weight Surgery** × **Basalt v0.7.3 8 GB Engine Tuning** × **Zero-Dependency Cognition 3.0 Test-Time Scaling Agent** — turning a single **8 GB RTX 5060** desktop into an uncensored, blazing-fast Traditional Chinese powerhouse with **zero cloud training GPUs**:

### Headline Benchmarks (Same RTX 5060 8 GB PC)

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

### Repository Layout

| Path | Description |
| :--- | :--- |
| [`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py) | Pure-CPU FP32 TSV-M + DAQ + rsLoRA merger for `.basalt` v2 packs (with `--self-test` & SHA-256 verification) |
| [`tools/merge_trinity_hf.py`](./tools/merge_trinity_hf.py) | Same TSV-M recipe for BF16 Hugging Face checkpoints → llama.cpp GGUF (non-Blackwell path, see [`docs/GGUF.md`](./docs/GGUF.md)) |
| [`tools/fetch_loras.py`](./tools/fetch_loras.py) | Downloads every adapter pinned to a Hugging Face commit and verifies SHA-256 |
| [`tools/astra_merge_core.py`](./tools/astra_merge_core.py) | Shared PEFT loading, TSV-M merge and protection-mask math |
| [`configs/basalt_config.rtx5060-8gb.json`](./configs/basalt_config.rtx5060-8gb.json) | Battle-tested Basalt v0.7.3 config for 8 GB VRAM + 32 GB RAM |
| [`agent/qwen4_max_astra_agent.py`](./agent/qwen4_max_astra_agent.py) | Pure-stdlib Cognition 3.0 ACP agent (`thinking_temperature`, `DeepConf-online`/`EAT`, Tool UQ, Super High 3.0, SQLite FTS5 Playbook) |
| [`agent/strata_s2t.json`](./agent/strata_s2t.json) | Taiwan Traditional Chinese OpenCC character & phrase table |
| [`tests/test_cognition3.py`](./tests/test_cognition3.py) | Unit tests for Cognition 3.0 modules |
| [`tests/test_merge_hf.py`](./tests/test_merge_hf.py) | End-to-end merger test on a synthetic Qwen4-layout checkpoint |
| [`benchmarks/results/`](./benchmarks/results/) | Raw JSON benchmark outputs backing every reported result |

---

### 🙏 Credits & Upstream Attribution

- **Qwen Team** (`Qwen4-35B-A3B`) · **UkisAI** (`Swift-Qwen4-35B-A3B`) · **OS-Software** (`Heretic v3`)
- **LPFchan** (`Multilingual-Fix v3.2`) · **Baguvics** (`langleak-fix`) · **CreeJee** (`.basalt` base pack)
- **jesdga95 / Basalt** (`basalt v0.7.3` Blackwell NVFP4 KV & MoE runtime)
- **banyohavlusu23** (`Fable-5 Coding Distill`) · **jamesarslan** (`Pi-Agent v4.0`) · **RheinIndustries** (`MemoryCitation-LoRA`)

> If **Qwen4-Max-Astra** helps you run a blazing-fast, uncensored, rock-solid Traditional Chinese AI on an 8 GB GPU, please drop a ⭐ Star to help more Taiwanese & local-LLM developers discover it!
