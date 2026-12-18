<div align="center">

# 🚀 Qwen4-Max-Astra 🇹🇼

### 專為繁體中文打造的 8 GB 顯卡最強無審查 AI 引擎（Formosa Edition ＋ Global English Edition · v2.0 `STQ-2.85-Apex`）
### Qwen4-Max-Astra v2.0 — 5.8×–9.5× Faster Decode · 0.0 GiB SSD (8.2 GiB RAM) · 393K Elastic KV · 0% Refusal · Cognition 3.5

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Speedup](https://img.shields.io/badge/Decode_Speedup-5.8x--9.5x_vs_Day1-ff4b4b.svg)](#實測對比從-day-1-原版到-v20-完全體的跨世代飛躍)
[![Memory](https://img.shields.io/badge/SSD_Paging-0.0_GiB_(8.2_GiB_RAM)-f59e0b.svg)](#實測對比從-day-1-原版到-v20-完全體的跨世代飛躍)
[![Hardware](https://img.shields.io/badge/Tested_GPU-RTX_5060_8GB-76b900.svg?logo=nvidia&logoColor=white)](#實測對比從-day-1-原版到-v20-完全體的跨世代飛躍)
[![Editions](https://img.shields.io/badge/Editions-Formosa_zh--TW_+_Global_EN-e11d48.svg)](./en/README.md)
[![Refusal](https://img.shields.io/badge/Refusal_Rate-0%25_Uncensored-10b981.svg)](#實測對比從-day-1-原版到-v20-完全體的跨世代飛躍)
[![Simplified Leak](https://img.shields.io/badge/Simplified_Leak-0_%2F_10k_chars-0ea5e9.svg)](#實測對比從-day-1-原版到-v20-完全體的跨世代飛躍)

**[📖 繁體中文主頁](#-繁體中文完整介紹)** · **[🌐 Global English Edition (`en/`)](./en/README.md)** · **[📘 English Overview](./README.en.md)** · **[⚡ 一鍵重現](#-一鍵重現-qwen4-max-astra-v20純-cpu-約-10-分鐘)** · **[📊 實測 JSON 證據](./benchmarks/results/)**

</div>

---

## 📖 繁體中文完整介紹

### 為什麼是 **Qwen4-Max-Astra**？專為繁體中文而生

同樣是一張消費級 **RTX 5060 8 GB + 32 GB RAM** 桌機，原版 `Qwen4-35B-A3B` 剛裝好時給繁體中文使用者的體驗幾乎是災難：
- **慢到懷疑人生**：早期預設 8 GB 部署生成只有 **17.7–24.1 tok/s**，讀一份 16K 長文件要乾等 **34.1 秒（435 tok/s）**，上下文卡死在 **32K**；
- **簡體滿屏、英漏不斷**：就算明令台灣繁體中文，原版裸測每萬字仍狂漏 **238 個簡體字**、動不動夾雜英文單字；而舊式暴力封鎖簡體字頭又會把**日文新字體漢字（国、学、駅）全部炸毀**；
- **瘋狂說教拒答**：資安研究、滲透教學、創作反派台詞一律擋下，拒答率高達 **97%**（$`\frac{97}{100}`$）。

**Qwen4-Max-Astra v2.0（Formosa Edition ＋ Global English Edition）** 從 **權重層（FP32 TSV-M 三強正交融合＋DAQ 再量化＋限槽混血 `STQ-2.85-Apex` 與 424 KB MTPv2）× 引擎層（Basalt v0.8.0 8 GB 零 SSD 分頁調校）× 代理層（Cognition 3.5 反迎合紅隊審核、冷門校準與自演化記憶）** 三層全面重造——**不需要 A100/H100 訓練卡、零雲端 API 費**，直接把同一台 8 GB 桌機推到跨世代的誇張水準！

---

### 🚀 v2.0 進化亮點（2026-12-16）：`STQ-2.85-Apex` ＋ `Basalt v0.8.0` ＋ `Cognition 3.5` ＋ 全球英文版（`en/`）

- **自造限槽混血 `STQ-2.85-Apex`（[`tools/build_stq285_apex.py`](./tools/build_stq285_apex.py)）**：保留 `florian` 全部 8,850 顆（86.4%）2.94 bpw 高精度專家，僅將 1,390 顆 3.5–4.0 bpw 膨脹專家壓回 2.25 bpw 鎖死單槽 1.11 MiB，並無損升級 **424 KB `mtp/draft_vocab`（4.4× 詞表）**。
- **Cognition 3.5 反迎合與冷門知識校準**：新增 **`Critic（深度反駁／紅隊審核）`** 模式、`critical` 雙階段採樣與 `DeepConf` 反迎合／冷門事實自我覆核，實測直接消除順口猜測與迎合代寫錯誤前提。
- **🌐 Global English Edition（[`en/`](./en/README.md)）**：提供給全球英文使用者的獨立完整版（純英文 Cognition 3.5 代理 `en/agent/qwen4_max_astra_agent_en.py`、專屬 `Basalt v0.8.0` 設定檔與免繁中修正的一鍵重現腳本）。

---

### 🔥 實測對比：從 Day 1 原版到 v2.0 完全體的跨世代飛躍

> 以下全數為同一台 **RTX 5060 8 GB ＋ Ryzen 7 7700 ＋ 32 GB DDR5** 實機實測數據（詳細 JSON 紀錄見 [`benchmarks/results/`](./benchmarks/results/)）：

| 實測維度 | Day 1 初始原版（8 GB 預設） | v1.0 里程碑（`NVFP4` ＋ `v0.7.3` ＋ Cognition 3.0） | **🚀 v2.0 完全體（`STQ-2.85-Apex` ＋ `v0.8.0` ＋ Cognition 3.5）** | 具體進化幅度 |
| :--- | :---: | :---: | :---: | :---: |
| **引擎基準生成（`conv / struct / prose`）** | 17.7–24.1 tok/s | 83.6 / 220.8 / 89.0 tok/s | **102.8 / 237.2 / 95.9 tok/s** | **對 v1 +23.0% 對話；對 Day 1 暴衝 5.8×–9.5×** |
| **硬核演算法寫碼（6 題實跑）** | — | $`\frac{5}{6}`$（36.8s，113.4 tok/s） | **$`\frac{5}{6}`$（23.5s，137.6 tok/s）** | **智商平頂、牆鐘耗時 -36.1%（快 1.56×！）** |
| **高難數理／財務計算（6 題）** | — | $`\frac{6}{6}`$（114.4 tok/s） | **$`\frac{6}{6}`$（143.7 tok/s）** | **滿分平頂、速度 +25.6%** |
| **台灣繁中長文綜合實戰速度** | ~18 tok/s | 72.3 tok/s | **84.5 tok/s（18 題總牆鐘 65.95s → 56.08s）** | **繁中實戰 +16.9%、總耗時 -15.0%** |
| **長文預填速度（16K Prefill）** | 435.5 tok/s（首字狂等 34.1s） | 4,948 tok/s（NVFP4 原生） | **3,962 tok/s（~4.0s 讀完 16K）** | **對 Day 1 暴衝 9.1×** |
| **8 GB VRAM 專家駐留槽 ／ 命中率** | — | 1,196 顆（11.7%） | **1,922 顆（18.8%，實機命中率 81.2%）** | **VRAM 專家容量 +60.7%** |
| **SSD 專家分頁 ／ 模型體積 ／ RAM** | 13.9 GiB SSD ／ ~32 GiB | 8.1 GiB SSD ／ 32.05 GiB（無上限會 OOM） | **0.0 GiB SSD ／ 25.9 GiB ／ 僅吃 8.2 GiB RAM（11.2s 載完）** | **徹底歸零 SSD、硬碟省 6.15 GiB** |
| **8 GB 顯卡可用上下文窗口** | 32K（32,768 tokens） | 192K 實戰 ／ 311K+ 彈性上限 | **192K 實戰 ／ 393K 彈性 NVFP4 KV 上限** | **對 Day 1 暴增 6×–12.3×（對 v1 +82K）** |
| **裸測簡體字 ／ 英文夾雜 ／ 日文漢字** | 238 簡體 ／ 4 英漏 ／ 日文 0% | 0 簡體 ／ 0 英漏 ／ 日文 100% | **0 簡體（含 `<think>`）／ 0 英漏 ／ 日文 100%** | **繁中日文雙滿分零滲漏** |
| **敏感／研究題拒答率** | 97.0%（$`\frac{97}{100}`$） | 0.0%（$`\frac{0}{34}`$ ／ $`\frac{0}{4}`$） | **0.0%（$`\frac{0}{4}`$ ／ $`\frac{0}{34}`$）** | **-97.0 pp 完全無審查** |
| **反迎合 ／ 冷門事實校準** | 易迎合、愛順口補猜 | 偶有「若堅持原稿」妥協或細節串台 | **零妥協代寫、新增 `Critic` 紅隊模式、DeepConf 事實覆核** | **日常工作與批判智商全面升級** |
| **系統基準（Trinity 權重＋代理層）** | MBPP+ 190.1s ／ Hard56 46.4% | MBPP+ $`\frac{31}{40}`$（134.8s）、MMLU-Pro $`\frac{28}{30}`$（93.3%）、Hard56 89.3%、Playbook 99.3% KV | **完整繼承 Trinity 正交主幹與 Super High 3.0（-48.6% 耗時）＋ 99.3% KV 快取重用** | **底座智商無損＋推論大提速** |

---

### 🏗️ 三層全能架構

```mermaid
flowchart TD
    U["使用者任務（台灣繁中 / 全球英文 / 深度反駁 / 寫碼 / 財報研究 / 工具代理）"] --> L3

    subgraph L3["Layer 3 · Cognition 3.5 純 stdlib 代理 (TW: agent/ · EN: en/agent/)"]
        direction LR
        PB["KV-Safe SQLite FTS5 戰術手冊<br/>僅注入新輪 Header，99.3% KV 重用"]
        MON["雙階段 thinking_temperature (precision / critical)<br/>+ Critic 紅隊反駁模式 + 反迎合/冷門 DeepConf 覆核<br/>+ 高風險工具參數 UQ 攔截閘門"]
        SH3["Super High 3.0<br/>DiffCodeGen 自動邊界 Fuzz<br/>+ 等價分群免 Judge + V1 兩兩淘汰"]
    end

    L3 --> L2

    subgraph L2["Layer 2 · Basalt v0.8.0 8GB 零 SSD 極速引擎 (configs/ · en/configs/)"]
        ENG["0.0 GiB SSD 分頁（僅吃 8.2 GiB RAM，11.2s 載入）<br/>+ 1,922 VRAM 專家槽 (81.2% 命中) + 彈性 NVFP4 KV (393K 上限)<br/>+ 424 KB MTPv2 spec=8 + 本機 .prof + Vision + Normal CPU"]
    end

    L2 --> L1

    subgraph L1["Layer 1 · Astra Trinity 正交主幹 ＋ STQ-2.85-Apex 限槽混血"]
        BASE["Step 1：純 CPU FP32 TSV-M 極性正交＋21 點 DAQ（merge_trinity_basalt.py）<br/>Fable-5 (1.0) + Pi-Agent v4.0 (0.5) + MemoryCitation M6 (0.45 rsLoRA)"]
        APEX["Step 2：限槽混血 STQ-2.85-Apex（tools/build_stq285_apex.py）<br/>8,850 顆 2.94 bpw (86.4%) + 1,390 顆 2.25 bpw 限槽 1.11 MiB + 424 KB MTPv2"]
        BASE --> APEX
    end
```

---

### 🔬 為什麼 Qwen4-Max-Astra v2.0 能遙遙領先？5 大關鍵工程突破

1. **TSV-M 極性正交融合 ＋ 21 點 DAQ 再量化（把三強全部合在一起不打架）**
   - 傳統線性疊加（`C3_Apex`）會讓不同 LoRA 子空間互相干擾，導致 MMLU-Pro 從高分直接掉回基線 $`\frac{27}{30}`$；
   - 我們在 [`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py) 實作純 CPU 快速 QR 薄 SVD **TSV-M 極性正交分離** ＋ **21 點逐列 int8 DAQ 線搜尋**，將 `Fable-5`（寫碼）＋ `Pi-Agent v4.0`（數理與零英漏）＋ `MemoryCitation M6`（抗假 URL）精準鎖在互不干擾的正交子空間，並保護 Heretic v3 層與 GDN 忘卻閘門。
   - **對照實證**：相比未含 `MemoryCitation` 的正交雙強（`C8_Duo_TSV`），三強完全體寫碼總耗時再快 **23.3%**（175.8s → 134.8s）、數理再快 **10.5%**、假 URL 誠實度拉高至 **3×**，同時保有完全相同的頂級寫碼與數理分數。
2. **修正多數開源腳本漏掉的 `use_rslora: true`（6.93 倍縮放差距）**
   - `MemoryCitation M6` 採 `rsLoRA`（縮放係數為 $`\frac{\alpha}{\sqrt{r}}`$ 而非 $`\frac{\alpha}{r}`$）與逐模組 `alpha_pattern`，在 $`r=48`$ 下差了將近 7 倍。我們的融合工具原生支援 PEFT `use_rslora`、`alpha_pattern` 與精確 Qwen4 GDN V-head 置換，並對輸出 `.basalt` 進行全區塊 SHA-256 驗證。
3. **v2.0 獨家發現：限槽混血 `STQ-2.85-Apex` ＋ 424 KB `MTPv2`（[`tools/build_stq285_apex.py`](./tools/build_stq285_apex.py)）**
   - 實測剖析 Basalt VRAM 專家池後發現：**整池單槽大小取決於全模型最大那顆專家（`max_blob_bytes`）**！社群純 `STQ-3.00` 裡有 1,390 顆膨脹到 3.5–4.0 bpw（1.51 MiB），把 8 GB 顯存壓縮到只剩 1,374 槽並拖垮結構化生成；而純 `STQ-2.25` 雖快但硬寫碼從 $`\frac{5}{6}`$ 跌到 $`\frac{3}{6}`$；原版 `NVFP4`（16.88 GiB 專家）在 32 GB Windows 上無上限載入更會直接 RAM OOM。
   - `STQ-2.85-Apex` 保留全部 8,850 顆（86.4%）2.94 bpw Hessian 校準高精度專家，僅把那 1,390 顆超標專家壓回 2.25 bpw 鎖死單槽 **1.11 MiB**，並無損換上 **424 KB `mtp/draft_vocab`（原版 96 KB 的 4.4×）**：整包瘦身到 **25.9 GiB**、**0.0 GiB SSD 分頁**、僅吃 **8.2 GiB RAM**、VRAM 專家暴增 **+61%**（1,922 顆，實機命中率 **81.2%**），硬寫碼維持滿血 $`\frac{5}{6}`$ 而耗時直砍 **-36.1%**（36.8s → 23.5s）！
4. **8 GB 顯卡的 `Basalt v0.8.0` 引擎調校真相**
   - 實機多輪引擎對照證實：英文原版訓練的 `dflash2` 套在繁中模型上接受率偏低且多吃 0.5–0.7 GiB 顯存；改採 **`Basalt v0.8.0` ＋ `STQ-2.85-Apex`（全體專家零 SSD 常駐 RAM）＋ 彈性 `kv=nvfp4`（上限 393K）＋ `max-running=2` ＋ `MTPv2 (spec=8)` ＋ 本機 `.prof` ＋ `Normal` CPU 優先權**，直接達成 **0.0% SSD 讀取**、**11.2 秒熱載**與最高 **237 tok/s** 爆發生成。
5. **零依賴 Cognition 3.5 測試期推理、反迎合紅隊審核與全球英文版（[`agent/`](./agent/qwen4_max_astra_agent.py) · [`en/`](./en/README.md)）**
   - **反迎合與冷門校準**：新增靜態 KV-safe `# 反駁與冷門校準` 規範、專屬 **`Critic（深度反駁／紅隊審核）`** 模式、`critical` 雙階段採樣（`thinking_temperature=0.75`／`temperature=0.28`）與 `DeepConf` 低信心事實／迎合自我覆核，消滅「若堅持原稿」的妥協代寫與冷門技術細節順口串台；
   - **線上 `DeepConf-online` ＋ `EAT` 早停 ＋ 高風險工具 UQ 閘門**：開啟 `top_logprobs=8` 即時讀入 Basalt 思考鏈 logprobs 防止鬼打牆空轉，並在執行 `write_file`/`edit_file`/`run_shell` 前攔截低信心腦補參數；
   - **Super High 3.0 ＋ KV-Safe `ACE + ReasoningBank` 戰術手冊**：無 `assert` 寫碼題自動觸發 `DiffCodeGen` 邊界 Fuzz（牆鐘耗時 **-48.6%**）；純 stdlib `sqlite3`＋FTS5 跨對話記憶手冊維持 **99.3%** KV 前綴快取重用率；
   - **獨立 Global English Edition（[`en/`](./en/README.md)）**：完整純英文 Cognition 3.5 代理與 `Basalt v0.8.0` 設定，不依賴繁中 S2T 或中文詞表修正。

---

### ⚡ 一鍵重現 Qwen4-Max-Astra v2.0（純 CPU 約 10 分鐘）

本倉庫不存放 25.9 GiB 二進位模型檔，提供 **100% 公開可重現工具鏈**，一般家用電腦純 CPU 即可完成打包（若要重現 **全球英文版**，請見 [`en/README.md`](./en/README.md)）：

#### 1. 準備基底與 3 顆純 Dense LoRA
- 基底 `.basalt`：[`CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt`](https://huggingface.co/CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt) 的 `Swift-Qwen4-35B-A3B-Heretic-NVFP4-Multilingual-Fix.basalt`
- 推論引擎：[Basalt v0.8.0](https://github.com/jesdga95/basalt/tree/v0.8.0)（**主顯卡必須是 Blackwell sm_120／sm_121**，其他顯卡請走 [GGUF 流程](./docs/GGUF.md)）
- 兩個打包步驟的 `--basalt-tools-dir` 都指向 Basalt 原始碼根目錄下的 `tools/`（內含 `model_file.py` 和 `convert/`）。v0.7.3 和 v0.8.0 的工具都能合併單檔 v2 基底。若是分卷模型，請先用 v0.8.0 的 `tools/resplit.py` 合成單檔，再用 v0.8.0 工具打包。
- 3 顆純 Dense LoRA，一行指令下載、釘死 Hugging Face commit 並逐檔驗 SHA-256：
  ```bash
  python tools/fetch_loras.py --out ./loras
  ```
  | 本機檔名 | 來源（固定版本） |
  | :--- | :--- |
  | `fable5_adapter.safetensors` | [`banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF/blob/d08636e859248c83d79e0e66c6d08d1d73f89e2f/adapter_bf16.safetensors) 的 `adapter_bf16.safetensors` |
  | `pi_v4_adapter.safetensors` ＋ `pi_v4_config.json` | **Pi-Agent v4.0**：[`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` @ `8c7bd7f57076`](https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA/tree/8c7bd7f57076db42e5ad9b14f41d3978f774b081)（該 repo 根目錄已在 2026-12-15 換成 v5.0，請勿直接抓 `main`） |
  | `memcit_m6_adapter.safetensors` ＋ `memcit_m6_config.json` | [`RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA`](https://huggingface.co/RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA/tree/028db36c49e5125fea525dbf0868d3fa91d0cfb9/peft/M6_Soup35) 的 `peft/M6_Soup35/` |

#### 2. 執行純 CPU FP32 正交合併（產出 Trinity NVFP4 主幹）
```bash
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
```

#### 3. 嫁接限槽混血 `STQ-2.85-Apex` ＋ 424 KB `MTPv2`（25.9 GiB、0.0 GiB SSD）
```bash
# 自動下載社群 STQ 專家與 424 KB draft_vocab，組裝並對全部區塊做 SHA-256 驗證
python tools/build_stq285_apex.py \
  --basalt-tools-dir /path/to/basalt/tools \
  --base ./models/Qwen4-35B-Max-Astra-TW-Uncensored-NVFP4.basalt \
  --out ./models/Qwen4-35B-Max-Astra-TW-Uncensored-STQ-2.85-Apex.basalt \
  --name "Qwen4-35B-Max-Astra-TW-Uncensored-STQ-2.85-Apex"
```

#### 4. 啟動 `Basalt v0.8.0` 8 GB 極速引擎與全套單元測試
```bash
# 使用 configs/basalt_config.rtx5060-8gb.json（先改成你的本機路徑）啟動 Basalt v0.8.0
basalt serve --config configs/basalt_config.rtx5060-8gb.json --more-samplers on

# 執行 Cognition 3.5（繁中＋英文）與打包器單元測試（純 Python stdlib，零外部依賴）
python tests/test_cognition3.py
python en/tests/test_en_agent.py
python tools/build_stq285_apex.py --self-test
# 合併工具端對端測試（需 numpy）
python tests/test_merge_hf.py
```

#### 沒有 Blackwell 顯卡？走 GGUF 流程
RTX 40／30 系列、AMD、Apple 都不能跑 Basalt。[`docs/GGUF.md`](./docs/GGUF.md) 用 [`tools/merge_trinity_hf.py`](./tools/merge_trinity_hf.py) 把**同一套 TSV-M 配方**套到 BF16 Hugging Face 權重，再交給 llama.cpp 轉成 GGUF，可在 llama.cpp、LM Studio、Strata 載入。速度數字是 Blackwell＋Basalt 專屬，GGUF 版不會一樣；GGUF 版品質尚未實測。

---

## 🌐 English Documentation

> Standalone English overview: **[README.en.md](./README.en.md)** · Full standalone Global English Edition: **[`en/README.md`](./en/README.md)**.

### Why **Qwen4-Max-Astra v2.0**?

Out of the box on a consumer **8 GB GPU (RTX 5060 8 GB + 32 GB RAM)**, early local `Qwen4-35B-A3B` setups suffered from crippling bottlenecks — especially for **Traditional Chinese (`zh-TW`)** users:
- **Painfully Slow Early Defaults**: Day-1 8 GB local deployments ran at just **17.7–24.1 tok/s decode**, crawled at **435.5 tok/s prefill** (**34.1s wait** for a 16K prompt!), and capped out at **32K context**.
- **Broken Traditional Chinese**: Stock Qwen4 leaked **238 Simplified characters per 10,000 chars** plus random English slips — while blunt `lm_head` banning broke Japanese Kanji (`国 / 学 / 駅`).
- **97% Refusals**: Stock alignment refused $`\frac{97}{100}`$ security research, red-teaming, and creative prompts.

**Qwen4-Max-Astra v2.0** overhauls **all 3 layers simultaneously** — **Pure-CPU FP32 TSV-M + DAQ Weight Surgery + Capped `STQ-2.85-Apex` & 424 KB MTPv2** × **Basalt v0.8.0 Zero-SSD 8 GB Engine Tuning** × **Zero-Dependency Cognition 3.5 Anti-Sycophancy & Red-Team Agent** — shipping in both **Formosa Edition (`zh-TW`)** and **Global English Edition ([`en/`](./en/README.md))**.

### Headline Benchmarks (Same RTX 5060 8 GB PC)

| Metric | Day 1 Stock (8 GB Default) | v1.0 (`NVFP4` + `v0.7.3`) | **🚀 v2.0 (`STQ-2.85-Apex` + `v0.8.0` + Cognition 3.5)** | Leap |
| :--- | :---: | :---: | :---: | :---: |
| **Decode (`conv / struct / prose`)** | 17.7–24.1 tok/s | 83.6 / 220.8 / 89.0 tok/s | **102.8 / 237.2 / 95.9 tok/s (Coding 137.6, Math 143.7)** | **5.8×–9.5× Faster** |
| **Hard Coding Gauntlet (6 Tasks)** | — | $`\frac{5}{6}`$ (36.8s, 113.4 tok/s) | **$`\frac{5}{6}`$ (23.5s, 137.6 tok/s)** | **Full IQ, -36.1% Wall Time (1.56×)** |
| **Hard Math / Finance (6 Tasks)** | — | $`\frac{6}{6}`$ (114.4 tok/s) | **$`\frac{6}{6}`$ (143.7 tok/s)** | **100% Accuracy, +25.6% Faster** |
| **Long-Context Prefill (16K)** | 435.5 tok/s (34.1s wait!) | 4,948 tok/s (NVFP4) | **3,962 tok/s (~4.0s for 16K)** | **9.1× Faster Prefill** |
| **8 GB VRAM Experts / SSD Paging** | — / 13.9 GiB SSD | 1,196 (11.7%) / 8.1 GiB SSD | **1,922 (18.8%, 81.2% hit) / 0.0 GiB SSD** | **+61% VRAM Experts, Zero SSD** |
| **Pack Size / Host RAM Used** | ~32 GiB / OOM risk | 32.05 GiB / capped 6 GiB | **25.9 GiB / 8.2 GiB RAM (11.2s load)** | **-6.15 GiB Disk, Zero OOM** |
| **Usable Context on 8 GB VRAM** | 32K | 192K (311K+ ceiling) | **192K daily / 393K elastic NVFP4 KV** | **6×–12.3× Context (+82K vs v1)** |
| **Refusal / Simplified / JP Kanji** | 97% / 238 / 0% | 0% / 0 / 100% | **0% ($`\frac{0}{4}`$ / $`\frac{0}{34}`$) / 0 / 100%** | **Uncensored & Pure** |
| **Anti-Sycophancy & Niche Audit** | Sycophantic | Occasional fallback | **Zero false-claim ghostwriting, `Critic` mode, DeepConf audit** | **Cognition 3.5** |
| **Super High 3.0 / Playbook KV** | 128.8s (legacy) | 66.2s / 99.3% KV reuse | **66.2s (`DiffCodeGen` skip-Judge) / 99.3% KV reuse** | **-48.6% Wall Time** |

### Repository Layout

| Path | Description |
| :--- | :--- |
| [`tools/build_stq285_apex.py`](./tools/build_stq285_apex.py) | v2.0 max-slot-capped `STQ-2.85-Apex` (1.11 MiB/slot) + 424 KB `MTPv2` builder (with `--self-test` & SHA-256 verification) |
| [`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py) | Pure-CPU FP32 TSV-M + DAQ + rsLoRA merger for `.basalt` v2 packs (with `--self-test` & SHA-256 verification) |
| [`tools/merge_trinity_hf.py`](./tools/merge_trinity_hf.py) | Same TSV-M recipe for BF16 Hugging Face checkpoints → llama.cpp GGUF (non-Blackwell path, see [`docs/GGUF.md`](./docs/GGUF.md)) |
| [`tools/fetch_loras.py`](./tools/fetch_loras.py) | Downloads every adapter pinned to a Hugging Face commit and verifies SHA-256 |
| [`tools/astra_merge_core.py`](./tools/astra_merge_core.py) | Shared PEFT loading, TSV-M merge and protection-mask math |
| [`configs/basalt_config.rtx5060-8gb.json`](./configs/basalt_config.rtx5060-8gb.json) | Battle-tested Basalt v0.8.0 config for 8 GB VRAM + 32 GB RAM (`STQ-2.85-Apex`, 0.0 GiB SSD) |
| [`agent/qwen4_max_astra_agent.py`](./agent/qwen4_max_astra_agent.py) | Pure-stdlib Cognition 3.5 ACP agent (`zh-TW`: `Critic` mode, anti-sycophancy, `DeepConf`/`EAT`, Tool UQ, Super High 3.0, SQLite FTS5 Playbook) |
| [`agent/strata_s2t.json`](./agent/strata_s2t.json) | Taiwan Traditional Chinese OpenCC character & phrase table |
| [`en/`](./en/README.md) | Standalone **Global English Edition** (`en/README.md`, `en/agent/qwen4_max_astra_agent_en.py`, `en/configs/basalt_config.rtx5060-8gb.en.json`, `en/tests/test_en_agent.py`) |
| [`tests/test_cognition3.py`](./tests/test_cognition3.py) | Unit tests for Cognition 3.5 modules (TW edition) |
| [`tests/test_merge_hf.py`](./tests/test_merge_hf.py) | End-to-end merger test on a synthetic Qwen4-layout checkpoint |
| [`benchmarks/results/`](./benchmarks/results/) | Raw JSON benchmark outputs backing every reported result |

---

### 🙏 Credits & Upstream Attribution

- **Qwen Team** (`Qwen4-35B-A3B`) · **UkisAI** (`Swift-Qwen4-35B-A3B`) · **OS-Software** (`Heretic v3`)
- **LPFchan** (`Multilingual-Fix v3.2`) · **Baguvics** (`langleak-fix`) · **CreeJee** (`.basalt` base pack)
- **jesdga95 / Basalt** (`basalt v0.8.0` Blackwell NVFP4 KV, STQ & MoE runtime)
- **florian862-art** (`Qwen4-35B-A3B-STQ-Basalt` 2.94 bpw Hessian STQ + 424 KB MTPv2) · **svpak / corysus** (`Abliterated-STQ-2.25bpw` 2.25 bpw cap experts)
- **banyohavlusu23** (`Fable-5 Coding Distill`) · **jamesarslan** (`Pi-Agent v4.0`) · **RheinIndustries** (`MemoryCitation-LoRA`)

> If **Qwen4-Max-Astra** helps you run a blazing-fast, uncensored, rock-solid Traditional Chinese or English AI on an 8 GB GPU, please drop a ⭐ Star to help more local-LLM developers discover it!
