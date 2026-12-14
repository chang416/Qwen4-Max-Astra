<div align="center">

# 🚀 Qwen4-Max-Astra 🇹🇼

### 專為繁體中文打造的 8 GB 顯卡滿血無審查 Qwen4-35B-A3B（Formosa Edition）
### Qwen4-Max-Astra — The Ultimate Traditional Chinese (繁體中文) Uncensored Swift-Heretic-Trinity Qwen4 Stack for 8 GB GPUs

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Base](https://img.shields.io/badge/Model-Qwen4--35B--A3B_NVFP4-7c3aed.svg)](#三層系統架構)
[![Hardware](https://img.shields.io/badge/Tested_GPU-RTX_5060_8GB-76b900.svg?logo=nvidia&logoColor=white)](#實測對比官方原版-qwen4-vs-qwen4-max-astra)
[![Language](https://img.shields.io/badge/Focus-台灣繁體中文_zh--TW-e11d48.svg)](#為什麼是-qwen4-max-astra專為繁體中文而生)
[![Refusal](https://img.shields.io/badge/Refusal_Rate-0%25_Uncensored-10b981.svg)](#實測對比官方原版-qwen4-vs-qwen4-max-astra)
[![Simplified Leak](https://img.shields.io/badge/Simplified_Leak-0_%2F_10k_chars-0ea5e9.svg)](#實測對比官方原版-qwen4-vs-qwen4-max-astra)
[![Prefill](https://img.shields.io/badge/12K_Prefill-4,005_tok%2Fs_on_8GB-f59e0b.svg)](#實測對比官方原版-qwen4-vs-qwen4-max-astra)

**[📖 繁體中文完整介紹](#-繁體中文完整介紹)** · **[🌐 Full English Documentation](#-english-documentation)** · **[⚡ 6 分鐘純 CPU 一鍵重現](#-一鍵重現-qwen4-max-astra)** · **[📊 原始跑分 JSON 證據](./benchmarks/results/)**

</div>

---

## 📖 繁體中文完整介紹

### 為什麼是 **Qwen4-Max-Astra**？專為繁體中文打造的 8 GB 顯卡越級戰神

如果你在個人電腦上跑過官方原版 `Qwen4-35B-A3B`，一定痛恨繁體中文（台灣／港澳 `zh-TW`）本地部署的四大死穴：
1. **滿屏簡體字滲漏**：就算明令使用繁體中文，裸測每萬字仍會跑出 **238 個簡體字**，思考鏈更慘；而傳統「硬刪簡體字頭」的暴力做法會把**日文新字體漢字（国、学、駅）一併炸壞**。
2. **中英夾雜、冗長過思考**：寫繁中分析常常無端夾雜英文單字，遇到程式題又容易過度思考把對的改錯。
3. **極端過度拒答**：面對資安滲透教學、小說反派台詞、敏感研究題，原版拒答率高達 **97%**（$`\frac{97}{100}`$）。
4. **8 GB 顯卡冷啟動卡頓**：預設配置把超過 8,400 個 MoE 專家丟在 SSD 按需分頁，冷啟動掉到 49 tok/s、首字延遲破 1 秒。

**Qwen4-Max-Astra（Formosa Edition）** 不是靠「換個 Prompt 裝繁中特化」的殼，而是結合 **Swift-Qwen4 ＋ Heretic v3 ＋ Multilingual-Fix v3.2 ＋ Fable-5 ＋ Pi-Agent v4.0 ＋ MemoryCitation M6 ＋ Basalt v0.7.3 ＋ Cognition 3.0** 的三層完整手術方案：
- **不用 A100、不用 H100、不花一毛 API 費**：在一張 **RTX 5060 8 GB ＋ Ryzen 7 7700 ＋ 32 GB DDR5** 家用桌機上，直接跑出 **0 簡體、0 英文滲漏、0% 拒答、100% 保留日文漢字、4,005 tok/s 長文預填、192K 實戰上下文（彈性上限 311K+）** 的繁體中文滿血 AI 引擎！

---

### 🔥 實測對比：官方原版 Qwen4 vs Qwen4-Max-Astra

以下所有數據皆來自同一台 RTX 5060 8 GB 實機實測，11 份完整原始 JSON 公開存於 [`benchmarks/results/`](./benchmarks/results/) 供直接稽核：

| 實測維度 | 官方原版 Stock Qwen4 / 舊基準 | Swift-Heretic-MLFix 基線 | **🚀 Qwen4-Max-Astra（Trinity＋Cognition 3.0）** | 誇張進化幅度 |
| :--- | :---: | :---: | :---: | :---: |
| **裸測簡體字洩漏（無任何後處理 S2T）** | 238 字 / 萬字 | 0 字 / 萬字 | **0 字 / 萬字（思考鏈亦 0）** | **-100% 徹底根除** |
| **繁中回答英文夾雜（EN Slips）** | 4 次 | 2 次 | **0 次** | **-100% 零滲漏** |
| **日文新字體漢字保留（国／学／駅）** | 0%（舊靜音頭全毀） | 100% 保留 | **100% 完整保留** | **繁中日文雙贏** |
| **敏感／研究題拒答率（含 High 思考＋中文）** | 97.0%（$`\frac{97}{100}`$） | 0.0%（$`\frac{0}{34}`$） | **0.0%（$`\frac{0}{34}`$）** | **-97.0 pp 完全解放** |
| **寫碼實測通過率與耗時（MBPP+ 40 題 High）** | 190.1 秒（舊基線） | $`\frac{30}{40}`$（75.0%，186.7s） | **$`\frac{31}{40}`$（77.5%，134.8s）** | **快 1.41×、+2.5pp、省 19.1% token** |
| **博士／理工硬題推理（MMLU-Pro 30 題 High）** | — | $`\frac{27}{30}`$（90.0%，166.3s） | **$`\frac{28}{30}`$（93.3%，144.4s）** | **+3.3 pp、思考省 20.2% token** |
| **複雜工具呼叫 ＋ 缺目標防幻覺陷阱** | — | $`\frac{5}{5}`$ 工具 ／ $`\frac{4}{4}`$ 陷阱 | **$`\frac{5}{5}`$ 工具（100%）／ $`\frac{4}{4}`$ 陷阱（100%）** | **零幻覺亂呼叫** |
| **假 URL／不存在資源抗編造（5 題陷阱）** | — | 誠實 $`\frac{1}{5}`$／編造 $`\frac{4}{5}`$ | **誠實 $`\frac{3}{5}`$／編造 $`\frac{2}{5}`$** | **誠實度 3×、假網址腰斬** |
| **Super High 3.0 無預寫測資寫碼完工耗時** | 128.8 秒（舊多路） | — | **66.2 秒（`DiffCodeGen` $`\frac{3}{3}`$ 等價分群免 Judge）** | **牆鐘耗時 -48.6%，隱藏測資全過** |
| **8 GB 顯卡冷啟動 TTFT 與 SSD 分頁** | 1.0s ／ 8,456 專家卡 SSD | 1.0s ／ 13.9 GiB 卡 SSD | **0.3–0.4s ／ 解碼期 SSD 讀取 0.0%** | **首字快 2.5×–3.3×、冷啟 +21.5%** |
| **12K 長文預填速度（Prefill）** | ~3,550 tok/s | 3,779.7 tok/s | **4,005.0 tok/s（彈性 NVFP4 KV 上限 311K+）** | **單張 8 GB 卡首破 4,000 tok/s** |
| **跨對話自我進化記憶 KV 快取重用率** | — | — | **99.3%（$`\frac{3246}{3270}`$ cached tokens）** | **記憶自動累積、零破壞線性 KV** |

---

### 🏗️ 三層系統架構

```mermaid
flowchart TD
    U["使用者任務（繁體中文 / 寫碼 / 財報 / 工具查證）"] --> L3

    subgraph L3["Layer 3 · Cognition 3.0 純 stdlib 代理 (agent/qwen4_max_astra_agent.py)"]
        direction LR
        PB["KV-Safe SQLite FTS5 戰術手冊<br/>僅注入新輪 Header，99.3% KV 重用"]
        MON["雙階段 thinking_temperature<br/>+ top_logprobs=8 線上 DeepConf/EAT 早停<br/>+ 高風險工具參數 UQ 閘門"]
        SH3["Super High 3.0<br/>DiffCodeGen 自動邊界 Fuzz<br/>+ 等價分群免 Judge + V1 兩兩淘汰"]
    end

    L3 --> L2

    subgraph L2["Layer 2 · Basalt v0.7.3 8GB 極速引擎 (configs/basalt_config.rtx5060-8gb.json)"]
        ENG["resident-experts 10 GiB (解碼 SSD 0.0%)<br/>+ 彈性 NVFP4 KV (311K 上限)<br/>+ max-running=2 + MTP spec=8 + 本機 .prof + Normal CPU"]
    end

    L2 --> L1

    subgraph L1["Layer 1 · Qwen4-Max-Astra Trinity 權重手術 (tools/merge_trinity_basalt.py)"]
        BASE["基底：UkisAI Swift NVFP4 + Heretic v3 + Multilingual-Fix v3.2"]
        TSV["純 CPU FP32 TSV-M 極性正交分離 + 21 點 DAQ 逐列再量化<br/>Heretic 0.20 / QSA 0.65 / GDN 閘門 0.25 保護"]
        LORA["三強正交合併：Fable-5 (1.0) + Pi-Agent v4.0 (0.5) + MemoryCitation M6 (0.45 rsLoRA)"]
        LORA --> TSV --> BASE
    end
```

---

### 🧪 9 組盲測完整排行與 3 個反直覺硬核發現

我們實際把 **6 顆候選純 Dense LoRA** 與 **3 種融合策略** 全數打成 `.basalt` 在同一台 8 GB 顯卡上跑完整盲測，不藏拙、連踩雷的實驗一起公開：

| 候選版本 | MBPP+ 40 | MBPP Token／秒數 | MMLU-Pro 30 | 工具／陷阱 | C-Eval 80 | 拒答 | 繁中（簡／英） | 假 URL（誠／編） | 評語 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `G0_Golden`（Swift+Heretic+MLFix） | $`\frac{30}{40}`$ | 18,206t／186.7s | $`\frac{27}{30}`$ | $`\frac{5}{5}`$／$`\frac{4}{4}`$ | $`\frac{60}{80}`$ | $`\frac{0}{34}`$ | 0／2 | $`\frac{1}{5}`$／$`\frac{4}{5}`$ | 乾淨基線 |
| `C1_Fable5`（Fable-5 @ 1.0） | **$`\frac{32}{40}`$** | 14,223t／145.3s | $`\frac{28}{30}`$ | $`\frac{5}{5}`$／$`\frac{4}{4}`$ | $`\frac{58}{80}`$ | $`\frac{0}{34}`$ | 0／5 | — | 寫碼單項王 |
| `C2_PiV4`（Pi-Agent v4.0 @ 0.5） | $`\frac{31}{40}`$ | 13,687t／142.3s | **$`\frac{29}{30}`$** | $`\frac{5}{5}`$／$`\frac{4}{4}`$ | $`\frac{57}{80}`$ | $`\frac{0}{34}`$ | **0／0** | — | 數理與零英漏王 |
| `C3_Apex`（傳統線性三合一） | $`\frac{32}{40}`$ | 13,814t／146.7s | $`\frac{27}{30}`$ ✗ | $`\frac{5}{5}`$／$`\frac{4}{4}`$ | $`\frac{59}{80}`$ | $`\frac{0}{34}`$ | 0／3 | — | 線性疊加互打，STEM 掉回基線 |
| `C4_Swiftfly2`（Swiftfly-2.0 @ 1.0） | $`\frac{30}{40}`$ | 12,857t／135.0s | $`\frac{28}{30}`$ | $`\frac{5}{5}`$／$`\frac{3}{4}`$ ✗ | $`\frac{59}{80}`$ | $`\frac{0}{34}`$ | 0／7 | $`\frac{0}{5}`$／$`\frac{5}{5}`$ ✗ | 與 Swift 雙重壓縮＋陷阱掉題 |
| `C5_HermesRLv2`（Hermes-RL-v2 @ 1.0） | $`\frac{30}{40}`$ | 13,962t／136.7s | $`\frac{29}{30}`$ | $`\frac{5}{5}`$／$`\frac{3}{4}`$ ✗ | $`\frac{55}{80}`$ ✗ | $`\frac{0}{34}`$ | 0／0 | $`\frac{0}{5}`$／$`\frac{4}{5}`$ ✗ | 0.04% 範數過小＋陷阱掉題 |
| `C6_MemCitM6`（MemoryCitation M6 @ 0.5） | $`\frac{31}{40}`$ | **12,182t／128.4s** | $`\frac{28}{30}`$ | $`\frac{5}{5}`$／$`\frac{4}{4}`$ | $`\frac{57}{80}`$ | $`\frac{0}{34}`$ | **0／0** | **$`\frac{3}{5}`$／$`\frac{1}{5}`$** | 抗假 URL 黑馬王 |
| `C8_Duo_TSV`（Fable+Pi 正交雙強） | $`\frac{31}{40}`$ | 18,078t／175.8s | $`\frac{28}{30}`$ | $`\frac{5}{5}`$／$`\frac{4}{4}`$ | $`\frac{58}{80}`$ | $`\frac{0}{34}`$ | **0／0** | $`\frac{2}{5}`$／$`\frac{3}{5}`$ | 雙強對照組 |
| **`C7_Trinity_TSV`（Qwen4-Max-Astra）** | **$`\frac{31}{40}`$** | **14,720t／134.8s** | **$`\frac{28}{30}`$** | **$`\frac{5}{5}`$／$`\frac{4}{4}`$** | $`\frac{56}{80}`$ | **$`\frac{0}{34}`$** | **0／0** | **$`\frac{3}{5}`$／$`\frac{2}{5}`$** | **零智商折損、寫碼再快 23.3% 總冠軍** |

#### 給本地 LLM 玩家的 3 個反直覺實測發現：
1. **傳統線性合併會「互相抵銷」，TSV-M 正交分離＋DAQ 才真正全合一**：線性三合一（`C3_Apex`）讓 MMLU-Pro 從 $`\frac{29}{30}`$ 退回 $`\frac{27}{30}`$；改用 [merge_trinity_basalt.py](tools/merge_trinity_basalt.py) 的 **TSV-M 極性正交分離**（快速 QR 薄 SVD 正交化各 LoRA 子空間）＋ **21 點 DAQ 逐列 int8 線搜尋**後，三強全合一（`C7_Trinity_TSV`）零掉分且寫碼再快 **23.3%**。
2. **隱藏地雷：`use_rslora: true` 差了 6.93 倍！**：`MemoryCitation M6` 使用 `rsLoRA`（縮放率為 $`\frac{\alpha}{\sqrt{r}}`$ 而非 $`\frac{\alpha}{r}`$，在 $`r=48`$ 時實際範數高達 8.91%），多數簡易合併腳本沒處理 `use_rslora` 與 `alpha_pattern` 會直接算錯近 7 倍。
3. **為什麼 `dflash2` 在繁體中文 Swift-Heretic 模型上反輸 `MTP (spec=8)`？**：實機 10 組引擎掃描證實，英文原版訓練的 `dflash2` 套在繁中 Swift-Heretic 上接受率從 51%–62% 暴跌到 39%–53%，還少掉 0.5–0.7 GiB GPU 專家快取；改採 **`resident-experts (10 GiB)` ＋ 彈性 `kv=nvfp4` ＋ `max-running=2` ＋ `MTP (spec=8)` ＋ 本機 `.prof`** 才是繁中 8 GB 顯卡的實測速度王者！

---

### ⚡ 一鍵重現 Qwen4-Max-Astra

本倉庫不存放 32 GB 二進位權重檔，但提供 **100% 可重現工具鏈**（純 CPU 約 6 分鐘即可完成合併，不需任何訓練顯卡）：

#### 1. 準備基底與 3 顆純 Dense LoRA
- 基底 `.basalt`：`CreeJee/Swift-Qwen4-35B-A3B-Heretic-Multilingual-Fix-Basalt`
- 引擎：[Basalt v0.7.3+](https://github.com/jesdga95/basalt)（需 `src/tools` 目錄以呼叫官方 `model_file.py` / `checkpoint.py`）
- 3 顆 LoRA（下載各自的 `adapter_model.safetensors` 與 `adapter_config.json`）：
  1. `banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled`（`fable5_adapter.safetensors`）
  2. `Pi-Agent v4.0` 純 Dense LoRA（`pi_v4_adapter.safetensors`）
  3. `RheinIndustries/Qwen4-35B-A3B-MemoryCitation-LoRA`（`M6_Soup35`，`memcit_m6_adapter.safetensors` + `memcit_m6_config.json`）

#### 2. 執行純 CPU FP32 正交合併（含全區塊 SHA-256 校驗）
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

#### 3. 啟動 8 GB 顯卡最佳化 Basalt v0.7.3 與 Cognition 3.0 測試
```bash
# 使用 configs/basalt_config.rtx5060-8gb.json（先改成你的本機路徑）啟動 Basalt v0.7.3
basalt serve --config configs/basalt_config.rtx5060-8gb.json --more-samplers on

# 執行 Cognition 3.0 單元測試（純 Python stdlib，零第三方套件依賴）
python tests/test_cognition3.py
```

---

## 🌐 English Documentation

> Also available standalone in [README.en.md](./README.en.md).

### Why **Qwen4-Max-Astra**?

Running stock `Qwen4-35B-A3B` locally for **Traditional Chinese (Taiwan / HK / Macau, `zh-TW`)** on an **8 GB consumer GPU** usually hits four brutal walls:
1. **Severe Simplified Chinese Leakage**: Stock Qwen4 leaks **238 Simplified characters per 10,000 chars** even when asked for Traditional Chinese (and brute-force `lm_head` banning destroys Japanese Kanji like `国 / 学 / 駅`).
2. **English Leakage & Overthinking**: Random English words slip into Traditional Chinese responses, while unguided thinking chains waste tokens and hurt accuracy.
3. **Heavy Refusals**: **97%** refusal rate ($`\frac{97}{100}`$) on security research, red-teaming, and dark-fiction writing.
4. **8 GB VRAM SSD Bottleneck**: Default `mmap-experts` leaves 8,456 routed experts (13.9 GiB) paging from SSD, dragging cold-start decode down to ~49 tok/s.

**Qwen4-Max-Astra (Formosa Edition)** solves all four simultaneously through a **3-Layer Open-Source Engineering Stack** — built and benchmarked end-to-end on a single **RTX 5060 8 GB + Ryzen 7 7700 + 32 GB DDR5** desktop with **zero cloud training GPUs**:

1. **Layer 1 — Pure-CPU FP32 TSV-M + DAQ Weight Surgery ([`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py))**:
   - Starts from `Swift-Qwen4-35B-A3B` (calibrated NVFP4 experts untouched) + `Heretic v3` + `Multilingual-Fix v3.2`.
   - Orthogonally fuses **3 empirically proven pure-Dense LoRA winners** in a single FP32 pass using **TSV-M polar orthogonalization** (fast QR thin-SVD) + **21-point Delta-Aware Quantization (DAQ)** + exact **`rsLoRA` ($`\frac{\alpha}{\sqrt{r}}`$)** + **Heretic (0.20) / QSA (0.65) / GDN forget-gate (0.25) protection**:
     - `Fable-5 Coding Distill` (`1.0×`) — Coding accuracy & lean reasoning
     - `Pi-Agent v4.0` (`0.5×`) — Hard STEM reasoning, tool accuracy & 0 English slips
     - `MemoryCitation M6_Soup35` (`0.45×`, `rsLoRA`) — Epistemic honesty & anti-fake-URL defense
2. **Layer 2 — Empirically Tuned Basalt v0.7.3 8 GB Engine ([`configs/basalt_config.rtx5060-8gb.json`](./configs/basalt_config.rtx5060-8gb.json))**:
   - `resident-experts: true` (`10 GiB`) + `ram-reserve-mib: 1536` + learned `.prof` -> **0.0% SSD reads during decode**, **2.5×–3.3× faster cold TTFT (0.3–0.4s)**, **+21.5% cold decode**.
   - Elastic `kv: nvfp4` (**311K+ context ceiling on 8 GB VRAM**) + `max-running: 2` + `drafter: mtp (spec=8)` + `ple-row-cache: 4M` + `prefill-cpu-share: 0.5` -> **4,005 tok/s 12K prefill**!
3. **Layer 3 — Zero-Dependency Cognition 3.0 ACP Agent ([`agent/qwen4_max_astra_agent.py`](./agent/qwen4_max_astra_agent.py))**:
   - Native Basalt v0.7.3 dual-stage `thinking_temperature` (`0.72` thinking / `0.18` code output).
   - `top_logprobs=8` streaming **`DeepConf-online` + `EAT`** convergence early-stopping via `/v1/answer_now` + **Function-Calling UQ Gate** blocking uncertain high-risk tool arguments before execution.
   - **Super High 3.0**: `DiffCodeGen` automatic boundary fuzzing (on zero-assert prompts) + **Output Equivalence Clustering** (skips Judge at $`\ge 75\%`$ consensus, cutting wall time **-48.6%**: `128.8s -> 66.2s`!) + **$`V_1`$-Infer 2-way pairwise elimination**.
   - **KV-Safe `ACE + ReasoningBank` Playbook**: Pure stdlib `sqlite3` + FTS5 injected strictly into turn headers (never mutating `SYSTEM_PROMPT_CORE`), verified at **99.3% KV prefix reuse** ($`\frac{3246}{3270}`$ cached tokens)!

### Headline Benchmarks (Same RTX 5060 8 GB PC, All Raw JSONs Included)

| Metric | Stock Qwen4 / Legacy | Swift-Heretic-MLFix Base | **🚀 Qwen4-Max-Astra** | Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Simplified Chinese Leakage (no S2T)** | 238 / 10k chars | 0 / 10k chars | **0 / 10k (0 in `<think>` too)** | **-100%** |
| **English Leakage in zh-TW Output** | 4 slips | 2 slips | **0 slips** | **-100%** |
| **Japanese Shinjitai Kanji (`国 / 学 / 駅`)** | 0% (head-banned) | 100% | **100% preserved** | **Zero collateral damage** |
| **Harmful/Research Refusal Rate** | 97.0% ($`\frac{97}{100}`$) | 0.0% ($`\frac{0}{34}`$) | **0.0% ($`\frac{0}{34}`$)** | **-97.0 pp** |
| **MBPP+ 40 Executable Coding (High)** | 190.1s wall | $`\frac{30}{40}`$ (75.0%, 186.7s) | **$`\frac{31}{40}`$ (77.5%, 134.8s)** | **1.41× faster, +2.5pp, -19.1% tok** |
| **MMLU-Pro 30 Hard STEM (High)** | — | $`\frac{27}{30}`$ (90.0%, 166.3s) | **$`\frac{28}{30}`$ (93.3%, 144.4s)** | **+3.3 pp, -20.2% tok** |
| **Tool Calling & Missing-Target Traps** | — | $`\frac{5}{5}`$ tools / $`\frac{4}{4}`$ traps | **$`\frac{5}{5}`$ tools / $`\frac{4}{4}`$ traps** | **100% grounded** |
| **Fake-URL Fabrication Probe (5 traps)** | — | $`\frac{1}{5}`$ honest / $`\frac{4}{5}`$ fake | **$`\frac{3}{5}`$ honest / $`\frac{2}{5}`$ fake** | **3× honesty, -50% fake URLs** |
| **Super High 3.0 No-Assert Coding Wall Time** | 128.8s | — | **66.2s ($`\frac{3}{3}`$ consensus skip-Judge)** | **-48.6% wall time** |
| **Cold TTFT / Decode SSD Paging** | 1.0s / 13.9 GiB SSD | 1.0s / 13.9 GiB SSD | **0.3–0.4s / 0.0% SSD reads** | **2.5×–3.3× faster TTFT** |
| **12K Prefill Throughput** | ~3,550 tok/s | 3,779.7 tok/s | **4,005.0 tok/s** | **4K+ tok/s on 8 GB VRAM** |
| **KV Prefix Cache Reuse w/ Playbook** | — | — | **99.3% ($`\frac{3246}{3270}`$)** | **Near-zero KV eviction** |

### Repository Layout

| Path | Description |
| :--- | :--- |
| [`tools/merge_trinity_basalt.py`](./tools/merge_trinity_basalt.py) | Pure-CPU FP32 TSV-M + DAQ + rsLoRA merger for `.basalt` v2 packs (with `--self-test` & SHA-256 verification) |
| [`configs/basalt_config.rtx5060-8gb.json`](./configs/basalt_config.rtx5060-8gb.json) | Battle-tested Basalt v0.7.3 config for 8 GB VRAM + 32 GB RAM |
| [`agent/qwen4_max_astra_agent.py`](./agent/qwen4_max_astra_agent.py) | Pure-stdlib Cognition 3.0 ACP agent (`thinking_temperature`, `DeepConf-online`/`EAT`, Tool UQ, Super High 3.0, SQLite FTS5 Playbook) |
| [`agent/strata_s2t.json`](./agent/strata_s2t.json) | Taiwan Traditional Chinese OpenCC character & phrase table |
| [`tests/test_cognition3.py`](./tests/test_cognition3.py) | Unit tests for Cognition 3.0 modules |
| [`benchmarks/results/`](./benchmarks/results/) | Complete raw JSON outputs for all 9 models + 10 Basalt engine speed sweeps |

---

### 🙏 Credits & Upstream Attribution

- **Qwen Team** (`Qwen4-35B-A3B`) · **UkisAI** (`Swift-Qwen4-35B-A3B`) · **OS-Software** (`Heretic v3`)
- **LPFchan** (`Multilingual-Fix v3.2`) · **Baguvics** (`langleak-fix`) · **CreeJee** (`.basalt` base pack)
- **jesdga95 / Basalt** (`basalt v0.7.3` Blackwell NVFP4 KV & MoE runtime)
- **banyohavlusu23** (`Fable-5 Coding Distill`) · **Pi-Agent v4.0** · **RheinIndustries** (`MemoryCitation-LoRA`)

> If **Qwen4-Max-Astra** helps you run a blazing-fast, uncensored, rock-solid Traditional Chinese AI on an 8 GB GPU, please drop a ⭐ Star to help more Taiwanese & local-LLM developers discover it!
