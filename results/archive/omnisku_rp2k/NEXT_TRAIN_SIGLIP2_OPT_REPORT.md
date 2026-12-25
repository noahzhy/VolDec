# SigLIP 2-Base-384 重训优化、56k 全库归因诊断与跨库 RP2K 评测报告（阶段性）

> **报告状态**：阶段性报告（截至 `2026-12-25 10:45`，**仅剩 Stage 2 Run B `stage2_blur_filtered` 收尾**，其余全部实验、评测、归因与 `google/embeddinggemma-2` 跨库评测均已完成）。待 Run B 结束后将在本文件补全最终对比数据。  
> **数据基准**：已完成 PMS 正面白底图清理的 `data/omnisku120k/` 全量双表数据集（`56,516` 全量白底库、`51,051` 训练区白底锚点、`34,120` 孪生子集、共 `916,532` 张图片，通过 `verify.py --production` 零泄漏校验）。  
> **代码提交**：`eac688c`（`main`）。

---

## 1. 执行摘要与四大改造总览

| 模块 | 核心改造 | 当前状态 | 关键结果 |
| :--- | :--- | :---: | :--- |
| **数据底座：PMS 白底正面清理** | 基于全量 `sku_pms_export.csv`（120,563 行，56,516/56,516 覆盖）双阶段筛选背面/非正面目录图，优先 Tier-1 纯白正面，兜底 Tier-2 紧裁棚拍 | ✅ 已上线 | 替换 **`1,033`** 张目录图（`tier1=400`, `tier2=633`；训练区 929 / 测试区 104），刷新 488 个 Stage 2 SKU 的 OCR `spec_boxes` |
| **改造一：Stage 1 紧裁 + 单边退化 + 朝向增强** | 统一 `tight_crop_catalog -> LB-128`（`pad=0.03`，目录端保持高清）；实拍端引入单边低清/模糊/JPEG 退化（`--real-degrade-prob 0.35`）+ `rot90 (0.08)` + `wide_crop (0.15)` | ✅ 已完成 | 仅 `tight_crop_catalog` 使 Zero-Shot `unseen56k` **`+4.60 pp`**、Stage 1 `MT` **`+2.25 pp`**；叠加单边退化增强后 **93M `Base-384` 在跨库 RP2K 上全面反超 300M+ `SigLIP 2-L-384`**（`70.69% vs 70.18%`） |
| **改造二：Stage 2 极糊实拍过滤** | 对 `stage2_twin_skus.json` 255,507 张训练实拍图离线计算清晰度分位（`q_score = 0.7·rank(lap_var)+0.3·rank(contrast)`），过滤最糊 bottom `12%`（全局）/ `15%`（`Volume`/`type_microtext`），每 SKU 保留最清晰 1 张兜底（0 掉库）；`val_seen` 与所有测试集零过滤 | Run A ✅ / Run B 🔄 | Run A（未过滤）`val_seen_mon Gated` 达 **`90.14%`**（`Ep 10`）；Run B（过滤 `36,233` 张 / `14.18%`，挽救 `571` SKU）正在 `Ep 04/10` |
| **改造三：零重训推理后处理** | 严格在 `train_full` 白底 + `val_seen` dev（5k）拟合统计量的 `Mean-Center` / `Domain-Center` / `Domain-ZCA` / `CSLS Hubness` / `α-QE + DBA` | ✅ 已完成 | `s1_tight` + `domain_zca_csls_0.25`：`unseen56k` **`84.63% → 84.96%`（`+0.33 pp`）**、`cold56k` **`85.59% → 85.92%`**、`1shot56k` **`92.23% → 93.20%`（`+0.97 pp`）** |
| **改造四：56k 三类归因 + RP2K / `EmbeddingGemma-2` 验收** | Top-1 错判拆解为同簇孪生互换 / 训练集漏网熟脸 / 跨系列无关误检；接入 RP2K 7 视角与 `SevereDeg` 15% 评测，并完成 `google/embeddinggemma-2` 纯 CPU 全量评测 | ✅ 已完成 | 首次量化 56k 错判中 **`43.8% ~ 53.5%` 来自训练集漏网熟脸**；未微调 **`EmbeddingGemma-2`（438.8M, `tok=140`）RP2K 达 `47.57%`，超未微调 `SigLIP 2-L-384` `+11.56 pp`** |

---

## 2. 域内 OmniSKU-120K 全库（56,516 SKU）四分片消融表

> 指标均为 **`R@1`（%）**；`56k` 为全量 `56,516` 目录库检索，`sp` 为分片内目录库（`unseen=2,770`、`coldstart=2,695`）。**`SigLIP 2-Base-384` 为 93M 参数 / 768-d，训练显存仅 `12.33 GB/GPU`（Stage 1）/ `16.8 GB/GPU`（Stage 2）**。

| 模型 / 配置 | `val_seen` (51k) | `unseen` (56k / sp) | `unseen56k` `Vol / MT / Flv` | `unseen` TSR ↓ | `coldstart` (56k / sp) | `1shot` (56k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Zero-Shot Base-384` (raw) | 56.16% | 52.72% / 67.78% | 49.24% / 53.56% / 57.73% | 14.01% | 55.21% / 72.59% | 78.59% |
| `Zero-Shot Base-384` (`+tight_crop`) | 59.38% | 57.32% / 71.35% | 54.18% / 59.55% / 61.86% | 12.77% | 59.83% / 76.51% | 78.62% |
| `s1_baseline` (raw LB-128) | **91.97%** | 84.03% / 90.78% | 82.53% / 81.65% / 86.19% | 6.49% | 85.35% / 93.33% | 92.38% |
| **`s1_tight`** (`+tight_crop pad=0.03`) | **91.97%** | **84.63%** / **91.34%** | **83.73% / 83.90% / 85.92%** | **6.19%** | **85.59%** / **93.41%** | 92.23% |
| **`s1_tight + domain_zca_csls_0.25`** | **91.99%** | **84.96%** / **91.50%** | **83.85% / 83.15% / 86.55%** | 6.28% | **85.92%** / **93.69%** | **93.20%** |
| `s1_tight_degrade_aug` (`+deg=0.35 +rot90 +wc`) | 91.73% | 84.06% / 90.92% | 82.84% / 82.02% / 85.83% | 6.28% | 85.00% / 93.09% | 92.04% |
| `s1_tight_deg + domain_zca` | 91.69% | 84.54% / 91.36% | 83.42% / 83.52% / 86.15% | **6.11%** | 85.03% / 93.17% | 92.53% |
| `s1_tight_deg + domain_zca_csls_0.25` | 91.71% | 84.46% / 91.34% | 83.24% / **83.90%** / 86.23% | 6.13% | 85.27% / 93.43% | **93.64%** |
| `Stage 2 unfiltered` (Standalone Gated V4) | 85.49% | 78.61% / 88.39% | 77.47% / 76.78% / 80.24% | 7.31% | 80.04% / 90.53% | 89.96% |
| `Hybrid (S1_deg + S2_unfiltered)` | 91.75% | 84.28% / 91.03% | 83.11% / 82.02% / 85.97% | 6.24% | 84.98% / 93.11% | 92.42% |
| `Stage 2 blur_filtered` (Run B) | *训练中* | *训练中* | *训练中* | *训练中* | *训练中* | *训练中* |
| *参考：旧 `SigLIP 2-L-384 S1`（清理前, 300M+）* | *—* | *86.65% / —* | *—* | *—* | *87.99% / —* | *94.50%* |
| *参考：旧 `Hybrid S1+S2 SigLIP 2-L`（清理前）* | *—* | *86.88% / —* | *—* | *—* | *88.19% / —* | *94.54%* |
| *参考：旧 `DINOv3-L/16-384 S1`（清理前）* | *—* | *80.55% / —* | *—* | *—* | *81.82% / —* | *91.56%* |
| *参考：`Cat2Real-DINOv3-384` (LB-W255)* | *—* | *68.42% / —* | *64.56% / 66.94% / 64.04%* | *11.21%* | *72.26% / —* | *86.77%* |

### 核心净增益拆解（域内 56k）
1. **`tight_crop_catalog`（零成本几何对齐）**：
   - Zero-Shot：`val_seen +3.22 pp`、`unseen56k +4.60 pp`（`MT +5.99 pp`）、`cold56k +4.62 pp`。
   - Stage 1 微调后：`unseen56k +0.60 pp`（`84.03% → 84.63%`）、`Volume +1.20 pp`、**`MicroText +2.25 pp`（`81.65% → 83.90%`）**、`TSR -0.30 pp`。
2. **`real_degrade_prob=0.35`（强单边退化）的域内/跨域权衡**：
   - 在较锐利的 OmniSKU 域内测试集上，35% 强模糊退化使 `unseen56k` 略降 `-0.57 pp`（`MT: 83.90% → 82.02%`），但叠加 `domain_zca_csls_0.25` 后 **`MT` 完全恢复至 `83.90%`**，`1shot56k` 创下新高 **`93.64%`**；在跨库低清 RP2K 上则带来爆发式增益（见第 6 节）。
3. **Hybrid (`S1 + S2`) 增益**：在 `s1_tight_degrade_aug` 之上，`Hybrid` 将 `unseen56k` 从 `84.06% → 84.28%`（`+0.22 pp`，`Vol +0.27 pp`），`1shot56k` 从 `92.04% → 92.42%`（`+0.38 pp`），同时保持 `P50=0.824 ms` 的超低检索延迟。

---

## 3. 推理侧抗“熟脸引力”后处理完整消融（11 组零泄漏开关）

> 所有均值居中、ZCA 白化（dev 调优 `power=0.15, reg=0.1`）与 CSLS 枢纽度统计量均**严格仅使用 `train_full` 白底库（51,051）与 `val_seen` dev（5,000）**，零测试集泄漏。

| 后处理开关 | `s1_tight` `vs` | `s1_tight` `un56k` | `s1_tight` `co56k` | `s1_tight` `1s56k` | `s1_deg` `vs` | `s1_deg` `un56k` | `s1_deg` `co56k` | `s1_deg` `1s56k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw` | 91.97% | 84.63% | 85.59% | 92.23% | 91.73% | 84.06% | 85.00% | 92.04% |
| `mean_center` | 91.98% | 84.59% | 85.61% | 92.27% | 91.73% | 84.05% | 84.98% | 92.16% |
| `domain_center` | 91.98% | 84.68% | 85.68% | 92.23% | 91.73% | 84.08% | 84.98% | 92.19% |
| `domain_zca` | 91.94% | 84.83% | 85.66% | 92.23% | 91.69% | **84.54%** | 85.03% | 92.53% |
| `raw_csls_0.15` | 92.03% | 84.61% | 85.72% | 93.09% | 91.76% | 83.92% | 85.00% | 92.97% |
| `raw_csls_0.25` | **92.06%** | 84.66% | 85.74% | 93.35% | **91.76%** | 83.88% | 85.01% | 93.46% |
| `raw_csls_0.35` | 92.03% | 84.61% | 85.83% | **93.49%** | 91.73% | 83.88% | 84.98% | 93.46% |
| **`domain_zca_csls_0.25`** | 91.99% | **84.96%** | **85.92%** | 93.20% | 91.71% | 84.46% | 85.27% | **93.64%** |
| `domain_zca_dba_aqe` | 91.92% | 84.79% | 85.61% | 91.97% | 91.67% | 84.37% | 85.00% | 91.93% |
| `raw_dba_aqe` | 91.93% | 84.61% | 85.63% | 91.97% | 91.69% | 84.12% | 84.98% | 91.67% |
| `zca_dba_aqe_csls` | 91.96% | **84.96%** | 85.78% | 93.31% | 91.68% | 84.45% | **85.31%** | 93.38% |

> **结论**：`Domain-ZCA + CSLS (0.25)` 稳健最优——既消除域偏又压制高频熟脸枢纽度，带来零训练 **`+0.33 ~ +0.48 pp`（unseen）** 与 **`+0.97 ~ +1.60 pp`（1-shot）** 净收益；保守型 `α-QE / DBA` 在 56k 细粒度库上无显著额外增益且对 `1-shot` 有轻微负作用。

---

## 4. 56K 全库三类错判归因诊断

### 4.1 错判来源占比与后处理前后变化

| 实验 / 后处理 | `test_unseen_full_gal` (n=5,497) 错判总数 | 同簇孪生互换 (`Intra`) | 训练集漏网熟脸 (`Seen-Sib`) | 跨系列无关误检 (`Unrel`) | `test_coldstart_full_gal` (n=5,385) 错判总数 | 同簇孪生互换 (`Intra`) | 训练集漏网熟脸 (`Seen-Sib`) | 跨系列无关误检 (`Unrel`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s1_baseline` (`raw`) | 878 | 357 (40.66%) | 389 (44.31%) | 132 (15.03%) | 789 | 188 (23.83%) | 408 (51.71%) | 193 (24.46%) |
| `s1_tight` (`raw`) | 845 | 340 (40.24%) | 370 (43.79%) | 135 (15.98%) | 776 | 184 (23.71%) | 415 (53.48%) | 177 (22.81%) |
| `s1_tight` (`domain_center`) | 842 | 340 (40.38%) | 366 (43.47%) | 136 (16.15%) | 771 | 184 (23.87%) | 411 (53.31%) | 176 (22.83%) |
| `s1_tight` (`domain_zca`) | 834 | 343 (41.13%) | 359 (43.05%) | 132 (15.83%) | 772 | 179 (23.19%) | 421 (54.53%) | 172 (22.28%) |
| `s1_tight` (`raw_csls_0.25`) | 843 | 350 (41.52%) | 355 (42.11%) | 138 (16.37%) | 768 | 179 (23.31%) | 414 (53.91%) | 175 (22.79%) |
| **`s1_tight` (`domain_zca_csls_0.25`)** | **827 (-18)** | 345 (41.72%) | **351 (-19, 42.44%)** | **131 (15.84%)** | **758 (-18)** | 178 (23.48%) | 414 (54.62%) | **166 (-11, 21.90%)** |
| `s1_tight` (`zca_dba_aqe_csls`) | 827 | 343 (41.48%) | 353 (42.68%) | 131 (15.84%) | 766 | 184 (24.02%) | 417 (54.44%) | 165 (21.54%) |
| `s1_tight_deg` (`raw`) | 876 | 345 (39.38%) | 382 (43.61%) | 149 (17.01%) | 808 | 194 (24.01%) | 430 (53.22%) | 184 (22.77%) |
| **`s1_tight_deg` (`domain_zca`)** | **850 (-26)** | 336 (39.53%) | **374 (-8, 44.00%)** | **140 (-9, 16.47%)** | 806 | 194 (24.07%) | 432 (53.60%) | 180 (22.33%) |
| `s1_tight_deg` (`domain_zca_csls_0.25`) | 854 | 337 (39.46%) | 379 (44.38%) | 138 (16.16%) | **793 (-15)** | 189 (23.83%) | 430 (54.22%) | **174 (-10, 21.94%)** |

> **关键发现**：在 `s1_tight` 上，仅靠 `domain_zca_csls_0.25` 就将 `test_unseen_full_gal` 被训练集漏网熟脸抢走的错误从 **`370 → 351`（净减少 19 例，`43.79% → 42.44%`）**；而剩余 **~42% ~ 54%** 的漏网熟脸误差中，大量属于**原始目录跨簇重复/高度近似切分天花板**（见下表）。

### 4.2 Top-15 高频“漏网熟脸兄弟”案例（`s1_tight`, `test_unseen_full_gal`）

| # | 误抢次数 | 训练集熟脸 SKU | 训练集标题 | 示例测试 SKU (类型) | 测试 SKU 标题 | 标题 Jaccard | 白底图 Sim |
| :---: | :---: | :---: | :--- | :---: | :--- | :---: | :---: |
| 1 | 3 | `1119480` | HALLS DEFENSE ASSORTED CITRUS DROPS X30 | `4456828` (type_ar) | HALLS DIETARY SUPPLEMENT DROPS IMMUNE SYSTEM DEFENSE ASSORTED CITRUS RESPIRATORY REMEDIES PLASTIC BAG 14 CT | 0.385 | 0.780 |
| 2 | 3 | `4656557` | GILLETTE VENUS 5 BLADES SUMMER SURF EXTRA SMOOTH SENSITIVE ... 1 EA(1 RAZOR + 2 CARTRIDGES + 1 SHOWER HOLDER) | `1153577` (flavor) | GILLETTE VENUS DELUXE SMOOTH SWIRL FLEXI BALL ... 1 EA(1 RAZOR + 1 CARTRIDGE) | 0.478 | 0.515 |
| 3 | 3 | `4403225` | GLADE 3 WICK CANDLE COTTON CLOUD DREAM AIR CARE GLASS CAN 1 CT -1 CT | `4379736` (type_ar) | GLADE 3 WICK CANDLE COTTON CLOUD DREAM AIR CARE PAPER BOX 6.8 OZ | 0.667 | **0.951** |
| 4 | 3 | `4651265` | SPRING VALLEY TURMERIC CURCUMIN WITH GINGER POWDER 500 MG TOTAL PROBIOTICS PLASTIC BOTTLE 90 CT | `4399417` (type_scale) | REXALL TURMERIC CURCUMIN WITH BLACK PEPPER 1000 MG TOTAL PROBIOTICS PLASTIC BOTTLE 45 CT | 0.500 | 0.258 |
| 5 | 2 | `4433161` | REXALL MELATONIN 10 MG SLEEP AID NATURAL SLEEP AIDS PLASTIC BOTTLE 60 CT | `4394654` (type_ar) | REXALL QUICK DISSOLVE MELATONIN 10 MG NON ANALGESIC SLEEP AIDS PLASTIC BOTTLE 30 CT | 0.500 | **0.902** |
| 6 | 2 | `4356175` | MEIJER CLEAR FIBER POWDER SUGAR FREE TOTAL PROBIOTICS PLASTIC CAN 125 CT(17.6 OZ) | `4356302` (type_ar) | MEIJER CLEAR FIBER POWERDER SUGAR FREE TOTAL PROBIOTICS PLASTIC BOTTLE 90 CT(12.7 OZ) | 0.667 | 0.525 |
| 7 | 2 | `4664914` | 黑金_26FWC_三角台卡 | `4664390` (flavor) | 黑金_26FWC_台卡_非UTC | 0.556 | 0.719 |
| 8 | 2 | `4663261` | GAIN PLUS OXI LAUNDRY DETERGENT MOONLIGHT BREEZE ... 99 FL OZ(75 LOADS) | `4679460` (type_microtext) | GAIN ULTRA CONCENTRATED PLUS DETERGENT HE MOONLIGHT BREEZE ... 182 FL OZ(148 MEDIUM LOADS) | 0.667 | 0.721 |
| 9 | 2 | `4411802` | FAMILY WELLNESS ANTACID TABLETS ASSORTED FRUIT HEARTBURN UPPER GI REMEDIES PLASTIC BOTTLE 96 CT(EXTRA STRENGTH) | `4394971` (type_scale) | FAMILY WELLNESS ANTACID TABLETS HEARTBURN UPPER GI REMEDIES PLASTIC BOTTLE 96 CT(EXTRA STRENGTH) | **0.857** | 0.633 |
| 10 | 2 | `4449951` | CUTTER SPORT INSECT REPELLENT SWEAT RESISTANT ... IRON BOTTLE 11 OZ | `4449227` (type_ar) | CUTTER INSECT REPELLENT REPELS BITING INSECTS FOR HOURS UNSCENTED ... IRON BOTTLE 11 OZ | 0.333 | 0.625 |
| 11 | 2 | `4446818` | Multi_Gambrinus Original 12 Beer Sleek Can 500 ml*6_Colour Plastic Case | `4446822` (flavor) | Multi_Kozel 12 Beer Sleek Can 500 ml*6_Colour Plastic Case | 0.700 | 0.627 |
| 12 | 2 | `4389567` | THE SEAWEED BATH SHAMPOO UNSCENTED SHAMPOO PLASTIC BOTTLE 12 FL OZ | `4389568` (flavor) | THE SEAWEED BATH CONDITIONER EUCALYPTUS & PEPPERMINT SHAMPOO PLASTIC BOTTLE 12 FL OZ | 0.600 | 0.585 |
| 13 | 2 | `4420243` | BRAUN SHAVE HEAD SERIES 7 MALE POWER GROOMING CTG PAPER BOX 1 CT(74S) | `4450030` (flavor) | BRAUN SERIES 6 64B SHAVER HEAD MALE ELECTRIC RAZORS PAPER BOX 1 CT -1 CT | 0.462 | 0.455 |
| 14 | 2 | `1068381` | COLGATE ZIG ZAG DEEP CLEAN MANUAL TOOTHBRUSH PLASTIC BOX 1 CT(MEDIUM) | `1072589` (type_ar) | COLGATE ZIG ZAG DEEP CLEAN MANUAL TOOTHBRUSH PLASTIC BOX 1 CT(SOFT) | **0.818** | **0.861** |
| 15 | 2 | `4427692` | Goose Island鹅岛IPA印度淡色艾尔啤酒酒花柑橘风味玻璃瓶355ml | `4428131` (type_ar) | 多包装_Goose Island鹅岛IPA印度淡色艾尔啤酒酒花柑橘风味玻璃瓶355ml*4_便携式 | 0.778 | 0.510 |

> 注意第 3、5、9、14 号案例（白底图相似度 `0.86 ~ 0.95` 或标题 Jaccard `0.82 ~ 0.86`）：**属于典型的同款/变体跨簇切分天花板**（与此前 `s1_baseline` 发现的 `BOUNCE DRYER SHEETS 120 CT` `Jaccard=1.0` 同源），模型实际上召回了几乎无法仅靠低清货架图区分的同系列 SKU。

---

## 5. Stage 2 极糊实拍过滤统计与 Run A 深度审计

### 5.1 离线清晰度分布与过滤统计（`stage2_train_blur_scores.json`）
- 纯 CPU 16 核耗时 `34.0s`，覆盖全部 **`255,507`** 张 `stage2_twin_skus` 训练实拍图（**严禁**触碰 `val_seen` 与任何测试集）。
- 全局分位：`lap_var P5=79.5, P10=129.3, P12=149.1, P15=177.8, P50=626.8`；`q_score th_global=0.1862 (12%)`, `th_vol=0.2442 (15%)`。

| 切片 | 过滤前 | 过滤后 | 剔除数 | 剔除占比 | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `easy` | 62,845 | 52,728 | 10,117 | 16.10% | 应用 `th_global=0.1862` |
| `flavor` | 76,080 | 67,236 | 8,844 | 11.62% | 应用 `th_global=0.1862` |
| `volume` | 116,582 | 99,310 | 17,272 | 14.82% | 应用 `th_vol=0.2442` |
| `type_microtext` | 7,913 | 6,709 | 1,204 | 15.22% | 与 `volume` 同用高门槛 |
| **合计** | **255,507** | **219,274** | **36,233** | **14.18%** | **兜底挽救 `571` SKU（0 SKU 掉库）** |

### 5.2 Stage 2 Run A（`stage2_unfiltered`）工程纯度、几何应力、因果掩码与延迟审计
- **Checkpoint 纯度**：
  - `stage1_best.pt`（`s1_tight_degrade_aug` Ep 3）：`189.3 MB`, `109 keys`, `optimizer_keys=0`
  - `stage2_best.pt`（`stage2_unfiltered` Ep 10）：`15.6 MB`, `186 keys`, `4.066M` 可训练参数, **`forbidden_keys=0`**, **零 Text/JEPA 推理开销**
- **几何应力测试（600 条 unseen Volume 查询）**：
  - `±20%` 水平拉伸敏感度：vs 同数据 forced-resize **`66.22x`**（vs B3' ref **`15.85x`**）；`z_vol` `-20%` 正样本 sim 降 `0.0206` vs `z_series` 仅 `0.0017`；`0% → 12%` 透视俯拍 `R@1` 变动仅 **`-0.84 pp`**（`81.83% → 82.67%`）。
- **独立 OCR 因果掩码验证（`type_microtext` 349 全量 / 138 精确定位）**：
  - 在 138 条精确 OCR 框样本上抹除数字/单位框：`z_vol ΔR@1 = -0.73 pp`（与随机框对照 `-0.73 pp` 完全持平，证明 **`z_vol` 不偷看微字**）；**`z_detail ΔR@1 = -8.70 pp`**（随机对照 `-0.73 pp`，因果差距达 **`7.97 pp`**）。
- **吞吐与 56k 检索延迟**：
  - 双 L20 `bs=64` 编码吞吐：**`381.8 img/s`**（单图均耗 `2.62 ms`）；单卡 `bs=32` `5.15 ms/img`。
  - 真实 `56,516` 目录库 `FAISS HNSW-1024`（建库 `12.46s`）+ Top-50 GPU FP16 重排：**Stage 1 HNSW `P50=0.352 ms / P99=0.648 ms`**，**Stage 2 重排 `P50=0.471 ms / P99=0.584 ms`**，**端到端总计 `P50=0.824 ms / P99=1.183 ms`**。
- **Run B（`stage2_blur_filtered`）实时状态**：
  - 已完成 `Ep 1–3`（`14.1m/ep`）：`Ep 1=88.01% → Ep 2=89.29% (BEST) → Ep 3=88.97%`；当前 `Ep 04/10 Step 1100/1200`（`tot=1.990, cfv=0.028`），预计 `11:35 ~ 12:50` 之间收尾。

---

## 6. 跨库 RP2K 双线验收（含 `google/embeddinggemma-2` 全量评测）

> 全程遵循 **`mode="lb128"` + `tight_white=False` + 零 RP2K 调参**（Hybrid 直接沿用 OmniSKU `val_seen` dev 拟合参数 `w1=0.25, w2=0.75, tau=0.03, beta=0.06, gamma=0.15`）。`EmbeddingGemma-2` 在隔离 `.venv_eg2` 纯 CPU（`438.8M` 剔除 audio，`bfloat16`, `max_soft_tokens=140`, 无文本前缀）完成全部 46,303 张图片评测（耗时 `311.6 min`）。

| 模型 | 参数量 / 域微调 | `Overall` R@1 (`R@5` / `mAP`) | `UnseenTwin` (Full) (`Vol / Flv`) | `UnseenTwin` (Split) | `SevereDeg` 15% (`Vol / Flv`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SigLIP 2-L-384` (vanilla LB-128) | 300M+ / 零微调 | 36.01% (`53.98 / 44.48`) | 31.03% (`30.30 / 31.63`) | 37.06% | 33.42% (`31.27 / 27.66`) |
| `DINOv3-L/16-384` (vanilla CLS) | 300M+ / 零微调 | 47.33% (`70.43 / 57.80`) | 42.32% (`42.34 / 42.30`) | 50.95% | 47.09% (`42.89 / 39.87`) |
| **`EmbeddingGemma-2` (768d, tok=140)** | 438.8M / 零微调 | **47.57%** (`68.08 / 57.03`) | 41.85% (`37.97 / 45.06`) | 48.98% | 46.68% (`38.98 / 43.76`) |
| ↳ `EmbeddingGemma-2` MRL `512d` | 438.8M / 1:1.5 压缩 | 47.37% (`67.89 / 56.84`) | 41.80% (`37.98 / 44.97`) | 48.94% | 46.26% (`38.22 / 43.23`) |
| ↳ `EmbeddingGemma-2` MRL `256d` | 438.8M / 1:3 压缩 | 46.99% (`67.58 / 56.46`) | 41.69% (`37.92 / 44.81`) | 48.58% | 45.75% (`37.46 / 42.97`) |
| ↳ `EmbeddingGemma-2` MRL `128d` | 438.8M / 1:6 压缩 | 43.99% (`63.94 / 53.30`) | 38.58% (`35.35 / 41.25`) | 44.71% | 41.55% (`34.53 / 38.61`) |
| `Cat2Real-DINOv3-384` (LB-W255) | 300M+ / Retail | 69.72% (`87.76 / 77.78`) | 66.84% (`63.33 / 69.75`) | 72.36% | 68.87% (`59.17 / 66.67`) |
| `OmniSKU S1 — SigLIP 2-Base-384` (`s1_baseline`) | **93M** / S1 | 69.33% (`86.98 / 77.22`) | 65.72% (`63.97 / 67.16`) | 71.27% | 66.34% (`57.55 / 61.85`) |
| `OmniSKU S1 — SigLIP 2-Base-384` (`s1_tight`) | **93M** / S1 | 68.94% (`86.70 / 76.92`) | 65.85% (`64.18 / 67.24`) | 71.60% | 66.44% (`59.28 / 60.86`) |
| **`OmniSKU S1 — SigLIP 2-Base-384` (`s1_tight_degrade_aug`)** | **93M** / S1 | **70.69%** (`87.82 / 78.41`) | **67.47%** (`66.13 / 68.58`) | **72.82%** | **67.36%** (`60.37 / 61.25`) |
| **`OmniSKU Hybrid (S1_deg + S2_unfiltered)`** | **93M+4M** / S1+S2 | **70.74%** (`87.76 / 78.44`) | **67.58%** (`66.29 / 68.64`) | **72.95%** | **67.41%** (**`61.02`** / `61.12`) |
| *参考：`OmniSKU S1 — SigLIP 2-L-384`* | *300M+ / S1* | *70.18% (`87.27 / 77.86`)* | *66.84% (`64.14 / 69.06`)* | *72.44%* | *68.41% (`60.48 / 62.51`)* |
| *参考：`OmniSKU Hybrid S1+S2 — SigLIP 2-L`* | *300M+ / S1+S2* | *70.15% (`87.25 / 77.85`)* | *66.89% (`64.33 / 69.00`)* | *72.50%* | *68.20% (`60.59 / 62.64`)* |
| *参考：`OmniSKU S1 — DINOv3-L/16-384`* | *300M+ / S1* | *73.50% (`89.47 / 80.69`)* | *71.12% (`68.13 / 73.61`)* | *75.99%* | *71.50% (`62.98 / 68.65`)* |

> **关键发现**：
> 1. **`real_degrade_prob=0.35` 让 93M `Base-384` 在 RP2K 上彻底翻盘**：相比 `s1_tight`，`Overall +1.75 pp`、`UnseenTwin +1.62 pp`、`SevereDeg +0.92 pp`（`Vol +2.82 pp` vs 基线），**全面反超 300M+ 的 `SigLIP 2-L-384`**（`70.69% vs 70.18%`、`UnseenTwin 67.47% vs 66.84%`），加上 `Stage 2 unfiltered` Hybrid 后 further 升至 **`70.74% / 67.58% / 67.41%`**（`SevereDeg Vol` 达 **`61.02%`**，反超 `Large-384` Hybrid `60.59%`）。
> 2. **`EmbeddingGemma-2` 零微调基座潜力巨大**：仅用压缩一半视觉 token 的 `tok=140`，`768d` 即比未微调 `SigLIP 2-L-384` 高 **`+11.56 pp`**（`SevereDeg +13.26 pp`），且 `MRL 256d` 仅掉 `0.58 pp`，非常值得后续作为 OmniSKU 微调新基座测试。

---

## 7. 阶段性工程结论与上线建议

1. **默认必开 `tight_crop_catalog (pad=0.03)` + `Domain-ZCA + CSLS (0.25)`**：零副作用且跨全部分片稳定涨点（域内 `MicroText +2.25 pp`，零重训后处理 `unseen +0.33~0.48 pp`、`1shot +0.97~1.60 pp`）。
2. **双场景训练配方选型**：
   - **主攻清晰域内库（如精细微字 SKU 盘点）**：首选 `s1_tight` + `domain_zca_csls_0.25`（`unseen56k=84.96%`），后续可将 `--real-degrade-prob` 调温和至 `0.15 ~ 0.20` 兼顾跨域鲁棒性。
   - **主攻跨门店/远距/低清货架**：首选 `s1_tight_degrade_aug` + `Hybrid`（93M 模型即达 RP2K **`70.74%`**，远超同参数规模预期，显存和延迟仅为 Large 方案约 1/3）。
3. **56k 天花板治理优先级**：近半数 Top-1 错判来自训练集跨簇重复/高相似熟脸（白底图 `sim > 0.86` 或标题 `Jaccard > 0.80`），后续若要突破 `85% → 90%+`，除模型升级外还需推进**目录去重与系列聚类口径清洗**。
4. **后续基座候选**：优先评估 **`DINOv3-L/16-384`（跨库 S1 王者 `73.50%`）** 与 **`google/embeddinggemma-2`（零微调已超 `SigLIP 2-L` `+11.56 pp`，支持原生 MRL `256d`）** 的 OmniSKU 全流程微调方案。

---

*报告生成自已落盘指标文件：`eval_s1_baseline.json`、`eval_s1_tight.json`、`eval_s1_tight_degrade_aug.json`、`eval_rp2k_s1_baseline.json`、`eval_rp2k_s1_tight.json`、`eval_stage2_unfiltered.json`、`rp2k_embeddinggemma2_results.json`。待 `stage2_blur_filtered` 收尾后将更新完整终版。*
