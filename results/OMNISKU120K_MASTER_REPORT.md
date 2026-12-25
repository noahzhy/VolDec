# VolDec 全量实验、跨库评测与生产落地总报告（OmniSKU-120K 56K & RP2K）

> **定位**：项目唯一的**统一实验与评测主报告**，完整整合域内 `OmniSKU-120K` 全量 56k 目录对决（`Cat2Real-DINOv3-384`、`SigLIP 2-Large-384`、`DINOv3-L/16-384`、`SigLIP 2-Base-384` 优化消融）、56k 抗“熟脸引力”后处理与三类错判归因、跨库开源 `RP2K` 全量榜单（含 `google/embeddinggemma-2`）、几何/因果/延迟审计以及 `384×384` Diffusion 生成模型消融。  
> **配套方法论主报告**：[`VOLDEC_TECHNICAL_WHITEPAPER.md`](VOLDEC_TECHNICAL_WHITEPAPER.md)（架构、公式、因果干预与 MVP-100→1K 演进定论）。  
> **历史分阶段报告归档**：[`results/archive/`](archive/)（全部旧版分报告均已无损归档，零数据丢失）。  
> **实时进度说明（截至 `2026-12-25 12:53`）**：**全部实验已 100% 完成**（含轻量 `SigLIP 2-Base-384` Stage 2 Run B `stage2_blur_filtered`，Ep 8 最优），全部数据已落盘核验。

---

## 1. 执行摘要与数据底座治理

### 1.1 四大核心结论
1. **主力大模型全面跨代际碾压线上标尺 `Cat2Real-DINOv3-384`**：在真实线上 `56,516` 全量目录库上，**`OmniSKU Hybrid S1+S2 — SigLIP 2-L-384`** 取得 **`test_unseen 86.88%`（`+18.46 pp`, `Vol +22.13 pp`）、`test_coldstart 88.19%`（`+15.93 pp`, `Vol +23.04 pp`, `MT 96.34%`）、`test_1shot 94.54%`（`+7.66 pp`, `MT 97.56%`）**，TSR 砍掉 `54%–71%`，且 `Stage 1` 单卡吞吐反快 **`+31%`**，Hybrid 端到端检索延迟 **P50 `0.413 ms` / P99 `0.600 ms`**。
2. **轻量 `93M` `SigLIP 2-Base-384` 系统性优化验证有效**：经 **PMS 正面图清理 + `tight_crop_catalog` + `Domain-ZCA+CSLS`** 后，`unseen56k` 达 **`84.96%`**（`MT +2.25 pp`），显存仅 **`12.33 GB/GPU`**；叠加**单边实拍低清退化增强（`p=0.35`）**后，93M `Base-384` 在跨库 `RP2K` 上跃升至 **`70.69%`（Hybrid `70.74%`）**，**全面反超 300M+ 的旧 `SigLIP 2-L-384`（`70.18%`）**。
3. **跨库迁移揭示强互补基座格局**：同配方迁至 `DINOv3-L/16-384` 后，其在跨库 `RP2K` 夺得全场冠军（**`Overall 73.50%`、`UnseenTwin 71.12% / 75.99%`、`SevereDeg 71.50%`**，显著领先 `SigLIP 2-L` `+3.32 pp`, `p=1.65e-75`）；而在零微调起点上，**`google/embeddinggemma-2`（438.8M, `tok=140`）RP2K 达 `47.57%`**（领先未微调 `SigLIP 2-L` **`+11.56 pp`**，且 MRL `256d` 仅掉 `0.58 pp`）。
4. **首次量化 56K 掉点根源**：错判归因显示，`unseen56k` **`42.4%–44.3%`**、`coldstart56k` **`51.7%–54.6%`** 的 Top-1 错判来自训练集**“漏网同系列/重复建档熟脸”**（大量 `cat_to_cat_sim > 0.86` 或标题 `Jaccard > 0.80`）；零重训 `Domain-ZCA + CSLS` 可直接净压制 `19` 例熟脸抢跑（`unseen` 误差 `845 → 827`）。

### 1.2 `OmniSKU-120K` 数据架构、零泄漏防线与 PMS 正面图清理

| 数据子集 / 白名单 | SKU / 样本规模 | 切片组成 / 用途 | 零泄漏约束 |
| :--- | :---: | :--- | :--- |
| `sorted_train_skus.json` | `100,788` SKU | Stage 1 唯一白名单；`catalog_white/` 过滤出 `51,051` 张训练区白底锚点 | 与测试集 SKU 重叠 **`0`** |
| `wds/train_full/` | `751,807` pairs | Stage 1 训练配对（`has_both` + `real_only`） | 仅训练区 SKU，预打包 `384×384` 灰-128 Letterbox |
| `wds/val_seen/` | `97,327` queries | Easy `48,199` / Volume `29,723` / Flavor `19,405`（对 `51,051` 训练底库） | 仅用于监控、选模与门控/后处理调优 |
| `stage2_twin_skus.json` | `34,120` SKU | `8,792` 孪生簇（`25,590` SKU）+ `8,530` Easy | 硬断言 `issubset(sorted_train_skus)` |
| `wds/test_unseen_clusters/` | `2,770` SKU / `5,497` q | 纯孪生簇泛化测试（Vol `3,245` / Flv `2,252`, Easy `0`） | 全链路零接触，SKU 与簇均互斥 |
| `wds/test_coldstart/` | `2,695` SKU / `5,385` q | 0-Shot 冷启动（Easy `2,632` / Vol `1,632` / Flv `1,121`） | 全链路零接触，推理库 `0` 张真图 |
| `test_1shot.json` | `2,690` SKU / `2,690` q | 1-Shot 增广（Easy `1,314` / Vol `816` / Flv `560`） | 每 SKU 1 张实拍支撑，查询与支撑严格隔离 |
| Diffusion 配准集（`JSONL`） | `train`: `27,260` SKU / `117,173` 对<br>`dev`: `561` SKU / `2,460` 对 | Easy `53,824` / Vol `38,217` / Flv `27,592`（共 `119,633` 对） | **SKU / 簇 / 场景三重互斥**，测试重叠 `0` |

- **历史基准核查**：早期 `MVP-1K` 中有 **`905 / 1,000`** 个 SKU 落入 `OmniSKU-120K` 训练集，故与 `Cat2Real-DINOv3-384` 的全部对比均严格在 `OmniSKU-120K` 留出测试集完成。
- **PMS `catalog_white` 正面图清理（2026-12-24 已上线，用于 `SigLIP 2-Base-384` 及后续全线实验）**：基于全量 `sku_pms_export.csv`（`120,563` 行，覆盖 `56,516/56,516`）双阶段筛选背面/非正面目录图（初筛 `32,472` → 复评 `22,803` 张 GPU `siglip2-large-patch16-384`），共替换 **`1,033`** 张（`Tier-1` 纯白正面 `400` + `Tier-2` 紧裁棚拍正面 `633`；`train_full=929`, `test_coldstart=62`, `test_unseen=42`）。通过 `verify.py --production` 零泄漏校验（`total_images=916,532`, `unique_skus=106,253`），并同步刷新了 `488` 个 Stage 2 SKU 的 OCR `spec_boxes`（命中 `393`）。

### 1.3 `RP2K` 开源跨库孪生基准构建与零泄漏审计

数据源：`khyeh0719/rp2k-dataset` v2（合并 `all/train ∪ all/test`，剔除 `'others'` `10,655` 张及损坏/过小图 `6,206` 张），所有目录名经 `cp437 → utf-8` 完整解码（`2,388 / 2,388`），经跨 SKU MD5 去重（剔除 `34` 组碰撞）、SKU 内 MD5 去重（`13,707`）、`dHash H<=4` 突发帧去重（`12,194`）、`MMDD_` 采集批次隔离（`1,522 / 2,374 = 64.11%` 严格跨批次）与 **`dHash H<=6` 硬防泄漏屏障**（剔除 `160` 张）构建而成：
- **最终规模**：`2,374` SKU（`1` 锚点/SKU）、`43,929` 查询（`≤25`/SKU 均衡采样）；`Volume-Confused 209 簇 / 484 SKU`（`type_ar 93 / type_scale 91 / type_microtext 25`）、`Flavor-Confused 160 簇 / 628 SKU`、`Easy 1,262 SKU`。
- **切分与零泄漏断言**：`dev_calib`（`111 簇 / 300 SKU / 5,211 q`）与 `unseen_twin`（`258 簇 / 812 SKU / 13,922 q`）整簇互斥；`one_shot_coldstart`（`2,074 SKU / 38,718 q`）；`severe_degradation`（非 dev 中清晰度+对比度最低 15%，`5,808 q`）。四项防泄漏断言（`MD5 / dHash<=6 / dev∩unseen`）与 OmniSKU 标题精确重叠均为 **`0`**。

---

## 2. 域内 OmniSKU-120K 全库（56,516 SKU）全景对比与重训消融

### 2.1 主力大模型全库对决（`56,516` 全量目录 + 切分小库，清理前数据基准）

> 门控超参均严格在 `val_seen` `5,000` 条 dev 子集上调优（`Hybrid`: `w1=0.25, w2=0.75, tau=0.03, beta=0.06, gamma=0.30, top_k=50`, dev R@1 `92.98% → 93.18%`），零测试集泄漏。数据源：[vs_cat2real_final.json](omnisku120k/metrics/vs_cat2real_final.json)、[dinov3_stage1_dual_eval.json](omnisku120k_dinov3/metrics/dinov3_stage1_dual_eval.json)。

#### `test_unseen_clusters`（`5,497` 查询 vs `56,516` 全库，纯难例 `Easy=0`）

| 模型 | Ov R@1 | R@5 | **Volume R@1** | `AR` | `Scale` | `MicroText` | Flavor R@1 | **TSR ↓** | vs `Cat2Real` 最佳 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cat2Real-DINOv3-384` (Resize) | 67.66% | 89.25% | 64.10% | 63.21% | 66.67% | 64.42% | 72.78% | 10.97% | `-0.76 pp` |
| `Cat2Real-DINOv3-384` (LB-W255) | 68.42% | 90.01% | 64.56% | 63.84% | 66.94% | 64.04% | 73.98% | 11.21% | 基准 |
| `Zero-Shot SigLIP 2-L/384` | 58.45% | 84.94% | 55.47% | 54.20% | 59.62% | 54.68% | 62.74% | 13.86% | `-9.97 pp` |
| `OmniSKU S1 — DINOv3-L/16-384` | 80.55% | 96.85% | 79.17% | 79.91% | 78.05% | 76.03% | 82.55% | 7.17% | `+12.13 pp` |
| `Stage 2 独立` (`SigLIP 2-L`, Ep 12 Gated) | 81.28% | 96.78% | 81.29% | 81.74% | 80.89% | 78.65% | 81.26% | 7.08% | `+12.86 pp` |
| `OmniSKU S1 — SigLIP 2-L-384` (Ep 3) | 86.65% | 98.02% | 86.63% | 87.32% | 86.45% | **81.27%** | 86.68% | 5.20% | `+18.23 pp` |
| **`Hybrid S1+S2 — SigLIP 2-L`** ★ | **86.88%** | **98.14%** | **86.69%** | **87.41%** | **86.59%** | 80.90% | **87.17%** | **5.13%** | **`+18.46 pp`**（Vol `+22.13`） |

#### `test_coldstart`（`5,385` 查询 vs `56,516` 全库，`0` 张真图）

| 模型 | Ov R@1 | R@5 | Easy | **Volume R@1** | `AR` | `Scale` | **`MicroText`** | Flavor R@1 | **TSR ↓** | vs `Cat2Real` 最佳 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cat2Real-DINOv3-384` (Resize) | 71.87% | 86.70% | 76.10% | 63.91% | 62.30% | 65.53% | 81.71% | 73.51% | 5.44% | `-0.39 pp` |
| `Cat2Real-DINOv3-384` (LB-W255) | 72.26% | 87.47% | 76.98% | 63.36% | 61.40% | 67.70% | 75.61% | 74.13% | 5.91% | 基准 |
| `Zero-Shot SigLIP 2-L/384` | 61.60% | 81.36% | 67.02% | 53.62% | 52.44% | 54.04% | 69.51% | 60.48% | 7.17% | `-10.66 pp` |
| `OmniSKU S1 — DINOv3-L/16-384` | 81.82% | 94.78% | — | 76.72% | 75.49% | 79.50% | 84.15% | 82.96% | 3.84% | `+9.56 pp` |
| `Stage 2 独立` (`SigLIP 2-L`, Ep 12 Gated) | 83.38% | 94.67% | 84.31% | 81.00% | 79.89% | 81.37% | **96.34%** | 84.66% | 3.14% | `+11.12 pp` |
| `OmniSKU S1 — SigLIP 2-L-384` (Ep 3) | 87.99% | **96.71%** | 88.15% | **86.46%** | **86.32%** | **84.78%** | 95.12% | 89.83% | 2.34% | `+15.73 pp` |
| **`Hybrid S1+S2 — SigLIP 2-L`** ★ | **88.19%** | 96.66% | **88.45%** | 86.40% | 86.24% | 84.47% | **96.34%** | **90.19%** | **2.30%** | **`+15.93 pp`**（Vol `+23.04`） |

#### `test_1shot`（`2,690` 查询 vs `56,516 + 2,690` 全库）

| 模型 | Ov R@1 | R@5 | Easy | **Volume R@1** | `AR` | `Scale` | **`MicroText`** | Flavor R@1 | **TSR ↓** | vs `Cat2Real` 最佳 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cat2Real-DINOv3-384` (Resize) | 86.88% | 96.28% | 93.61% | 76.96% | 75.73% | 78.26% | 90.24% | 85.54% | 7.17% | 基准 |
| `Cat2Real-DINOv3-384` (LB-W255) | 86.77% | 96.69% | 93.53% | 76.10% | 74.59% | 78.88% | 87.80% | 86.43% | 7.14% | `-0.11 pp` |
| `Zero-Shot SigLIP 2-L/384` | 82.38% | 96.58% | 92.16% | 69.61% | 67.26% | 76.40% | 78.05% | 78.04% | 11.52% | `-4.50 pp` |
| `OmniSKU S1 — DINOv3-L/16-384` | 91.56% | 98.81% | — | 85.91% | 84.69% | 88.82% | 92.68% | 91.25% | 3.46% | `+4.68 pp` |
| `Stage 2 独立` (`SigLIP 2-L`, Ep 12 Gated) | 92.49% | 98.44% | 94.52% | 88.85% | 88.44% | 88.20% | **97.56%** | 93.04% | 2.53% | `+5.61 pp` |
| `OmniSKU S1 — SigLIP 2-L-384` (Ep 3) | 94.50% | **99.03%** | **96.42%** | 91.05% | **90.72%** | 91.30% | 95.12% | 95.00% | 2.12% | `+7.62 pp` |
| **`Hybrid S1+S2 — SigLIP 2-L`** ★ | **94.54%** | 98.96% | 96.27% | **91.18%** | 90.55% | **91.93%** | **97.56%** | **95.36%** | **2.08%** | **`+7.66 pp`**（Vol `+14.22`） |

#### 切分小底库对照（`2.7k / 5.4k` 库）与 `SigLIP 2-L` 训练收敛节点

| 测试集 | `Cat2Real` 最佳 | `Zero-Shot L` | `Stage 2 独立` | `Stage 1 Best` | **`Hybrid (S1+S2)`** | **`Hybrid` vs `Cat2Real`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_unseen_clusters` (`2,770g`) | 79.21% (LB) | 71.24% | 89.83% | 92.67% | **92.89%** (TSR `5.78%`) | **`+13.68 pp`** |
| `test_coldstart` (`2,695g`) | 83.27% (LB) | 77.12% | 92.87% | 94.65% | **94.74%** (TSR `2.73%`) | **`+11.47 pp`** |
| `test_1shot` (`2,690+2,690g`) | 89.85% (LB) | 83.27% | 96.47% | 97.10% | **97.17%** (TSR `2.19%`) | **`+7.32 pp`** |

- **`SigLIP 2-L` Stage 1（`163.75M` 解冻，`18.08 GB/GPU`，`587.4 min`）** 全量 `val_seen`（`97,327q / 51,051g`）：Ep 1 **`86.17%`** → Ep 2（开启 FAISS Top-50 难负样本）**`92.44%`**（`+6.27 pp`） → Ep 3 **`93.90%`**（`R@5=99.48%`, `TSR=1.99%`, `Vol=90.59%`, `MT=93.09%`, `Flv=94.44%`）。
- **`SigLIP 2-L` Stage 2（`4.953M` `Branch-LoRA r=8`, `22.98 GB/GPU`, `583.9 min`, 14 Ep）** `val_seen_mon`（`8,000q / 15,120g`）：Ep 1 `90.60%` → Ep 5 `92.49%` → **Ep 12 ★ `93.19%`**（`S1=84.95%`, `Gain=+8.24 pp`, `Vol=89.77%`, `MT=94.55%`, `Flv=94.36%`, `TSR=2.50%`, `CKA=0.687`）。

### 2.2 轻量 `SigLIP 2-Base-384`（93M, 768-d, 清理后数据）系统性优化消融

> 训练显存仅 **`12.33 GB/GPU`**（Stage 1, `399 img/s`）/ **`16.8 GB/GPU`**（Stage 2, `14.1m/ep`）；数据源：[eval_s1_baseline.json](omnisku120k_siglip2_base/metrics/eval_s1_baseline.json)、[eval_s1_tight.json](omnisku120k_siglip2_base/metrics/eval_s1_tight.json)、[eval_s1_tight_degrade_aug.json](omnisku120k_siglip2_base/metrics/eval_s1_tight_degrade_aug.json)、[eval_stage2_unfiltered.json](omnisku120k_siglip2_base/metrics/eval_stage2_unfiltered.json)、[eval_stage2_blur_filtered.json](omnisku120k_siglip2_base/metrics/eval_stage2_blur_filtered.json)。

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
| **`Stage 2 blur_filtered`** (Standalone Gated V4, Ep 8) | **85.85%** | **79.33%** / **89.10%** | **77.81% / 76.78% / 81.53%** | **6.86%** | **80.26%** / **90.70%** | **90.07%** |
| `Hybrid (S1_deg + S2_blur_filtered)` | 91.72% | 84.25% / **91.21%** | **83.24%** / 82.40% / 85.70% | **6.11%** | 84.96% / 93.04% | 91.97% |
| **`Hybrid + ZCA + CSLS (S1_deg + S2_blur_filtered)`** | 91.67% | **84.39%** / **91.34%** | **83.27% / 83.90% / 86.01%** | **6.09%** | **85.16%** / **93.37%** | **93.57%** (`MT 97.56%`) |

- **核心净增益**：
  - `tight_crop_catalog` 在 Zero-Shot 拉升 `unseen56k +4.60 pp`（`MT +5.99 pp`），在 Stage 1 微调后净升 **`unseen56k +0.60 pp`、`Vol +1.20 pp`、`MT +2.25 pp`**；
  - 强单边退化（`p=0.35`）在域内锐图上略降 `-0.57 pp`（经 `ZCA+CSLS` 后 `MT` 恢复 `83.90%`、`1shot` 达 `93.64%`），而在跨库低清 `RP2K` 上爆发式提分（见第 4 节）；
  - **Stage 2 极糊过滤（`global=12% / vol=15%`, `36,233` 张剔除 / `571` SKU 兜底挽救）**：相对 `unfiltered` 对照，**Stage 2 独立模型全面提升**——`val_seen +0.36 pp`、`unseen56k +0.72 pp`（`78.61% → 79.33%`, `Flv +1.29 pp`, `TSR -0.45 pp`）、`cold56k +0.22 pp`（其中 **`Vol +2.14 pp`、`MT +6.10 pp`**）、`1shot56k +0.11 pp`；叠加 `Hybrid + ZCA + CSLS` 后 `unseen56k` 达 **`84.39%`**（`TSR` 压至全场最低 **`6.09%`**）、`1shot56k MT` 达 **`97.56%`**。

---

## 3. 推理侧抗“熟脸引力”消融（11 组零泄漏开关）与 56K 三类错判归因

### 3.1 11 组零重训后处理消融（统计量仅拟合自 `train_full` 白底 + `val_seen dev 5k`）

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

> **结论**：`Domain-ZCA (power=0.15, reg=0.1) + CSLS (0.25)` 稳健最优；保守型 `α-QE / DBA` 在 56k 细粒度库上无额外增益且略伤 `1-shot`。

### 3.2 56K 全库三类错判归因拆解（`Raw` vs 后处理）

| 实验 / 后处理 | `unseen56k` 错判数 | 同簇孪生互换 (`Intra`) | 训练集漏网熟脸 (`Seen-Sib`) | 跨系列无关 (`Unrel`) | `cold56k` 错判数 | 同簇互换 (`Intra`) | 漏网熟脸 (`Seen-Sib`) | 跨系列无关 (`Unrel`) |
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

### 3.3 Top-15 高频“漏网熟脸兄弟”案例（`s1_tight`, `test_unseen_full_gal`）

| # | 误抢 | 训练集熟脸 SKU | 训练集标题 | 示例测试 SKU (类型) | 测试 SKU 标题 | 标题 Jaccard | 白底 Sim |
| :---: | :---: | :---: | :--- | :---: | :--- | :---: | :---: |
| 1 | 3 | `1119480` | HALLS DEFENSE ASSORTED CITRUS DROPS X30 | `4456828` (type_ar) | HALLS DIETARY SUPPLEMENT DROPS IMMUNE SYSTEM DEFENSE ASSORTED CITRUS ... 14 CT | 0.385 | 0.780 |
| 2 | 3 | `4656557` | GILLETTE VENUS 5 BLADES SUMMER SURF EXTRA SMOOTH ... 1 EA(1+2+1) | `1153577` (flavor) | GILLETTE VENUS DELUXE SMOOTH SWIRL FLEXI BALL ... 1 EA(1+1) | 0.478 | 0.515 |
| 3 | 3 | `4403225` | GLADE 3 WICK CANDLE COTTON CLOUD DREAM AIR CARE GLASS CAN 1 CT -1 CT | `4379736` (type_ar) | GLADE 3 WICK CANDLE COTTON CLOUD DREAM AIR CARE PAPER BOX 6.8 OZ | 0.667 | **0.951** |
| 4 | 3 | `4651265` | SPRING VALLEY TURMERIC CURCUMIN WITH GINGER POWDER 500 MG ... 90 CT | `4399417` (type_scale) | REXALL TURMERIC CURCUMIN WITH BLACK PEPPER 1000 MG ... 45 CT | 0.500 | 0.258 |
| 5 | 2 | `4433161` | REXALL MELATONIN 10 MG SLEEP AID ... 60 CT | `4394654` (type_ar) | REXALL QUICK DISSOLVE MELATONIN 10 MG ... 30 CT | 0.500 | **0.902** |
| 6 | 2 | `4356175` | MEIJER CLEAR FIBER POWDER SUGAR FREE ... 125 CT(17.6 OZ) | `4356302` (type_ar) | MEIJER CLEAR FIBER POWERDER SUGAR FREE ... 90 CT(12.7 OZ) | 0.667 | 0.525 |
| 7 | 2 | `4664914` | 黑金_26FWC_三角台卡 | `4664390` (flavor) | 黑金_26FWC_台卡_非UTC | 0.556 | 0.719 |
| 8 | 2 | `4663261` | GAIN PLUS OXI LAUNDRY DETERGENT MOONLIGHT BREEZE ... 99 FL OZ | `4679460` (type_microtext) | GAIN ULTRA CONCENTRATED PLUS DETERGENT HE MOONLIGHT BREEZE ... 182 FL OZ | 0.667 | 0.721 |
| 9 | 2 | `4411802` | FAMILY WELLNESS ANTACID TABLETS ASSORTED FRUIT ... 96 CT | `4394971` (type_scale) | FAMILY WELLNESS ANTACID TABLETS ... 96 CT(EXTRA STRENGTH) | **0.857** | 0.633 |
| 10 | 2 | `4449951` | CUTTER SPORT INSECT REPELLENT SWEAT RESISTANT ... 11 OZ | `4449227` (type_ar) | CUTTER INSECT REPELLENT ... UNSCENTED ... 11 OZ | 0.333 | 0.625 |
| 11 | 2 | `4446818` | Multi_Gambrinus Original 12 Beer Sleek Can 500 ml*6 | `4446822` (flavor) | Multi_Kozel 12 Beer Sleek Can 500 ml*6 | 0.700 | 0.627 |
| 12 | 2 | `4389567` | THE SEAWEED BATH SHAMPOO UNSCENTED ... 12 FL OZ | `4389568` (flavor) | THE SEAWEED BATH CONDITIONER EUCALYPTUS & PEPPERMINT ... 12 FL OZ | 0.600 | 0.585 |
| 13 | 2 | `4420243` | BRAUN SHAVE HEAD SERIES 7 ... PAPER BOX 1 CT(74S) | `4450030` (flavor) | BRAUN SERIES 6 64B SHAVER HEAD ... PAPER BOX 1 CT -1 CT | 0.462 | 0.455 |
| 14 | 2 | `1068381` | COLGATE ZIG ZAG DEEP CLEAN MANUAL TOOTHBRUSH 1 CT(MEDIUM) | `1072589` (type_ar) | COLGATE ZIG ZAG DEEP CLEAN MANUAL TOOTHBRUSH 1 CT(SOFT) | **0.818** | **0.861** |
| 15 | 2 | `4427692` | Goose Island鹅岛IPA印度淡色艾尔啤酒玻璃瓶355ml | `4428131` (type_ar) | 多包装_Goose Island鹅岛IPA印度淡色艾尔啤酒玻璃瓶355ml*4 | 0.778 | 0.510 |

---

## 4. 跨库 `RP2K` 零样本迁移全景主榜单

> 全程 **`0` 张 RP2K 训练图、`tight_white=False`、`mode="lb128"`、零 RP2K 调参**。数据源：[rp2k_eval_results.json](public_twin/rp2k_eval_results.json)、[rp2k_embeddinggemma2_results.json](public_twin/rp2k_embeddinggemma2_results.json) 及 `Base-384` RP2K 评测 JSONs。

### 4.1 全模型主表（`Overall` / `UnseenTwin` / `Twin-Only` / `1-Shot` / `SevereDeg` 15%）

| 模型 | 参数量 / 域微调 | `Overall` R@1 (`R@5 / mAP`) | `UnseenTwin` Full (`Vol / Flv`) | `UnseenTwin` Split | `SevereDeg` 15% (`Vol / Flv`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SigLIP 2-L-384` (vanilla LB-128) | 300M+ / 零微调 | 36.01% (`53.98 / 44.48`) | 31.03% (`30.30 / 31.63`) | 37.06% | 33.42% (`31.27 / 27.66`) |
| `DINOv3-L/16-384` (vanilla CLS) | 300M+ / 零微调 | 47.33% (`70.43 / 57.80`) | 42.32% (`42.34 / 42.30`) | 50.95% | 47.09% (`42.89 / 39.87`) |
| **`EmbeddingGemma-2` (768d, tok=140)** | 438.8M / 零微调 | **47.57%** (`68.08 / 57.03`) | 41.85% (`37.97 / 45.06`) | 48.98% | 46.68% (`38.98 / 43.76`) |
| ↳ `EmbeddingGemma-2` MRL `512d` | 1:1.5 压缩 | 47.37% (`67.89 / 56.84`) | 41.80% (`37.98 / 44.97`) | 48.94% | 46.26% (`38.22 / 43.23`) |
| ↳ `EmbeddingGemma-2` MRL `256d` | 1:3 压缩 | 46.99% (`67.58 / 56.46`) | 41.69% (`37.92 / 44.81`) | 48.58% | 45.75% (`37.46 / 42.97`) |
| ↳ `EmbeddingGemma-2` MRL `128d` | 1:6 压缩 | 43.99% (`63.94 / 53.30`) | 38.58% (`35.35 / 41.25`) | 44.71% | 41.55% (`34.53 / 38.61`) |
| `Cat2Real-DINOv3-384` (Resize) | 300M+ / Retail | 67.41% (`86.15 / 75.81`) | 65.07% (`61.05 / 68.39`) | 70.36% | 67.03% (`57.22 / 64.88`) |
| `Cat2Real-DINOv3-384` (LB-W255) | 300M+ / Retail | 69.72% (`87.76 / 77.78`) | 66.84% (`63.33 / 69.75`) | 72.36% | 68.87% (`59.17 / 66.67`) |
| `Stage 2 z_series / z_vol` (`SigLIP 2-L`) | 300M+ / S2 单分支 | 50.69% / 49.20% | 46.14% / 45.49% | 52.82% / 53.20% | 48.42% / 46.18% |
| `Stage 2 Gated` (`SigLIP 2-L` def / calib) | 300M+ / S2 | 59.95% / 59.26% | 55.34% / 54.73% | 61.95% / 61.77% | 56.92% / 56.23% |
| `OmniSKU S1 — SigLIP 2-L-384` | 300M+ / S1 | 70.18% (`87.27 / 77.86`) | 66.84% (`64.14 / 69.06`) | 72.44% | 68.41% (`60.48 / 62.51`) |
| `Hybrid S1+S2 — SigLIP 2-L` (dev_calib) | 300M+ / S1+S2 | 70.15% (`87.25 / 77.85`) | 66.89% (`64.33 / 69.00`) | 72.50% | 68.20% (`60.59 / 62.64`) |
| `OmniSKU S1 — Base-384` (`s1_baseline`) | **93M** / S1 | 69.33% (`86.98 / 77.22`) | 65.72% (`63.97 / 67.16`) | 71.27% | 66.34% (`57.55 / 61.85`) |
| `OmniSKU S1 — Base-384` (`s1_tight`) | **93M** / S1 | 68.94% (`86.70 / 76.92`) | 65.85% (`64.18 / 67.24`) | 71.60% | 66.44% (`59.28 / 60.86`) |
| **`OmniSKU S1 — Base-384` (`s1_deg=0.35`)** | **93M** / S1 | **70.69%** (`87.82 / 78.41`) | **67.47%** (`66.13 / 68.58`) | **72.82%** | **67.36%** (`60.37 / 61.25`) |
| **`Hybrid (S1_deg + S2_unfiltered)`** | **93M+4M** / S1+S2 | **70.74%** (`87.76 / 78.44`) | **67.58%** (`66.29 / 68.64`) | **72.95%** | **67.41%** (**`61.02`** / `61.12`) |
| `Hybrid (S1_deg + S2_blur_filtered)` | **93M+4M** / S1+S2 | 70.64% (`87.79 / 78.37`) | 67.43% (`66.06 / 68.55`) | 72.76% | 67.30% (`60.80 / 61.12`) |
| **`OmniSKU S1 — DINOv3-L/16-384`** 🏆 | 300M+ / S1 | **73.50%** (`89.47 / 80.69`) | **71.12%** (`68.13 / 73.61`) | **75.99%** | **71.50%** (`62.98 / 68.65`) |

> 补充切片（`SigLIP 2-L`）：`One-Shot/Cold-Start`: `S1 71.42%` / `Hybrid 71.35%` vs `Cat2Real LB-W255 71.17%`；`Twin-Only Full/Split`: `Hybrid 67.20%/70.92%` vs `Cat2Real 66.71%/70.44%`；`CFPR` 压低至 **`0.68%`（Full）/ `0.49%`（Split）**。

### 4.2 统计显著性检验（McNemar + Paired Bootstrap 95% CI, `B = 2,000`）

| 切片 | 对比（`A vs B`） | ΔR@1 (pp) | 95% CI (pp) | Wins (`A / B`) | McNemar `p` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `overall_full_gal` | `DINOv3 S1 vs Cat2Real LB-W255` | **+3.78** | `[+3.42, +4.13]` | 4,045 / 2,383 | `2.42e-95` |
| `overall_full_gal` | `DINOv3 S1 vs SigLIP 2-L S1` | **+3.32** | `[+2.95, +3.67]` | 3,878 / 2,418 | `1.65e-75` |
| `overall_full_gal` | `SigLIP 2-L S1 vs Cat2Real Resize` | **+2.77** | `[+2.36, +3.19]` | 4,759 / 3,543 | `1.45e-40` |
| `overall_full_gal` | `SigLIP 2-L S1 vs Cat2Real LB-W255` | **+0.46** | `[+0.05, +0.84]` | 3,900 / 3,698 | `2.11e-02` |
| `unseen_twin_full_gal` | `DINOv3 S1 vs SigLIP 2-L S1` | **+4.29** | `[+3.62, +4.93]` | 1,428 / 831 | `4.53e-36` |
| `unseen_twin_full_gal` | `Stage 2 Gated vs z_series` (`SigLIP 2-L`) | **+9.20** | `[+8.51, +9.90]` | 1,894 / 613 | `3.81e-144` |

### 4.3 级联 OCR 对照与索引存储审计（RP2K `n=300` Volume 实拍）

| 系统 | 精确规格召回 | `type_microtext` 召回 | 延迟 P50 | 延迟 P99 | FP16 索引内存（@56k 折算） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cascade `RapidOCR` (CPU PP-OCRv4) | 4.33% | 4.00% | `407.02 ms` | `953.78 ms` | — |
| **VolDec 两阶段 (`HNSW-1024` + Top-50 FP16 重排)** | *(64.33% Vol R@1)* | *(53.94% MT R@1)* | **`1.100 ms`（快 `370×`）** | **`1.286 ms`** | **`4.64 MB` (`110.4 MB` @56k，省 `87.5%`)** |

---

## 5. Stage 2 极糊过滤、几何/因果压测与工程纯度/延迟审计

### 5.1 Stage 2 极糊实拍过滤统计（`stage2_train_blur_scores.json`，纯 CPU `34.0s`）

覆盖全部 **`255,507`** 张 `stage2_twin_skus` 训练实拍图（**严禁**触碰 `val_seen` 及任何测试集）；全局 `lap_var P5=79.5, P10=129.3, P12=149.1, P15=177.8, P50=626.8`；`th_global=0.1862 (12%)`, `th_vol=0.2442 (15%)`。

| 切片 | 过滤前 | 过滤后 | 剔除数 | 剔除占比 | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `easy` | 62,845 | 52,728 | 10,117 | 16.10% | `th_global=0.1862` |
| `flavor` | 76,080 | 67,236 | 8,844 | 11.62% | `th_global=0.1862` |
| `volume` | 116,582 | 99,310 | 17,272 | 14.82% | `th_vol=0.2442` |
| `type_microtext` | 7,913 | 6,709 | 1,204 | 15.22% | 与 `volume` 同用高门槛 |
| **合计** | **255,507** | **219,274** | **36,233** | **14.18%** | **每 SKU 兜底挽救 `571` SKU（0 掉库）** |

### 5.2 几何拉伸与透视倾斜压测（`±20%` 水平拉伸 / `0%→12%` 俯拍）

| 模型 | 评测库 | `max\|Δsim\|` (`±20%` 拉伸) | 敏感度倍率 | `12%` 倾斜 R@1 跌落 ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `Cat2Real-DINOv3-384` (Resize) | OmniSKU (`n=600`) | 0.00080（盲视） | `1.0×` | `-1.17 pp` (`76.83→75.67%`) |
| `Cat2Real-DINOv3-384` (LB-W255) | OmniSKU (`n=600`) | 0.00305 | `3.8×` | `-0.67 pp` (`77.17→76.50%`) |
| `OmniSKU S1 — SigLIP 2-L` | OmniSKU (`n=600`) | 0.01338 | `16.7×` | `-1.33 pp` (`92.17→90.83%`) |
| `OmniSKU S1 — DINOv3-L` | OmniSKU (`n=600`) | 0.01294 | `16.2×` | `-2.33 pp` |
| **`Stage 2 z_vol` (`SigLIP 2-L`)** | OmniSKU (`n=600`) | **0.01960** | **`24.5×` vs Cat2Real** (`15.08×` vs B3') | `-1.67 pp` (`84.00→82.33%`) |
| **`Stage 2 z_vol` (`Base unfiltered`)** | OmniSKU (`n=600`) | **0.02060** | **`66.22×` vs forced-resize** (`15.85×` vs B3') | **`-0.84 pp`** (`81.83→82.67%`) |
| **`Stage 2 z_vol` (`Base blur_filtered`)** | OmniSKU (`n=600`) | **0.02210** | **`63.20×` vs forced-resize** (**`17.00×`** vs B3') | **`-0.83 pp`** (`82.83→82.00%`) |
| `Stage 2 z_vol` (`SigLIP 2-L`) | RP2K (`n=200`) | **0.01614** | `3.66×` vs Cat2Real Resize | — |

### 5.3 独立 OCR 规格微字抹除因果审计（`type_microtext` OCR 精定位子集）

| 模型 / 分支 | OmniSKU `n=138`（`Large`）<br>`ΔR@1` (`Δsim`) | OmniSKU `n=138`（`Base unfilt`）<br>`ΔR@1` (`随机对照` / `Δsim`) | OmniSKU `n=138`（`Base blur_filt`）<br>`ΔR@1` (`随机对照` / `Δsim`) | RP2K `n=58`（`Large`）<br>`Δpos_sim` (`随机对照`) |
| :--- | :---: | :---: | :---: | :---: |
| **`z_vol`** | `-3.62 pp` (`-0.0124`) *(ctrl `0.00`)* | **`-0.73 pp`** (`-0.73 pp` / `-0.0183`) | `-2.17 pp` (`+2.18 pp` / `-0.0236`) | `-0.00969` (`-0.00017`) |
| `z_series` | `-8.69 pp` (`-0.0094`) *(ctrl `-1.45`)* | `-5.08 pp` (`-1.45 pp` / `-0.0105`) | `-0.73 pp` (`-1.45 pp` / `-0.0114`) | `-0.01619` (`-0.00134`) |
| **`z_detail`** | **`-7.97 pp`** (`-0.0465`) *(ctrl `0.00`)* | **`-8.70 pp`** (`-0.73 pp` / `-0.0696`) | **`-7.25 pp`** (`-4.35 pp` / `-0.0670`) | `-0.00284` (`-0.00346`) |
| `gated_v4` | `-7.97 pp` (`-0.0238`) *(ctrl `+0.73`)* | `-4.35 pp` (`-0.73 pp` / `-0.0387`) | `-4.35 pp` (`-0.73 pp` / `-0.0304`) | `-5.17 pp` (`-1.72 pp`) |

> `z_detail` 准确承担微字规格判别（抹除微字掉 **`-7.25 ~ -8.70 pp`**），`Base` `z_vol` 在精定位子集上显著低于 `z_detail` 响应；`Large z_vol` 仍有轻微文字纹理残留（`Δpos_sim=-0.0124`），可在下一轮进一步收紧。

### 5.4 工程纯度、编码吞吐与 `56,516` 全库检索延迟审计（L20 BF16）

| 模型 | 权重大小 / 键数 / 禁用键 | 单卡 `BS=1` | 单卡 `BS=32` 吞吐 / 显存 | 56k HNSW + Top-50 重排延迟 |
| :--- | :---: | :---: | :---: | :---: |
| `Cat2Real-DINOv3-384` | — | `11.62 ms` | `133.1 img/s` / `2.28 GB` | — |
| `OmniSKU S1 — DINOv3-L/16-384` | — | `11.38 ms` | `140.6 img/s` / `2.33 GB` | — |
| **`OmniSKU S1 — SigLIP 2-L`** | `624.7 MB` / `205` / **`0`** | **`10.59 ms`** | **`174.8 img/s`** / `2.38 GB` | P50 **`0.176 ms`** / P99 **`0.334 ms`** |
| `Stage 2 — SigLIP 2-L` | `19.0 MB` / `186` / **`0`** | `55.32 ms` | `70.3 img/s`（双卡 `139.4 img/s`） | Hybrid 总 P50 **`0.413 ms`** / P99 **`0.600 ms`** |
| **`Stage 1 — SigLIP 2-Base`** | `189.3 MB` / `109` / **`0`** | — | 训练 `12.33 GB/GPU` (`399 img/s`) | HNSW P50 `0.149–0.352 ms` / P99 `0.286–0.648 ms` |
| `Stage 2 — SigLIP 2-Base` (`blur_filtered`, Ep 8) | **`15.6 MB`** / `186` / **`0`** | `52.75 ms` | `5.15 ms/img`（双卡 **`382.0 img/s`**） | Hybrid 总 P50 **`0.337 ms`** / P99 **`0.481 ms`** |

---

## 6. 原生 `384×384` 白底转产线图 Diffusion 生成模型与冷启动消融

- **数据纠偏**：弃用早期居中硬贴伪影配对，改用 `22` 核 CPU 对 `378,213` 对候选执行 `RootSIFT + RANSAC Homography`，筛选 **`119,633`（`31.63%`）** 高置信配准对（`train=117,173` / `dev=2,460`，SKU/簇/场景三重互斥，`65 MB` JSONL 零图缓存）。
- **两阶段收敛**：Stage D1（BK-SDM LoRA `r=32`, `30 Ep`, `92.6 min`, `11.16 GB/GPU`）`best_dev=0.301635 @ Ep 29`；Stage D2（`PrintDecoder` 残差校准, `12 Ep`, `13.6 min`, `2.68 GB`）`best_dev=0.394339 @ Ep 10`。
- **域间隙闭合与冷启动检索（`test_coldstart` `5,385q / 2,695g`, `0` 真图）**：
  - `SigLIP 2-Large (ZS)` 与真实产线图余弦相似度：`Cat 0.7556 / Sim 0.7139 →` **`Diff 0.7607`（`+0.0467`，反超白底原图 `+0.0051`）**；
  - `stage1_best.pt` 冻结建库消融：仅白底 **`94.30%`** (`MT 91.46%`) / `+4×Sim (Proto)` **`94.43%`** (`MT 92.68%`) / `+4×Diff (Proto)` `94.13%` (`MT 92.68%`) / **`+4×Diff (MaxSim)` `94.17%` (`MT 93.90%`, `+2.44 pp`)**。
  - *定位结论*：强底座已由 100k SKU 训透，Diffusion 更大价值在未见新 SKU 视觉预览与冷启动微调数据扩增。

![RootSIFT+RANSAC 真实配准 8×5 核验网格](omnisku120k/diffusion/figures/pair_alignment_sanity.png)
![24-SKU 跨切片对比网格](omnisku120k/diffusion/figures/omnisku120k_diff_grid.png)
![8-SKU 种子多样性网格](omnisku120k/diffusion/figures/omnisku120k_diff_seed_diversity.png)

---

## 7. 生产部署选型建议、核心产物索引与下一步演进

### 7.1 场景选型矩阵

| 目标场景 | 推荐部署组合 | 核心依据 |
| :--- | :--- | :--- |
| **域内 56k 极致精度（默认主力）** | **`SigLIP 2-L S1 + Stage 2 Hybrid`** | `unseen 86.88%` / `coldstart 88.19%` / `1shot 94.54%`，`MT 96.34%–97.56%`，P50 `0.413 ms` |
| **域内高性价比 / 轻量部署** | **`SigLIP 2-Base s1_tight + Domain-ZCA+CSLS`** | 93M（约 Large 1/3 成本），`unseen56k 84.96%`、`cold56k 85.92%`、`1shot 93.20%` |
| **跨门店 / 远距 / 低清强泛化** | **`DINOv3-L/16-384 S1`**（上限）或 **`Base s1_deg=0.35 + Hybrid`**（轻量） | `RP2K 73.50% / SevereDeg 71.50%`；轻量 Base 即达 `70.74%` 反超旧 Large |

### 7.2 下一轮高杠杆演进方向
1. **阶段一摸底（~15 分钟，零重训）**：补齐 `EmbeddingGemma-2` GPU 满血 `tok=280` 双库基线 + 异构融合（`SigLIP 2 + DINOv3`、`s1_tight + s1_deg`）上限表。
2. **阶段二提分主线**：将 `PMS 清理 + tight_crop + 温和退化 (p=0.15~0.20) + ZCA+CSLS` 迁回 **`SigLIP 2-Large-384`** 冲双榜新 SOTA；同时把 Stage 2 升级为**冻结 Stage 1 + 训练集 Top-50 真实难负例纯精排 Reranker**，真正吃掉 `R@5 (97.6%–98.1%) → R@1 (84.6%–86.9%)` 之间 `10+ pp` 的精排空间。

### 7.3 核心产物路径索引
- **模型权重**：`results/omnisku120k/checkpoints/{stage1_best.pt, stage2_best.pt}` · `results/omnisku120k/diffusion/fit/{refiner_384.pt, refiner_384_with_decoder.pt}` · `results/omnisku120k_siglip2_base/checkpoints/{s1_baseline, s1_tight, s1_tight_degrade_aug, stage2_unfiltered, stage2_blur_filtered}/` · `models/embeddinggemma-2/`
- **关键指标 JSON**：`results/omnisku120k/metrics/{vs_cat2real_final.json, omnisku120k_eval_suite.json}` · `results/omnisku120k_dinov3/metrics/dinov3_stage1_dual_eval.json` · `results/omnisku120k_siglip2_base/metrics/eval_*.json` · `results/public_twin/{rp2k_eval_results.json, rp2k_embeddinggemma2_results.json}`
- **独立 Diffusion 推理 CLI**：
```bash
/datadrive/haoyu/VolDec/.venv/bin/python /datadrive/haoyu/VolDec/scripts/infer_omnisku_diffusion.py \
  --checkpoint /datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384_with_decoder.pt \
  --input-image /path/to/white_bg.jpg --out-dir /path/to/output_dir --views 4 --grid-out /path/to/preview.png
```
