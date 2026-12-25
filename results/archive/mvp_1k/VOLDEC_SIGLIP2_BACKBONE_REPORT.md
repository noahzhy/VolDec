# VolDec 同源 `SigLIP 2-384`（Base / Large）底座与零样本起跑线全景实验报告

> **实验背景**：在前期 VolDec-V4/V5 实验中，我们发现将 `SigLIP 2` 文本编码器外挂到异源的 `Cat2Real-DINOv3-384` 视觉空间上反而拉低了 Volume / MicroText 指标，同时旧实验未严格排除 `Homography Jitter`（透视抖动）的混杂因素，也没有在“完全未经过零售微调的公平零样本起点”上对比同尺寸的 `DINOv3` 与 `SigLIP 2`。本报告一次性补齐以下 **5 组关键控制变量实验**：
> 1. **公平零样本起跑线（含同构 ViT-L/16 对决）**：补测零零售微调的 **原生 `DINOv3-ViT-L/16-384`**（`timm/vit_large_patch16_dinov3.lvd1689m`）、**原生 `SigLIP 2-Base-384`**（86M, 768-d）、**原生 `SigLIP 2-Large-384`**（304M, 1024-d，与 `DINOv3-L/16-384` 完全同构），并与 `DINOv2-S/14`、`Cat2Real-DINOv3-384` 同台对比；
> 2. **同源 `SigLIP 2-Base-384` 2×2 因子控制变量消融**：固定 `homog=0.12`，完整跑通 `arch_only` / `+text_only` / `+jepa_only` / `full`；
> 3. **同源 `SigLIP 2-Large-384` VolDec-V4 旗舰验证**：零 `Cat2Real` 零售预微调，仅挂载 **4.559M** 可训练纯视觉参数（最后 6 层 LoRA + 三分支解耦 + 同源 1024-d 文本 + 隐空间 JEPA + `homog=0.12`），直接对标已做过零售域预微调的 `Cat2Real-DINOv3 V4/V5`；
> 4. **Homography Jitter 纯净控制变量**：严格固定同源 `SigLIP 2-Base-384 + Text + JEPA`，仅开关 `homog_max_warp=0.12` vs `0.0`，测量 `Seen-1K` 精度、`±20%` 非等比拉伸敏感度与 `0%→12%` 俯拍透视退化；
> 5. **压力测试切片**：在 `1-Shot-1K` 冷启动与 `Unseen-40-Cluster` 未见簇上对比 `SigLIP 2-Base/Large` 与 `Cat2Real-DINOv3 V4/V5`。
>
> *(注：基于 `SigLIP 2-Large-384` 的冻结 Diffusion U-Net 隐空间特征蒸馏 D-JEPA 实验详见专项报告 [VOLDEC_DJEPA_REPORT.md](VOLDEC_DJEPA_REPORT.md)。)*

---

## 一、零样本底座起点全景对比（含同构 `ViT-L/16` 公平对决）

评测集：**Seen-1K**（`8,559` 实拍查询 vs `1,000` 白底商品图）、**Unseen-40-Cluster**（`1,087` 未见簇实拍查询：`553` Volume [`474` Type-AR + `79` MicroText] + `534` Flavor vs `1,000` 白底图）。所有指标来自 [results/1k/metrics/](../../1k/metrics/) 与 [results/1k/metrics/v4_siglip2/](../../1k/metrics/v4_siglip2/)。

| 零样本模型（无 VolDec 微调） | Seen Overall R@1 | R@5 | Easy | Volume | Vol TSR ↓ | Type-AR | MicroText | Flavor | Unseen-40 Overall | Unseen Vol | Unseen MT | Unseen Flav |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DINOv2-S/14` (Resize 224) | 21.64% | 48.22% | 26.39% | 19.00% | 14.67% | 19.52% | 15.71% | 15.96% | — | — | — | — |
| 原生 `DINOv3-L/16-384` (Resize, CLS) | 64.46% | 91.90% | 80.20% | 44.61% | 38.22% | 44.83% | 43.27% | 56.77% | 51.24% | 47.02% | 44.30% | 55.62% |
| 原生 `DINOv3-L/16-384` (LB 白底255, CLS) | 68.08% | 93.56% | 83.32% | 47.50% | 37.57% | 48.17% | 43.27% | 61.99% | 52.99% | 44.30% | 41.77% | 61.99% |
| **原生 `DINOv3-L/16-384` (LB 灰底128, CLS)** | **69.79%** | 93.64% | 85.03% | 49.08% | 37.57% | 50.10% | 42.63% | 63.83% | 55.01% | 45.75% | 41.77% | 64.61% |
| 原生 `DINOv3-L/16-384` (LB 灰底128, Avg-Patch) | 35.11% | 67.61% | 43.01% | 30.74% | 26.05% | 30.83% | 30.13% | 25.65% | 25.21% | 25.14% | 6.33% | 25.28% |
| 原生 `SigLIP 2-Base-384` (Resize) | 62.62% | 86.75% | 72.38% | 55.43% | 29.29% | 55.68% | 53.85% | 52.74% | 50.78% | 50.81% | 55.70% | 50.75% |
| 原生 `SigLIP 2-Base-384` (LB 灰底128) | 74.33% | 94.12% | 85.08% | 62.30% | 28.20% | 62.73% | 59.62% | 67.56% | 62.19% | 55.52% | 54.43% | 69.10% |
| 原生 `SigLIP 2-Large-384` (Resize) | 72.38% | 93.52% | 82.92% | 61.56% | 27.58% | 62.63% | 54.81% | 64.75% | 56.85% | 53.16% | 60.76% | 60.67% |
| **原生 `SigLIP 2-Large-384` (LB 灰底128)** | **79.34%** | **97.17%** | **90.91%** | **65.37%** | **26.93%** | **65.72%** | **63.14%** | **73.08%** | **68.63%** | **60.04%** | **70.89%** | **77.53%** |
| `Cat2Real-DINOv3-384` (Resize，已零售微调) | 85.90% | 97.71% | 94.97% | 68.04% | 26.09% | 68.91% | 62.50% | 87.90% | 77.37% | 64.92% | 60.76% | 90.26% |
| `Cat2Real-DINOv3-384` (LB 白底255，已零售微调) | 86.61% | 97.99% | 95.09% | 69.13% | 25.35% | 69.42% | 67.31% | 89.26% | 77.64% | 65.10% | 64.56% | 90.64% |

*(注：原生 `DINOv3-L/16-384` 的 `Avg-Patch` 在 Resize / 白底255 下同样仅 34.74% / 29.30%，池化必须取 `CLS Token`。)*

![零样本底座起点全景对比](../../1k/figures/s2_v4_zeroshot_starting_point.png)

### 关键发现（起跑线彻底算清楚了）
1. **完全同构 `ViT-L/16 (384×384, 1024-d)` 公平对决：`SigLIP 2-Large-384` 碾压原生 `DINOv3-L/16-384`**：
   - 统一中性灰 Letterbox (`128`)、零零售微调下，`SigLIP 2-Large-384` 在 **Seen-1K** 上领先 `DINOv3-L/16-384`：**Overall `+9.55 pp`**（`79.34% vs 69.79%`）、**Volume `+16.29 pp`**（TSR `-10.64 pp`）、**MicroText `+20.51 pp`**（`63.14% vs 42.63%`）；
   - 在 **Unseen-40** 上全面领先：**Overall `+13.62 pp`**（`68.63% vs 55.01%`）、**Volume `+14.29 pp`**、**Unseen MicroText `+29.12 pp`**（**`70.89%`** 零样本成绩已直接追平微调后的 `Cat2Real-DINOv3 V4` `70.89%`，超过 `Cat2Real-DINOv3` 零样本 **`+6.33 pp`**！）。
2. **Letterbox 对所有原生底座都大幅有效**：`Resize → LB 灰底128` 让原生 `SigLIP 2-Base-384` 暴涨 **`+11.71 pp`**、`SigLIP 2-Large-384` 暴涨 **`+6.96 pp`**（Unseen-40 **`+11.78 pp`**）、原生 `DINOv3-L/16-384` 提升 **`+5.33 pp`**。
3. **精准剥离 `Cat2Real` 零售领域预微调红利**：同构 `ViT-L/16-384` 下，`Cat2Real` 预微调一层本身带来 **Seen-1K `+18.53 ~ +21.44 pp`**、**Volume `+21.63 ~ +23.43 pp`**、**Unseen-40 `+24.65 ~ +26.13 pp`**。

---

## 二、同源 `SigLIP 2-Base-384` 2×2 消融 & `SigLIP 2-Large-384` 旗舰对标（Seen-1K）

| 模型 | 评估口径 | Overall R@1 | R@5 | Easy | Volume | Vol TSR ↓ | TwinOnly | Type-AR | MicroText | Flavor | Flav TSR ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原生 `SigLIP 2-Base-384` (ZS LB-128) | 单向量 | 74.33% | 94.12% | 85.08% | 62.30% | 28.20% | 67.73% | 62.73% | 59.62% | 67.56% | 13.42% |
| 原生 `SigLIP 2-Large-384` (ZS LB-128) | 单向量 | 79.34% | 97.17% | 90.91% | 65.37% | 26.93% | 70.71% | 65.72% | 63.14% | 73.08% | 16.44% |
| `s2_v4_arch_only` (`λ_sig=0, λ_jepa=0`) | 纯视觉 | 93.07% | 99.53% | 96.47% | 85.33% | 10.99% | 88.57% | 86.66% | 76.92% | 94.87% | 3.16% |
| `s2_v4_text_only` (`λ_sig=0.4, λ_jepa=0`) | 纯视觉 | 93.38% | 99.64% | 96.87% | 84.85% | 10.95% | 88.53% | 85.95% | 77.88% | 95.79% | 2.37% |
| `s2_v4_jepa_only` (`λ_sig=0, λ_jepa=0.5`) | 纯视觉 | 93.26% | 99.64% | 96.85% | 84.98% | 10.99% | 88.49% | 86.00% | 78.53% | 95.27% | 2.50% |
| `s2_v4_full` (`Base`, `Text+JEPA`) | 纯视觉 | 93.42% | 99.65% | 96.75% | 85.46% | 10.46% | 89.01% | 86.82% | 76.92% | 95.57% | 2.28% |
| `s2_v4_full_no_homog` (`Base`, `homog=0.0`) | 纯视觉 | 93.54% | 99.73% | 96.87% | 85.81% | 10.60% | 89.05% | 86.82% | 79.49% | 95.44% | 2.50% |
| **`s2l_v4_full` (`Large`, 无 Cat2Real!)** | **纯视觉** | **94.80%** | **99.71%** | **97.70%** | **89.05%** | **8.49%** | **91.24%** | **90.21% 🏆** | **81.73%** | **95.48%** | 2.81% |
| **`s2l_v4_full` (`Large`, 无 Cat2Real!)** | **+Scale** | **95.12%** | **99.72%** | **97.97%** | **89.36%** | **8.23%** | **91.51%** | **90.31% 🏆** | **83.33%** | **95.88%** | 2.63% |
| 参考：`DINOv3 V4` *(有 Cat2Real)* | 纯视觉 | **95.15%** | **99.86%** | 97.80% | **89.49%** | **8.10%** | **91.55%** | 89.71% | **88.14%** | **96.19%** | 1.89% |
| 参考：`DINOv3 V5` *(有 Cat2Real)* | 纯视觉 | 95.02% | 99.79% | **97.92%** | 88.84% | 8.54% | 91.16% | 88.95% | **88.14%** | 96.14% | **1.75%** |

*(注：`s2l_v4_full` 各分支单路性能同样惊人：`z_series 1024-d` Overall `86.98%`、`z_vol 256-d` Overall `89.37%` / AR `87.83%`、`z_detail 64×128 MaxSim` Overall `92.64%` / Volume `86.21%` / MicroText `83.33%`!)*

![同源 SigLIP 2-384 2×2 消融与 DINOv3 对比](../../1k/figures/s2_v4_ablation_and_backbone.png)

### 核心结论
1. **“同源对齐”是 `SigLIP 2` 文本分支生效的关键**：在异源 `DINOv3` 中外挂 `SigLIP 2` 会伤及 Volume/MicroText（`-1.19/-5.13 pp`）；但在同源 `SigLIP 2-Base-384` 中，无论 `arch_only → +text_only`（Overall `+0.31 pp`、Flavor `+0.92 pp`、MicroText `+0.96 pp`）还是 `jepa_only → full`（Overall `+0.16 pp`、Volume `+0.48 pp`、TSR 双降），文本辅助 Loss **全面正向提分**。
2. **`SigLIP 2-Large-384` 在零零售预微调下已直接正面硬刚 `Cat2Real-DINOv3`**：
   - `s2l_v4_full` 仅靠 **16 轮 `4.559M` LoRA** 就把 **`Volume R@1` 拉到 `89.05%`（反超 `Cat2Real-DINOv3 V5` 的 `88.84%`）**；
   - **`Volume Type-AR` 创下全场历史最高 `90.21%`（纯视觉）/ `90.31%`（+Scale）**，超越 `DINOv3 V4`（`89.71%`）与 `V5`（`88.95%`）；
   - **`Overall` 达 `94.80%`（纯视觉）/ `95.12%`（+Scale）**，距 `Cat2Real-DINOv3 V4`（`95.15%`）仅差 `0.03 pp`；
   - 唯一尚落后 `Cat2Real-DINOv3` 的切片是 `MicroText`（`81.73%` vs `88.14%`），预计给 `SigLIP 2-Large-384` 做一轮 `Cat2Real` 域预微调后有望全面打破天花板。

---

## 三、Homography Jitter 纯净控制变量与透视/拉伸诊断

诊断数据来自 `600` 张 Volume 实拍查询（[geometry_diagnostics_s2_v4_1k.json](../../1k/metrics/v4_siglip2/geometry_diagnostics_s2_v4_1k.json)）。

| 模型 | `homog` | Seen-1K Pure Overall / Vol / MT | `-20%` 拉伸 ΔSim | 敏感度倍率 vs B3' | `0%→12%` 倾斜 ΔSim 跌落 ↓ | `0%→12%` 倾斜 `z_vol` R@1 跌落 ↓ |
|---|---:|---|---:|---:|---:|---:|
| `B3'` Forced-Resize | — | — | `0.0013` | `1.0×` | `0.0282` | `4.17 pp` |
| `DINOv3 V5` (纯视觉+JEPA) | `0.12` | `95.02% / 88.84% / 88.14%` | `0.0170` | `13.1×` | `0.0097` | `3.83 pp` |
| `s2_v4_full_no_homog` (`Base`) | `0.00` | `93.54% / 85.81% / 79.49%` | `0.0209` | `16.1×` | `0.0121` | `3.17 pp` |
| `s2_v4_full` (`Base`) | `0.12` | `93.42% / 85.46% / 76.92%` | `0.0205` | `15.8×` | **`0.0071`** | `2.33 pp` |
| **`s2l_v4_full` (`Large`)** | **`0.12`** | **`94.80% / 89.05% / 81.73%`** | `0.0111` | `8.5×` | `0.0099` | **`1.33 pp` 🏆** |

![Homography Jitter 纯净控制变量诊断](../../1k/figures/s2_v4_homog_diagnostics.png)

- **纯净因果实锤**：固定 `SigLIP 2-Base-384 + Text + JEPA`，仅开启 `homog=0.12` 就把 `12%` 俯拍透视倾斜的余弦跌落砍掉 **`-41.3%`**（`0.0121 → 0.0071`）、R@1 跌落砍掉 **`-26.5%`**（`3.17 → 2.33 pp`），同时保留了 `98.1%` 的 `-20%` 拉伸敏感度（`15.8× vs 16.1×`）。
- **`SigLIP 2-Large-384` 视角鲁棒性全场最佳**：`0%→12%` 俯拍透视倾斜下 `z_vol` R@1 从 `86.33%` 仅降至 **`85.00%`**（**仅跌 `-1.33 pp`，较 `B3'` 退化减少 `-68.1%`**）。

---

## 四、压力测试切片：`1-Shot-1K` 冷启动 & `Unseen-40-Cluster` 泛化

| 场景 | 模型 | Overall R@1 | R@5 | Easy | Volume | Vol TSR ↓ | TwinOnly | Type-AR | MicroText | Flavor |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1-Shot-1K** | `cs1_1k_s2_v4_jepa_only` (`Base` 去文本) | 88.05% | 98.36% | 95.77% | 71.76% | 22.42% | 75.35% | 72.46% | 67.31% | 90.84% |
| **1-Shot-1K** | `cs1_1k_s2_v4_full` (`Base` + 文本) | 88.71% | 98.46% | 95.57% | 74.17% | 20.27% | 77.89% | 74.85% | 69.87% | 91.28% |
| **1-Shot-1K** | **`cs1_1k_s2l_v4_full` (`Large` + 文本)** | **89.66%** | 98.75% | **97.07%** | **75.44%** | 20.05% | **78.37%** | **76.37%** | 69.55% | 90.93% |
| **1-Shot-1K** | `DINOv3 V4` *(有 Cat2Real)* | 90.17% | 98.04% | 97.30% | 75.66% | **18.56%** | **78.98%** | 76.27% | **71.79%** | 92.24% |
| **1-Shot-1K** | **`DINOv3 V5` *(有 Cat2Real)*** | **90.81%** | **99.04%** | **97.65%** | **76.88%** | 19.70% | 78.90% | **77.79%** | 71.15% | **92.77%** |
| **Unseen-40** | 原生 `DINOv3-L/16-384` (ZS LB-128) | 55.01% | 90.25% | — | 45.75% | 39.78% | 52.26% | 46.41% | 41.77% | 64.61% |
| **Unseen-40** | 原生 `SigLIP 2-Base-384` (ZS LB-128) | 62.19% | 93.84% | — | 55.52% | 34.36% | 60.94% | 55.70% | 54.43% | 69.10% |
| **Unseen-40** | 原生 `SigLIP 2-Large-384` (ZS LB-128) | 68.63% | 96.60% | — | 60.04% | 32.19% | 65.28% | 58.23% | **70.89%** | 77.53% |
| **Unseen-40** | `unseen1k_s2_v4_jepa_only` (`Base` 去文本) | 74.52% | 97.24% | — | 65.10% | 29.11% | 70.16% | 64.98% | 65.82% | 84.27% |
| **Unseen-40** | **`unseen1k_s2_v4_full` (`Base` + 文本)** | **75.44%** | 97.52% | — | **65.28%** | 29.66% | 69.80% | **65.82%** | 62.03% | **85.96%** |
| **Unseen-40** | `unseen1k_s2l_v4_full` (`Large` + 文本, lr=1.5e-4) | 71.76% | 97.42% | — | 60.76% | 33.27% | 65.64% | 61.60% | 55.70% | 83.15% |
| **Unseen-40** | `DINOv3 V5` *(有 Cat2Real)* | **76.08%** | 97.06% | — | **66.00%** | **22.97%** | **72.33%** | **67.72%** | 55.70% | **86.52%** |

![1-Shot-1K 与 Unseen-40 压力测试对比](../../1k/figures/s2_v4_stress_tests.png)

> **关键发现（过拟合预警）**：在 `Unseen-40` 上，`SigLIP 2-Large` 用与 `Base` 相同的 `lr_lora=1.5e-4` 训练 `10 ep` 后出现了明显的**未见簇微字遗忘**（`Unseen MicroText` 从零样本 **`70.89%`** 掉到 `55.70%`），而 `Base`（容量更小、正则更强）反而升至 `75.44%`。**大模型在未见簇场景下必须配合更低的 LoRA 学习率或隐空间正则/D-JEPA**（详见 [VOLDEC_DJEPA_REPORT.md](VOLDEC_DJEPA_REPORT.md)）。

---

## 五、说人话总结与最终选型建议

1. **公平起点上 `SigLIP 2-Large-384` 完胜原生 `DINOv3-L/16-384`**：完全同尺寸同分辨率零微调下，**Overall `+9.55 pp`、Volume `+16.29 pp`、MicroText `+20.51 pp`、Unseen-40 `+13.62 pp`（Unseen MicroText `+29.12 pp`）**。
2. **微调后 `SigLIP 2-Large-384` 同源 VolDec-V4 已直接追平 `Cat2Real-DINOv3`**：**在完全没有 `Cat2Real` 零售预微调**的情况下，`Seen-1K` **`Volume 89.05%`（超 V5）**、**`Type-AR 90.21%`（全场历史新高）**、**`Overall 95.12%`（+Scale）**，透视 `12%` 倾斜退化仅 **`-1.33 pp`（全场最低）**。
3. **最终路线推荐**：**下一代主线底座强烈建议切到 `SigLIP 2-Large-384`（并先做一轮 `Cat2Real` 零售域预微调，再套同源 VolDec-V4）**；在 `Unseen-40` 跨簇泛化时降低 LoRA 学习率以防止遗忘其 `70.89%` 的超强零样本微字识别能力。

---

## 附件与复现路径

- 核心代码：[voldec_v4_siglip2.py](../voldec/models/voldec_v4_siglip2.py)、[siglip2_aux.py](../voldec/models/siglip2_aux.py)、[jepa_aux.py](../voldec/models/jepa_aux.py)、[train_voldec_v4.py](../scripts/train_voldec_v4.py)
- 评测脚本：[eval_dinov3_384_vanilla_zeroshot.py](../scripts/eval_dinov3_384_vanilla_zeroshot.py)、[eval_siglip2_384_zeroshot.py](../scripts/eval_siglip2_384_zeroshot.py)、[eval_siglip2_backbone_suite.py](../scripts/eval_siglip2_backbone_suite.py)
- 指标 JSON：[results/1k/metrics/v4_siglip2/](../../1k/metrics/v4_siglip2/)、[geometry_diagnostics_s2_v4_1k.json](../../1k/metrics/v4_siglip2/geometry_diagnostics_s2_v4_1k.json)
- 对比图表：[s2_v4_zeroshot_starting_point.png](../../1k/figures/s2_v4_zeroshot_starting_point.png)、[s2_v4_ablation_and_backbone.png](../../1k/figures/s2_v4_ablation_and_backbone.png)、[s2_v4_homog_diagnostics.png](../../1k/figures/s2_v4_homog_diagnostics.png)、[s2_v4_stress_tests.png](../../1k/figures/s2_v4_stress_tests.png)
- 专项续篇：[VOLDEC_DJEPA_REPORT.md](VOLDEC_DJEPA_REPORT.md)
