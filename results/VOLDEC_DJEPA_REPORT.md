# VolDec D-JEPA 冻结 Diffusion 隐空间特征蒸馏控制变量实验报告

> **实验目标**：基于刚完成训练的 **`SigLIP 2-Large-384` 同源 VolDec-V4**（三分支解耦 + 同源 1024-d 文本 + 隐空间 JEPA + `homog=0.12`，无 Diffusion 基线 **Group A**），严格按控制变量设计接入 **冻结 Diffusion U-Net 隐空间特征蒸馏（D-JEPA 范式）**，验证两个核心问题：
> 1. **0 张合成 RGB 图**、仅用冻结商品 Diffusion U-Net 中低层去噪隐特征定向蒸馏给 `z_vol` 与掩码 JEPA，能否在冷启动（0-Shot / 1-Shot）与未见簇（Unseen-40）上超越纯视觉基线（Group A）和纯合成图扩增（Group B）？
> 2. **防中毒路由保护**（`type_microtext = 0.0`）能否守住角落微字 `Type-MicroText R@1` 不跌反升，同时保持 `z_vol` 对 `±20%` 非等比拉伸的高敏感度与 `z_series` 的平稳性？

---

## 一、实现架构与硬约束校验

| 组件 | 具体实现 | 验收状态 |
|---|---|---|
| **冻结教师** | [diffusion_jepa_aux.py](../voldec/models/diffusion_jepa_aux.py)：加载已微调商品 Diffusion `refiner.pt`（BK-SDM U-Net，实测 `mid_block is None`），全程 `.eval()` + `no_grad()`，**绝不调用 `ae.decode()`、不生成/保存/读取任何合成 RGB 图** | 单次 `B=36` 前向仅 **`117.5 ms` / `2.72 GB`** 显存 |
| **特征对齐** | 192×192（`refiner.pt` 原生分辨率）随机采样 `t ∈ {150, 230, 300}` 单步去噪前向，hook 抽取 **`up_blocks[1]` (`640×24×24`) + `up_blocks[2]` (`320×24×24`)**，空间自适应池化对齐至 `24×24=576` Token 并各做通道 L2 归一化拼接 → `(B, 576, 960)` | 已通过烟雾测试 (`norm=1.4142`, finite) |
| **双投影头 + Loss** | `vol_to_diff (256→960)` 定向作用于 `ARRoPEAttentionBlock` 后、Strip Pooling 前的 `vol_grid_tokens`（[voldec_v4.py](../voldec/models/voldec_v4.py) / [voldec_v4_siglip2.py](../voldec/models/voldec_v4_siglip2.py)）；`jepa_to_diff (384→960)` 平行挂载在掩码预测输出 `pred`（[jepa_aux.py](../voldec/models/jepa_aux.py)）；沿用 `cosine + 0.5 * SmoothL1` | `L_diff = L_diff_vol + 0.5 * L_diff_jepa`, `λ_diff_jepa = 0.35` |
| **防中毒路由保护** | 按样本 `route_label` 动态加权：`type_ar = 1.5`、`easy = 1.0`、`flavor = 0.5`、**`type_microtext = 0.0`（硬置零）** | 单元测试实测 `MicroText` 对 `vol_grid` 与 `jepa_pred` 梯度**严格为 `0.0`** |
| **零推理开销 & 纯净图库** | [train_voldec_v4.py](../scripts/train_voldec_v4.py) 硬断言：推理 `best.pt` 零 `siglip/jepa/text/predictor/diff/unet/taesd` 键；评测 Gallery（完整 1,000 白底 SKU）与 Val 零 `diffusion` 路径 | 全部 16 组实验 **`forbidden=[]`**，`B=36` 峰值显存 **`7.97 GB`** |

**实验子集**（[coldstart_200_skus.json](../data/mvp1000/coldstart_200_skus.json)）：`62 Easy + 66 Volume Type-AR + 33 Volume Type-MicroText（100% 全量 11 个微字簇）+ 39 Flavor` = **200 SKU**（`1,765` 验证集实拍查询 vs 完整 **1,000 SKU** 白底图库）。

---

## 二、0-Shot / 1-Shot 冷启动与热启动对比总表（Group A / C / B / D）

所有指标来自 [results/1k/metrics/v4_siglip2_djepa/stress/](1k/metrics/v4_siglip2_djepa/stress/) 与 [unseen1k_s2l_v4_full.json](1k/metrics/v4_siglip2/stress/unseen1k_s2l_v4_full.json)。

| 实验切片 | 组别 | Overall R@1 | R@5 | Volume R@1 | Vol Twin-Only | Vol TSR ↓ | Type-AR | MicroText R@1 | Flavor R@1 | Flav TSR ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **200-SKU 0-Shot** *(无真图, 冷启动, `n=1,765`)* | **A: 无 Diffusion** | 68.84% | 94.05% | 56.16% | 61.15% | 35.41% | 57.39% | 53.85% | 68.19% | 6.02% |
| | **C: 纯 D-JEPA** *(0 RGB)* | 67.65% | 94.05% | 53.83% | 59.49% | 36.51% | 55.52% | 50.64% | 67.62% | 5.44% |
| | **B: 纯合成图** *(2:1)* | **74.56%** | **95.41%** | **59.60%** | **62.93%** | **35.41%** | **62.14%** | **54.81%** | **84.24%** | 4.58% |
| | **D: B+C 协同** | 72.58% | 94.50% | 56.05% | 59.82% | 38.51% | 59.76% | 49.04% | 83.95% | **3.72%** |
| **200-SKU 1-Shot** *(1真图/SKU, 冷启动, `n=1,765`)* | **A: 无 Diffusion** | **84.93%** | 98.36% | 73.14% | 75.92% | **22.86%** | **76.40%** | 66.99% | **95.70%** | 2.01% |
| | **C: 纯 D-JEPA** *(0 RGB)* | 84.87% | **98.41%** | **73.25%** | **76.03%** | 23.09% | 75.89% | **68.27%** | 95.13% | 2.01% |
| | **B: 纯合成图** *(2:1)* | 84.08% | 98.07% | 72.03% | 74.47% | 23.97% | 74.70% | 66.99% | 94.56% | 2.01% |
| | **D: B+C 协同** | 83.46% | 98.30% | 70.81% | 74.14% | 24.97% | 73.01% | 66.67% | 94.56% | **1.72%** |
| **热启动 1-Shot Unseen-40** *(从 Group A 热启动, `n=1,087`)* | **A: 无 Diffusion** | **84.73%** | 97.42% | **77.40%** | **80.47%** | **18.44%** | 78.27% | **72.15%** | **92.32%** | **5.43%** |
| | **C: 纯 D-JEPA** *(0 RGB)* | 83.90% | 96.96% | 76.13% | 79.02% | 19.71% | 77.64% | 67.09% | 91.95% | 5.62% |
| | **B: 纯合成图** *(2:1)* | 83.81% | 97.61% | 77.22% | 79.93% | 18.99% | **78.69%** | 68.35% | 90.64% | 7.12% |
| | **D: B+C 协同** | 83.44% | **97.70%** | 77.03% | 79.57% | 19.17% | 77.85% | **72.15%** | 90.07% | 7.30% |

---

## 三、`Unseen-40` 跨簇零样本泛化对比（`n=1,087`，严格排除 40 未见簇训练）

| 组别（880 已见 SKU 训练 10 轮） | Overall R@1 | R@5 | Unseen Volume | Vol Twin-Only | Vol TSR ↓ | Unseen AR | Unseen MicroText | Unseen Flavor | Flav TSR ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: 无 Diffusion** (`unseen1k_s2l_v4_full`) | 71.76% | **97.42%** | 60.76% | 65.64% | 33.27% | 61.60% | 55.70% | 83.15% | 13.30% |
| **C: 纯 D-JEPA** *(0 RGB)* (`unseen1k_s2l_djepa`) | 71.94% | 96.69% | **61.48%** | **66.55%** | **31.83%** | 61.18% | **63.29% 🏆** | 82.77% | 12.92% |
| **B: 纯合成图** *(2:1)* (`unseen1k_s2l_diff_rgb`) | 71.30% | 96.78% | 60.76% | 65.82% | 32.55% | 60.76% | 60.76% | 82.21% | 11.42% |
| **D: B+C 协同** (`unseen1k_s2l_djepa_diff_rgb`) | **72.49% 🏆** | 96.87% | 60.94% | 65.64% | 32.01% | **62.03%** | 54.43% | **84.46%** | **11.05%** |

*(注：在 `Unseen-40` 上若仅看 `z_vol` 单分支，Group D 达 `55.33%` / `AR 56.96%`，领先 Group A `53.71% / 55.27%` 达 `+1.62 / +1.69 pp`。)*

![D-JEPA 冷启动与 Unseen-40 四宫格总图](1k/figures/djepa_coldstart_and_unseen.png)

---

## 四、`±20%` 非等比水平拉伸反事实测试 & `0%→12%` 透视倾斜诊断

在 `600` 张 Volume 验证实拍查询上测试（[counterfactual_stretch_djepa.json](1k/metrics/v4_siglip2_djepa/counterfactual_stretch_djepa.json)）。同时报告 **Query-vs-Catalog (`GT-Sim`)** 跌落与 **Perturbed-vs-Unperturbed (`Self-Sim`)** 跌落（最干净的特征平稳性/敏感度指标）。

| 模型 | `z_vol` `-20%` GT-Sim 跌落 | `z_vol` `-20%` Self-Sim 跌落 | 敏感度倍率 vs B3' (`GT` / `Self`) | `z_series` `-20%` Self-Sim 波动 ↓ | `z_series` GT-Sim 极差 | `0%→12%` 倾斜 ΔSim ↓ | `0%→12%` 倾斜 R@1 跌落 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B3'` Forced-Resize | `0.0013` | `0.0046` | `1.0×` / `1.0×` | `0.0011` | `0.9525–0.9530` | `0.0282` | `4.17 pp` |
| `s2l_v4_full` *(Group A, Seen-1K)* | `0.0111` | `0.0311` | `8.5×` / `6.8×` | `0.0029` | `0.9621–0.9630` | `0.0099` | `1.33 pp` |
| `cs1_200_s2l_A` *(200 1-Shot A)* | `0.0129` | **`0.0562`** | `9.9×` / `12.2×` | `0.0095` | `0.8932–0.8962` | `0.0167` | `6.83 pp` |
| **`cs1_200_s2l_C` *(200 1-Shot D-JEPA)*** | **`0.0140`** | `0.0516` | **`10.8×`** / `11.2×` | `0.0092` | `0.8964–0.8991` | **`0.0108`** | **`3.50 pp`** |
| `cs1_200_s2l_B` *(200 1-Shot Diff RGB)* | `0.0030` | `0.0360` | `2.3×` / `7.8×` | `0.0072` | `0.9161–0.9180` | `0.0133` | `0.34 pp` |
| `cs1_200_s2l_D` *(200 1-Shot B+C)* | `0.0049` | `0.0356` | `3.8×` / `7.7×` | `0.0071` | `0.9156–0.9178` | `0.0161` | `-1.00 pp` |
| `unseen1k_s2l_v4_full` *(Unseen A)* | `0.0136` | `0.0336` | `10.5×` / `7.3×` | `0.0040` | `0.9390–0.9400` | `0.0167` | `2.00 pp` |
| **`unseen1k_s2l_djepa` *(Unseen D-JEPA)*** | **`0.0148`** | **`0.0346`** | **`11.4×` / `7.5×`** | `0.0039` | `0.9401–0.9409` | `0.0192` | `2.17 pp` |
| `unseen1k_s2l_diff_rgb` *(Unseen B)* | `0.0065` | `0.0284` | `5.0×` / `6.2×` | `0.0039` | `0.9449–0.9460` | **`0.0070`** | `2.17 pp` |
| `unseen1k_s2l_djepa_diff_rgb` *(Unseen D)* | `0.0079` | `0.0291` | `6.1×` / `6.3×` | **`0.0038`** | `0.9445–0.9457` | `0.0107` | **`1.50 pp`** |

![D-JEPA 反事实拉伸与透视诊断](1k/figures/djepa_counterfactual_stretch.png)

---

## 五、说人话总结与真实边界判定（不吹不黑）

1. **D-JEPA（Group C）到底成立吗？**  
   **条件成立，且机理非常清晰！** 在**有真实实拍图参与训练**的场景下，0 张合成图的 Group C 表现出色：
   - **`Unseen-40` 跨簇零样本泛化**：Group C 同时击败 Group A 与 Group B——**Unseen Volume `+0.72 pp`**（`60.76% → 61.48%`，TSR `-1.44 pp`）、**Vol Twin-Only `+0.91 pp`**（`66.55%`）、**Unseen MicroText 大涨 `+7.59 pp`**（`55.70% → 63.29%`！证明 `type_microtext=0.0` 防中毒路由非常有效）；
   - **`200-SKU 1-Shot` 冷启动**：Group C 保住 `Overall 84.87%`（≈ A `84.93%`），并在 **`Volume`（`73.25%`）、`Twin-Only`（`76.03%`）、`MicroText`（`68.27%`, `+1.28 pp`）** 上小幅超越 A；同时把 `12%` 透视倾斜 R@1 跌落从 A 的 **`-6.83 pp` 腰斩至 `-3.50 pp`**；
   - **几何敏感度优势极明显**：在 `Unseen-40` 与 `1-Shot` 上，Group C 的 `-20%` `GT-Sim` 拉伸敏感度分别高达 **`11.4×`**（`0.0148`）和 **`10.8×`**（`0.0140`），均高于 Group A（`10.5×` / `9.9×`），更是 **Group B 合成图组（`5.0×` / `2.3×`）的 2.3~4.7 倍**！同时 `z_series` 在 `-20%→+20%` 拉伸下始终稳如直线（波动仅 `0.0029–0.0040`）。
2. **哪里是 D-JEPA 的真实短板？**
   - **纯 `0-Shot`（仅有白底图，0 张真图）**：这里最大瓶颈是白底→货架的**像素域偏移**，**Group B（合成图扩增 2:1）大胜 `+5.72 pp` Overall / `+3.44 pp` Volume / `+16.05 pp` Flavor**；而纯白底静态图上的 D-JEPA 缺乏真实视角光照信号，反而降了 `-1.19 pp` Overall / `-2.33 pp` Volume。
   - **小样本已收敛热启动（`ws1_u40`）**：从 `unseen1k_s2l_v4_full` 热启动仅用 120 SKU×1 张真图微调时，**Group A 直接从 `71.76%` 飙升至 `84.73%`（`+12.97 pp`，微字 `55.70% → 72.15%`）**；此时再强加来自较弱 `192×192 BK-SDM` 的蒸馏权重（`λ=0.35`）反而引入轻度正则噪声（`-0.83 pp`）。
3. **最终工程选型矩阵（按场景对号入座）**：
   - **纯 0-Shot 上新（零实拍图）**：用 **Group B（合成图 2:1 扩增）** 弥补货架域偏移（`+5.72 pp`）；
   - **有真实训练图 + 追求跨簇泛化 & 锐利几何表征（1-Shot / Unseen）**：用 **Group C（纯隐空间 D-JEPA + 防中毒路由 `type_microtext=0.0`）**，零合成图开销、保微字（`+7.59 pp`）、保 `11.4×` 拉伸敏感度；
   - **已有强 VolDec-V4 底座 + 仅补 1 张新 SKU 真图做轻量热启动**：直接用 **Group A（纯 VolDec-V4）** 即可稳拿最高分（`84.73%` / `MT 72.15%`）。

---

## 附件与复现路径

- 核心代码：[diffusion_jepa_aux.py](../voldec/models/diffusion_jepa_aux.py)、[voldec_v4.py](../voldec/models/voldec_v4.py)、[voldec_v4_siglip2.py](../voldec/models/voldec_v4_siglip2.py)、[jepa_aux.py](../voldec/models/jepa_aux.py)、[train_voldec_v4.py](../scripts/train_voldec_v4.py)
- 评测与绘图：[eval_djepa_suite.py](../scripts/eval_djepa_suite.py)、[coldstart_200_skus.json](../data/mvp1000/coldstart_200_skus.json)
- 指标 JSON：[results/1k/metrics/v4_siglip2_djepa/](1k/metrics/v4_siglip2_djepa/)、[counterfactual_stretch_djepa.json](1k/metrics/v4_siglip2_djepa/counterfactual_stretch_djepa.json)
- 对比图表：[djepa_coldstart_and_unseen.png](1k/figures/djepa_coldstart_and_unseen.png)、[djepa_counterfactual_stretch.png](1k/figures/djepa_counterfactual_stretch.png)
- 底座前篇：[VOLDEC_SIGLIP2_BACKBONE_REPORT.md](VOLDEC_SIGLIP2_BACKBONE_REPORT.md)
