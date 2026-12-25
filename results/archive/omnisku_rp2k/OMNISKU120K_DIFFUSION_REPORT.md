# OmniSKU-120K 白底图 → 产线/货架图 Diffusion 训练与验收报告

> **权重**：[refiner_384_with_decoder.pt](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384_with_decoder.pt)（Adapter Ep `29` best_dev `0.301635`；PrintDecoder Ep `10` best_dev `0.394339`）
> **零泄漏审计**：`train=27260` SKU / `117173` 对；`dev=561` SKU / `2460` 对；测试集 SKU 重叠 `0`、禁用场景重叠 `0`（[split_audit.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/split_audit.json)）。

## 1. 可视化对比诊断

- **24-SKU 跨切片对比（Easy / Vol-AR / Vol-MicroText / Flavor，含 `test_coldstart` 与 `test_unseen_clusters`）**：
  ![24-SKU 对比网格](../../omnisku120k/diffusion/figures/omnisku120k_diff_grid.png)
- **8-SKU 固定成像条件 + 不同扩散随机种子多样性 & 残差放大（`|Diff-Sim|×4`）**：
  ![种子多样性网格](../../omnisku120k/diffusion/figures/omnisku120k_diff_seed_diversity.png)

## 2. 域间隙闭合（与真实产线/货架图配对余弦相似度，`n=600`）

| 冻结编码器 | Catalog→Real | Sim-Only→Real | **Diff-Refined→Real** | **Δ(Diff − Sim)** | Δ(Diff − Catalog) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DINOv2-S/14` | 0.5106 | 0.4046 | **0.3880** | **-0.0165** | -0.1226 |
| `SigLIP 2-Large (ZS)` | 0.7556 | 0.7139 | **0.7607** | **+0.0467** | +0.0051 |

## 3. 微字规格数字保真审计（CPU `RapidOCR`，`type_microtext` 未见 SKU）

- 检查 SKU 数：`41`（白底检出数字 SKU：`35`，总数字 token：`106`）
- **Token 保留率**：Sim-Only `23.58%` vs **Diff-Refined `17.92%`**
- **SKU 整串全中率**：Sim-Only `14.29%` vs **Diff-Refined `14.29%`**

## 4. 冻结识别器 `test_coldstart` 冷启动检索消融（`5385` 查询 vs `2695` SKU，0 张真图）

### 4.1 `stage1_best.pt`（冻结）

| 图库条件 | Overall R@1 | Easy | Volume | AR | Scale | MicroText | Flavor | TSR ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Catalog Only | 94.30% | 95.71% | 92.46% | 92.35% | 93.17% | 91.46% | 93.67% | 3.03% |
| Catalog + 4×Sim (Proto) | 94.43% | 95.82% | 92.28% | 91.78% | 94.10% | 92.68% | 94.29% | 3.03% |
| **Catalog + 4×Diff (Proto)** | 94.13% | 95.82% | 91.61% | 91.04% | 93.48% | 92.68% | 93.84% | 3.29% |
| Catalog + 4×Sim (MaxSim) | 94.21% | 95.63% | 92.10% | 91.94% | 92.24% | 93.90% | 93.93% | 3.08% |
| **Catalog + 4×Diff (MaxSim)** | 94.17% | 95.78% | 91.85% | 91.45% | 92.86% | 93.90% | 93.76% | 3.27% |

- **Bootstrap 95% CI**：Proto `Δ(Diff−Sim) = -0.32 pp` (`[-0.58, -0.06]`)；Proto `Δ(Diff−Catalog) = -0.17 pp` (`[-0.52, +0.22]`)；MaxSim `Δ(Diff−Sim) = -0.04 pp` (`[-0.30, +0.20]`)。

### 4.2 `stage2_best.pt` VolDec-V4 Gated Rerank（冻结，仅融合 `z_series`，`z_vol`/`z_detail` 保持锚定白底）

| 图库条件 | Overall R@1 | Easy | Volume | AR | Scale | MicroText | Flavor | TSR ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Catalog Only | 92.27% | 94.41% | 89.03% | 88.44% | 90.37% | 92.68% | 91.97% | 4.07% |
| Catalog + 4×Sim (Proto) | 92.20% | 94.19% | 89.22% | 88.60% | 90.37% | 93.90% | 91.88% | 4.09% |
| **Catalog + 4×Diff (Proto)** | 92.14% | 94.11% | 89.09% | 88.52% | 90.37% | 92.68% | 91.97% | 4.09% |

## 5. 训练收敛摘要

- **Stage D1 Adapter (`rank=32`)**: 共 `30` Epochs，best_dev **`0.301635` @ Ep `29`**（首轮 dev `0.313238` → 末轮 `0.301671`）。
- **Stage D2 PrintDecoder**: 共 `12` Epochs，best_dev **`0.394339` @ Ep `10`**（首轮 dev `0.416042` → 末轮 `0.394653`）。

## 6. 独立 CLI 推理调用

```bash
.venv/bin/python scripts/infer_omnisku_diffusion.py \
  --checkpoint /datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384_with_decoder.pt \
  --input-image /path/to/white_bg.jpg \
  --out-dir /path/to/output_dir \
  --views 4 --grid-out /path/to/preview.png
```

- 原始 JSON 指标：[diffusion_eval.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/metrics/diffusion_eval.json)
- 生成图目录：`/datadrive/haoyu/VolDec/results/omnisku120k/diffusion/gen_coldstart`（`10780` 张 `384×384` JPEG）
- 总评测耗时：`3225.8s`
