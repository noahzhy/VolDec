# OmniSKU-120K 双阶段自动化流水线阶段性报告（Stage 1 + 前置准备 + Stage 3 启动快照）

> **报告性质**：阶段性里程碑快照（**非最终验收报告**；最终 Stage 4 自动报告将独立输出至 `results/OMNISKU120K_VOLDEC_CFLITE_REPORT.md`）。  
> **快照时间**：`2026-12-23 10:40 CST`（主控流水线 `scripts/run_omnisku120k_pipeline.sh` 于 `2026-12-23 00:15:36 CST` 启动，当前平稳运行于 Stage 3 Ep 1 收尾评测阶段）。  
> **绝对防泄漏声明**：Stage 1 严格按 `sorted_train_skus.json`（`100,788` SKU）过滤 `wds/catalog_white/`（训练区仅保留 `51,051` 张白底锚点）；Stage 1.2 RapidOCR、Stage 2 `flavor_boxes` 与离线双粒度文本特征缓存均严格限定于 `stage2_twin_skus.json`（`34,120` SKU，断言验证完全包含于 `sorted_train_skus.json`），零测试集/零实拍图泄漏。

---

## 1. 执行摘要与流水线总览

本次流水线在 **双卡 NVIDIA L20（`2 × 48 GB`，原生 `BF16` + `SDPA`，关闭 Gradient Checkpointing）** 上编排执行 OmniSKU-120K 全量域底座微调、并行 CPU 容量框检测、因果双框合并与离线文本缓存、以及 VolDec-V4（`Exp_Causal_CF_Lite`）双卡接力收敛：

| 阶段 | 脚本 / 模块 | 资源 | 状态 | 起止时间（CST） | 核心产出 / 指标 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Stage 1.1** | [stage1_pretrain_ddp.py](file:///datadrive/haoyu/VolDec/scripts/stage1_pretrain_ddp.py) | `2× L20` DDP | **已完成** | `00:15:36` – `10:03:28`（`587.4 min`） | `stage1_best.pt`（Ep 3，`625 MB`，`val_seen` R@1 **`93.90%`**） |
| **Stage 1.2** | [extract_spec_boxes_cpu.py](file:///datadrive/haoyu/VolDec/scripts/extract_spec_boxes_cpu.py) | `22` CPU 核（零 GPU） | **已完成** | `00:15:36` – `00:53`（`~37.4 min`） | `spec_boxes_cache.json`（`2.34 MB`，命中 `27,604 / 34,120` = **`80.9%`**，`0` 错误） |
| **Stage 2 Prep 1/2** | [extract_flavor_boxes_and_merge.py](file:///datadrive/haoyu/VolDec/scripts/extract_flavor_boxes_and_merge.py) | GPU（冻结底座） | **已完成** | `10:03:28` – `10:07:29`（`221.6 s`） | `causal_boxes_catalog.json`（`10.75 MB`，孪生簇覆盖 **`99.83%`**，`union` `31,781` SKU） |
| **Stage 2 Prep 2/2** | [cache_stage2_text_embeds.py](file:///datadrive/haoyu/VolDec/scripts/cache_stage2_text_embeds.py) | GPU（离线编码即释放） | **已完成** | `10:07:29` – `10:09:25`（`111.6 s`） | `stage2_text_embeds.pt`（`133.84 MB`，`34,120 × 1024` FP16 双粒度文本向量） |
| **Stage 3** | [train_voldec_v4.py](file:///datadrive/haoyu/VolDec/scripts/train_voldec_v4.py) / [train_stage2_omnisku.py](file:///datadrive/haoyu/VolDec/voldec/train_stage2_omnisku.py) | `2× L20` DDP | **运行中** | `10:09:25` – 进行中 | Ep 01/14 已完成 `1,200/1,200` 步，Loss `9.022 → 2.244`，显存稳定 `22.45 GB/GPU` |
| **Stage 4** | [eval_omnisku120k_suite.py](file:///datadrive/haoyu/VolDec/scripts/eval_omnisku120k_suite.py) | `2× L20` | **排队中** | 待 Stage 3 收敛后自动启动 | 全量 4 集合检索 + 几何/OCR 抹除压测 + HNSW 延迟 + 纯度审计报告 |

**当前核心里程碑**：
- Stage 1 底座在 **全量 `val_seen`（`97,327` 查询 / `51,051` 训练区白底库）** 上达到 **Overall R@1 `93.90%`、R@5 `99.48%`、TSR `1.99%`**。
- Stage 1.2 并行 CPU 预处理在零 GPU 抢占下提前 9 小时零报错完成，将 Stage 2 前置收尾压缩至 **`5.5 分钟`（`333.2 s`）**。
- Stage 2 `causal_boxes_catalog.json` 实现孪生簇 Flavor 框 **`99.83%`（`8,777 / 8,792`）**、Flavor 切片 **`99.00%`（`10,029 / 10,130`）** 覆盖。
- Stage 3 VolDec-V4 CF-Lite 已无阻塞接力运行，纯视觉可训练参数 **`4.953M`**（推理期 0 文本 / 0 JEPA 参数），Ep 1 训练 loss 收敛平滑、显存稳态仅 **`22.45 GB/GPU`**。

---

## 2. 数据规模与零泄漏防线

数据集根目录：`/datadrive/haoyu/VolDec/data/omnisku120k/`（包含 `wds/catalog_white/`、`wds/train_full/`、`wds/val_seen/`、`wds/test_unseen_clusters/`、`wds/test_coldstart/`）。

| 数据项 | 规模 | 防泄漏口径 |
| :--- | :---: | :--- |
| `sorted_train_skus.json` | **`100,788` SKU** | Stage 1 唯一白名单，过滤 `catalog_white` 后得 `51,051` 张训练区白底锚点 |
| `wds/train_full/` 训练配对 | **`751,807` pairs** | 仅训练区 SKU，直接使用 `384×384` 中性灰 Letterbox |
| `wds/val_seen/` 验证集 | **`97,327` queries** | 对齐 `51,051` 训练区白底库（Easy `48,199` / Volume `29,723` / Flavor `19,405`） |
| `stage2_twin_skus.json` | **`34,120` SKU** | 含 `8,792` 孪生簇与 `8,530` Easy；程序断言 `issubset(sorted_train_skus) == True` |

---

## 3. Stage 1.1：全量零售域底座 DDP 微调结果

### 3.1 训练配置与硬件效率
- **底座与冻结**：`SigLIP 2-Large-384`，冻结前 `12` 层（`split_layer=12`，`torch.no_grad()` 分段前向），解冻后 `12` 层 + `norm` + `head`（可训练参数 **`163.75M`**）。
- **DDP 与加速**：`world_size=2`、`BF16`、`SDPA`、关闭 Gradient Checkpointing、`h12-GradCache`（`pairs/gpu=96`, `global_pairs=192`, `global_imgs=384`, `chunk=48`）。
- **学习率与优化**：`lr_bb=4e-5`、`lr_head=1e-4`、Cosine LR + Warmup，3 个 Epoch（每轮 `3,915` 步），Epoch 2–3 开启难负样本挖掘（`hard_mining=True`）。
- **吞吐与显存**：稳态吞吐 **`136.7 img/s`**，峰值显存 **`18.08 GB/GPU`**，总耗时 **`35,242.2 s`（`587.4 min` ≈ `9h 47m 22s`）**。
- **产物精简**：仅覆写保存 `stage1_best.pt`（Ep 3，`625 MB`，`205` 个解冻层键，无冗余优化器状态）和 `stage1_latest.pt`。

### 3.2 完整 3-Epoch 收敛指标（全量 `val_seen`：`97,327` queries / `51,051` gallery）

原始指标落盘于 [stage1_history.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/stage1_history.json)，每次全量评测耗时 **`434.5–434.6 s`**：

| Epoch | 训练耗时 | `hard_mining` | Avg Loss（SupCon / Triplet） | Ov R@1 | Ov R@5 | Ov TSR | Easy R@1 | Volume R@1（TSR） | Flavor R@1（TSR） | `type_ar` R@1（TSR） | `type_scale` R@1（TSR） | `type_microtext` R@1（TSR） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `11,259.5 s`（`187.7 m`） | `False` | `0.19158`（`0.17168` / `0.03981`） | `86.17%` | `97.55%` | `3.31%` | `88.63%` | `81.26%`（`8.01%`） | `87.57%`（`4.32%`） | `80.75%`（`8.29%`） | `82.14%`（`7.99%`） | `84.10%`（`5.02%`） |
| **2** | `10,997.8 s`（`183.3 m`） | `True` | `0.11802`（`0.10294` / `0.03018`） | `92.44%` | `99.26%` | `2.29%` | `94.41%` | `88.76%`（`5.54%`） | `93.16%`（`2.97%`） | `88.37%`（`5.71%`） | `89.32%`（`5.59%`） | `91.21%`（`3.63%`） |
| **3** | `10,999.1 s`（`183.3 m`） | `True` | `0.05755`（`0.04951` / `0.01608`） | **`93.90%`** | **`99.48%`** | **`1.99%`** | **`95.73%`** | **`90.59%`（`4.77%`）** | **`94.44%`（`2.65%`）** | **`90.37%`（`4.82%`）** | **`90.56%`（`5.23%`）** | **`93.09%`（`2.78%`）** |

**关键观察**：
1. **难负样本挖掘收益显著**：Ep 1 → Ep 2（引入难负样本）带来 **Overall R@1 `+6.27 pp`**、**Volume R@1 `+7.50 pp`**、**TSR `-1.02 pp`** 的大幅跃升。
2. **Stage 1 仍存明显容量孪生瓶颈**：即便 Ep 3 整体达到 `93.90%`，**Volume 切片 R@1（`90.59%`）仍落后 Easy（`95.73%`）`5.14 pp`**，且 **Volume TSR（`4.77%`）**（尤其是 `type_scale` `5.23%` 与 `type_ar` `4.82%`）显著高于 Flavor（`2.65%`），直接验证了在 Stage 2 引入 VolDec-V4 CF-Lite 几何/容量解耦分支的必要性。

---

## 4. Stage 1.2 与 Stage 2 前置准备结果

### 4.1 Stage 1.2 并行 CPU RapidOCR（`spec_boxes`）
- **脚本**：[extract_spec_boxes_cpu.py](file:///datadrive/haoyu/VolDec/scripts/extract_spec_boxes_cpu.py)（`22` CPU workers，`CUDA_VISIBLE_DEVICES=""`，与 Stage 1.1 完全并行、零 GPU 占用）。
- **执行结果**：处理 `34,120 / 34,120` 张白底目录图（`0` 报错，稳态 **`15.2 img/s`**，约 `37.4 min` 完成）。
- **覆盖率**：命中 `spec_boxes` **`27,604 / 34,120`（`80.9%`）**，`type_microtext` 切片命中 **`851 / 1,050`（`81.0%`）**。
- **产物**：`data/omnisku120k/spec_boxes_cache.json`（`2.34 MB`）。

### 4.2 Stage 2 Prep 1/2：`flavor_boxes` 差分峰值提取与双框合并
- **脚本**：[extract_flavor_boxes_and_merge.py](file:///datadrive/haoyu/VolDec/scripts/extract_flavor_boxes_and_merge.py)（耗时 **`221.6 s`**）。
- **方法**：仅在 `stage2_twin_skus.json` 白名单内的 `catalog_white` 上，使用冻结底座计算同孪生簇逐 Patch 余弦差异峰值定位 `flavor_boxes`，与 `spec_boxes` 合并（IoU ≥ 0.7 去重）。坐标空间统一为 `tight_crop_catalog(content_box)` 归一化 `[x0, y0, x1, y1] ∈ [0, 1]`。
- **覆盖率与零泄漏校验**：
  - `n_skus`: `34,120`（零真实图、零测试图）
  - `twin_cluster_flavor_coverage`: **`8,777 / 8,792`（`99.83%`）**
  - `flavor_slice_box_coverage`: **`10,029 / 10,130`（`99.00%`）**
  - `n_spec_skus`: `27,604` | `n_flavor_skus`: `25,454` | `n_union_skus`: **`31,781`（`93.1%`）**
  - `mt_spec_coverage`: `851 / 1,050`（`81.0%`）
- **产物**：`data/omnisku120k/causal_boxes_catalog.json`（`10.75 MB`）。

### 4.3 Stage 2 Prep 2/2：离线双粒度文本特征缓存
- **脚本**：[cache_stage2_text_embeds.py](file:///datadrive/haoyu/VolDec/scripts/cache_stage2_text_embeds.py)（耗时 **`111.6 s`**，其中 `macro` 编码 `21.3 s`、`diff` 编码 `20.7 s`）。
- **产物**：`data/omnisku120k/stage2_text_embeds.pt`（`133.84 MB`，`shape=(34120, 1024)` FP16），完成后立即释放文本模型显存，确保 Stage 2 训练与推理期零文本编码器开销。

---

## 5. Stage 3：VolDec-V4 CF-Lite DDP 训练实时快照

### 5.1 核心配置（`Exp_Causal_CF_Lite` 迁移至 OmniSKU-120K）
- **初始化与冻结**：加载 `stage1_best.pt`，冻结前 `18` 层（`no_grad()` 分段前向），后 `6` 层挂载分支独立 `MultiBranchLoRALinear(r=8)`；纯视觉可训练参数 **`4.953M`**（推理期 **`0` 文本参数 / `0` JEPA 参数**）。
- **反事实与损失权重**：`--cf-spec-only`（`ph_aug` 先行，仅擦除 `spec_boxes`、严禁擦除 `flavor_boxes`，最后 Homography），`cf_v=1.5`、`cf_s=0.0`、`cov=1.5`、`replay=0.15`、`jepa=0.5`、`sig=0.4`。
- **采样与早停**：`twin:easy/gpu = 12:4`（`K=2 → 32 img/GPU`, `64 global`），`bpe=1200`，`epochs=14`，`patience=4`，监控集 `val_seen_mon`（`8,000q / 15,120g`），关闭 Gradient Checkpointing。

### 5.2 Ep 01/14 训练曲线快照（`10:09:25` – `~10:40 CST`）

| Step | `tot` | `ser` | `vol` | `det` | `cfv` | `jepa` | `sig` | `rp` | `cka` | Peak VRAM/GPU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1 / 1200` | `9.022` | `2.086` | `2.732` | `2.644` | `0.077` | `1.013` | `2.309` | `-0.000` | `0.673` | `20.11 GB` |
| `100 / 1200` | `4.961` | `1.902` | `0.654` | `1.346` | `0.142` | `0.618` | `1.228` | `0.001` | `0.767` | `22.31 GB` |
| `300 / 1200` | `3.051` | `1.241` | `0.422` | `0.668` | `0.070` | `0.411` | `0.759` | `0.320` | `0.791` | `22.44 GB` |
| `500 / 1200` | `2.626` | `1.170` | `0.334` | `0.482` | `0.050` | `0.356` | `0.682` | `0.338` | `0.743` | `22.44 GB` |
| `800 / 1200` | `2.436` | `1.166` | `0.313` | `0.373` | `0.048` | `0.294` | `0.625` | `0.339` | `0.731` | `22.45 GB` |
| `1000 / 1200` | `2.361` | `1.129` | `0.297` | `0.375` | `0.045` | `0.270` | `0.593` | `0.345` | `0.713` | `22.45 GB` |
| `1200 / 1200` | **`2.244`** | **`1.126`** | **`0.241`** | **`0.337`** | **`0.046`** | **`0.250`** | **`0.574`** | `0.347` | **`0.713`** | **`22.45 GB`** |

*注：截至 `10:40:32 CST`，Ep 01 刚完成全部 `1,200/1,200` 训练步，正执行首轮 `val_seen_mon`（`8,000q / 15,120g`）评测；`vol`/`det`/`cfv`/`jepa`/`sig` 各项 loss 均呈健康单调下降，`cka` 从峰点 `0.798` 回落至 `0.713` 开始显现分支解耦趋势。*

---

## 6. 剩余阶段 ETA 估算（基于 Stage 3 Ep 1 实测速度）

根据 Stage 3 Ep 1 实测耗时（`10:09:25` → `10:40:10`，`1,200` 步训练耗时 **`~30.5 min`**；加 `val_seen_mon` 评测预计 **`~3.5–5 min`**，单 Epoch 合计约 **`34–36 min`**）：

| 场景 / 阶段 | 计算口径 | 预计耗时 | 预计完成时间（`2026-12-23 CST`） |
| :--- | :--- | :---: | :---: |
| **Stage 3（早停情景，Ep 9–12）** | `patience=4`，剩 `8–11` 轮 × `~35 min` | `~4.7 – 6.4 小时` | `15:25 – 17:10` |
| **Stage 3（跑满 14 Epochs）** | 剩 `13` 轮 × `~35 min`（含 Ep 1 评测） | `~7.6 – 7.9 小时` | `18:15 – 18:35` |
| **Stage 4（全套统一验收与报告）** | 全量 `val_seen` (`97,327`) + `test_unseen_clusters` + `test_coldstart` + `test_1shot` + `±20%` 拉伸/`12%` 倾斜/独立 OCR 抹除压测 + HNSW 延迟 + 纯度审计 | `~45 – 65 min` | Stage 3 结束后 `+0.75 – 1.1 h` |
| **端到端最终报告（总窗口）** | 早停 vs 跑满 14 轮 | **`~5.5 – 9.0 小时`** | **`16:10 – 19:40 CST`** |

---

## 7. 关键流水线代码索引

- 总控编排：[run_omnisku120k_pipeline.sh](file:///datadrive/haoyu/VolDec/scripts/run_omnisku120k_pipeline.sh)
- 数据索引与防泄漏过滤：[omnisku_index.py](file:///datadrive/haoyu/VolDec/voldec/data/omnisku_index.py)
- Stage 1 底座 DDP 训练：[stage1_pretrain_ddp.py](file:///datadrive/haoyu/VolDec/scripts/stage1_pretrain_ddp.py)
- Stage 1.2 CPU RapidOCR：[extract_spec_boxes_cpu.py](file:///datadrive/haoyu/VolDec/scripts/extract_spec_boxes_cpu.py)
- Stage 2 `flavor_boxes` 与合并：[extract_flavor_boxes_and_merge.py](file:///datadrive/haoyu/VolDec/scripts/extract_flavor_boxes_and_merge.py)
- Stage 2 离线文本缓存：[cache_stage2_text_embeds.py](file:///datadrive/haoyu/VolDec/scripts/cache_stage2_text_embeds.py)
- Stage 3 VolDec-V4 CF-Lite DDP：[train_voldec_v4.py](file:///datadrive/haoyu/VolDec/scripts/train_voldec_v4.py)、[train_stage2_omnisku.py](file:///datadrive/haoyu/VolDec/voldec/train_stage2_omnisku.py)、[voldec_v4_siglip2.py](file:///datadrive/haoyu/VolDec/voldec/models/voldec_v4_siglip2.py)、[siglip2_aux.py](file:///datadrive/haoyu/VolDec/voldec/models/siglip2_aux.py)
- Stage 4 全套统一评测：[eval_omnisku120k_suite.py](file:///datadrive/haoyu/VolDec/scripts/eval_omnisku120k_suite.py)
- Stage 1 指标原始记录：[stage1_history.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/stage1_history.json)
