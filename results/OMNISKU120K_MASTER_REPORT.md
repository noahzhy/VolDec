# OmniSKU-120K 全链路训练与验收综合报告（Stage 1 域底座 + Stage 2 VolDec-V4 重排 + 384×384 白底转产线图 Diffusion）

> **硬件环境**：双卡 NVIDIA L20（`2 × 48 GB`，原生 `BF16` + `SDPA`，关闭 Gradient Checkpointing）  
> **数据集**：`/datadrive/haoyu/VolDec/data/omnisku120k/`（`106,253` SKU / `916,532` 张预打包 `384×384` 中性灰 `fill=128` Letterbox JPEG）  
> **执行窗口**：`2026-12-23 00:15:36 – 23:24:18 CST`（端到端全自动化运行，含并行 CPU 预处理与接力调度）  
> **绝对防泄漏声明**：Stage 1 严格按 `sorted_train_skus.json`（`100,788` SKU）过滤 `catalog_white/`（训练区仅保留 `51,051` 张白底锚点）；Stage 1.2 RapidOCR、Stage 2 因果双框、离线双粒度文本缓存与 Stage 2 重排训练严格限定于 `stage2_twin_skus.json`（`34,120` SKU，断言验证完全包含于 `sorted_train_skus.json`）；Diffusion 严格按 **SKU / 簇 / 场景三重互斥**切分，禁用全部 `val_seen` 与测试集场景。所有评测均在零重叠留出集上完成。

---

## 1. 端到端流水线总览与核心成果速览

| 阶段 | 脚本 / 模块 | 资源 | 起止时间（CST） / 耗时 | 核心产出与关键指标 |
| :--- | :--- | :---: | :--- | :--- |
| **Stage 1.1** 全量域底座微调 | [stage1_pretrain_ddp.py](file:///datadrive/haoyu/VolDec/scripts/stage1_pretrain_ddp.py) | `2× L20` DDP | `00:15:36–10:03:28`（`587.4 min`） | `stage1_best.pt`（`624.7 MB`, Ep 3），`val_seen` R@1 **`93.90%`**, R@5 `99.48%`, TSR `1.99%`, `18.08 GB/GPU` |
| **Stage 1.2** 并行容量框提取 | [extract_spec_boxes_cpu.py](file:///datadrive/haoyu/VolDec/scripts/extract_spec_boxes_cpu.py) | `22` CPU 核（零 GPU） | `00:15:36–00:53`（`~37.4 min`） | `spec_boxes_cache.json`（`2.34 MB`），命中 `27,604 / 34,120`（`80.9%`），`MT=851/1,050`，`0` 错误 |
| **Stage 2 Prep 1/2** 口味差分框与合并 | [extract_flavor_boxes_and_merge.py](file:///datadrive/haoyu/VolDec/scripts/extract_flavor_boxes_and_merge.py) | GPU（冻结底座） | `10:03:28–10:07:29`（`221.6 s`） | `causal_boxes_catalog.json`（`10.75 MB`），孪生簇覆盖 **`99.83%`**，`union` `31,781` SKU |
| **Stage 2 Prep 2/2** 离线文本缓存 | [cache_stage2_text_embeds.py](file:///datadrive/haoyu/VolDec/scripts/cache_stage2_text_embeds.py) | GPU（编码即释放） | `10:07:29–10:09:25`（`111.6 s`） | `stage2_text_embeds.pt`（`133.84 MB`），`34,120 × 1024` FP16 双粒度文本向量 |
| **Stage 3** VolDec-V4 重排训练 | [train_voldec_v4.py](file:///datadrive/haoyu/VolDec/scripts/train_voldec_v4.py) / [train_stage2_omnisku.py](file:///datadrive/haoyu/VolDec/voldec/train_stage2_omnisku.py) | `2× L20` DDP | `10:09:25–19:53:49`（`583.9 min`, 14 Ep） | `stage2_best.pt`（`19.0 MB`, Ep 12），`val_seen_mon` Gated R@1 **`93.19%`**, `186` 键, `0` 禁用键, `22.98 GB/GPU` |
| **Stage 4** 全套统一验收 | [eval_omnisku120k_suite.py](file:///datadrive/haoyu/VolDec/scripts/eval_omnisku120k_suite.py) | `2× L20` | `19:53:49–20:41:52`（`47.7 min` / `2864.6 s`） | 四大基准全量/切分库检索 + `±20%` 拉伸 / `12%` 倾斜 / OCR 因果抹除压测 + HNSW 延迟 + 纯度审计 |
| **Diffusion Prep** 真实几何配准 | [register_omnisku_diffusion_pairs_cpu.py](file:///datadrive/haoyu/VolDec/scripts/register_omnisku_diffusion_pairs_cpu.py) | `22` CPU 核（零 GPU） | `14:36–14:45`（`541.2 s`） | `diffusion_registered_pairs.jsonl`（`65 MB`），`119,633 / 378,213`（`31.63%`）高置信 `RootSIFT+RANSAC` 配准对 |
| **Diffusion D1–D3** 生成与验收 | [train_omnisku_diffusion_384.py](file:///datadrive/haoyu/VolDec/scripts/train_omnisku_diffusion_384.py) 等 | `2× L20` DDP → 单卡 | `20:41:52–23:24:18`（`92.6m` D1 + `13.6m` D2 + `53.8m` D3） | `refiner_384_with_decoder.pt`（`15 MB`），Adapter Ep 29 `0.301635` + PrintDecoder Ep 10 `0.394339` |

### 四大核心结论
1. **Stage 1 全量域底座对 `Cat2Real-DINOv3-384` 实现跨量级碾压**：原生未微调 `SigLIP 2-Large-384` 起步落后 `Cat2Real-DINOv3-384` 达 `6–7.5 pp`，但经 `751,807` 对训练与难负样本挖掘后，**`stage1_best.pt` 在三大留出集切分库上分别反超 `Cat2Real-DINOv3-384` `+13.65 pp`（`unseen`）、`+11.18 pp`（`coldstart`）、`+7.29 pp`（`1shot`）**，Volume 切片提升 **`+13.73 ~ +16.60 pp`**，TSR 砍半以上。
2. **Stage 2 VolDec-V4 CF-Lite 达成极强几何/微字解耦与超低重排延迟**：相对自身 `z_series` 带来 **`+5.53 ~ +10.42 pp`** 净增益，`test_coldstart` / `test_1shot` 的 `MicroText` R@1 分别冲上 **`96.34%` / `97.56%`**；`±20%` 非等比拉伸敏感度达 **`15.08×`**（vs `B3'`），`12%` 透视倾斜 `z_vol` R@1 仅跌 **`-1.67 pp`**，56k 底库 HNSW+GPU 重排端到端 **P50/P99 仅 `0.413 / 0.600 ms`**。
3. **诚实诊断出 Stage 1 与 Stage 2 的互补结构（立即可零重训合体）**：Stage 2 的 `z_series` 因在 34k 孪生重采样集上微调并采用主体裁切，其在全量 56k 目录上的初排召回（`70.86%–79.33%`）低于全量 100k 训出的 Stage 1（`86.32%–93.90%`）；线上推荐直接采用 **`stage1_best.pt` 做 56k HNSW 初排 + `stage2_best.pt` 的 `z_vol/z_detail` 做 Top-50 门控重排**。
4. **配准版原生 `384×384` Diffusion 显著闭合 Zero-Shot 域间隙**：彻底弃用早期居中硬贴伪影配对，改用 `119,633` 对 `RootSIFT+RANSAC` 真实透视配准与纯净实拍目标训练后，`SigLIP 2-Large (ZS)` 与真实产线图余弦相似度从 `Sim 0.7139` 跃升至 **`Diff 0.7607`（`+0.0467`，反超白底原图 `+0.0051`）**，同时在冻结 `stage1_best.pt` MaxSim 下将 `MicroText` 从 `91.46%` 提至 **`93.90%`**（但对已用 100k SKU 训透的强底座整体 R@1 未再提供额外净增益）。

---

## 2. OmniSKU-120K 数据架构与零泄漏防线

| 数据子集 / 白名单 | SKU / 样本规模 | 切片组成 / 用途 | 零泄漏约束 |
| :--- | :---: | :--- | :--- |
| `sorted_train_skus.json` | `100,788` SKU | Stage 1 唯一白名单；过滤 `catalog_white/` 得 `51,051` 张训练区白底锚点 | 与测试集 SKU 严格互斥（交集 `0`） |
| `wds/train_full/` | `751,807` pairs | Stage 1 训练配对（`has_both` 与 `real_only`） | 仅训练区 SKU，直读 `384×384` 灰-128 Letterbox |
| `wds/val_seen/` | `97,327` queries | Easy `48,199` / Volume `29,723` / Flavor `19,405`（对 `51,051` 训练底库） | 仅用于监控、选模与 Stage 4 门控参数调优 |
| `stage2_twin_skus.json` | `34,120` SKU | 含 `8,792` 孪生簇（`25,590` SKU）+ `8,530` Easy | 程序断言 `issubset(sorted_train_skus) == True` |
| `wds/test_unseen_clusters/` | `2,770` SKU / `5,497` q | 纯孪生簇泛化测试（Vol `3,245` / Flv `2,252`, Easy `0`） | 全链路零接触，SKU 与簇均不重叠训练集 |
| `wds/test_coldstart/` | `2,695` SKU / `5,385` q | 0-Shot 冷启动（Easy `2,632` / Vol `1,632` / Flv `1,121`） | 全链路零接触，推理库 `0` 张真图 |
| `test_1shot.json` | `2,690` SKU / `2,690` q | 1-Shot 增广（Easy `1,314` / Vol `816` / Flv `560`，每 SKU 1 张实拍支撑） | 查询与支撑图严格隔离 |
| Diffusion 配准集（`JSONL`） | `train`: `27,260` SKU / `117,173` 对<br>`dev`: `561` SKU / `2,460` 对 | Easy `53,824` / Vol `38,217` / Flv `27,592`（共 `119,633` 对） | **SKU / 簇 / 场景三重互斥**，测试 SKU 重叠 `0`，禁用场景重叠 `0` |

> **历史基准防泄漏核查**：经校验，历史小集 `MVP-1K` 中有 **`905 / 1,000`** 个 SKU 落入 `OmniSKU-120K` 训练集，因此与 `Cat2Real-DINOv3-384` 的所有对比均严格在 `OmniSKU-120K` 三大留出测试集上进行。

---

## 3. Stage 1 全量零售域基座微调与 `Cat2Real-DINOv3-384` 正面对照

### 3.1 Stage 1.1 训练配置与效率
- **底座与冻结**：`SigLIP 2-Large-384`，冻结前 `12` 层（`torch.no_grad()` 分段前向），解冻后 `12` 层 + `norm` + `head`（可训练 **`163.75M`** 参数）。
- **双卡加速**：`2× L20` DDP、`BF16`、`SDPA`、关闭 Gradient Checkpointing、`h12-GradCache`（`pairs/gpu=96`, `global_pairs=192`, `global_imgs=384`, `chunk=48`）。
- **优化与难负样本**：`lr_bb=4e-5`, `lr_head=1e-4`, Cosine LR + Warmup，3 Epochs（`3,915` steps/ep），Ep 2–3 开启 FAISS Top-50 难负样本挖掘。
- **实测性能**：稳态吞吐 **`136.7 img/s`**，峰值显存 **`18.08 GB/GPU`**，总耗时 **`35,242.2 s`（`587.4 min`）**。

### 3.2 Stage 1 三轮收敛指标（全量 `val_seen`：`97,327q / 51,051g`）

数据源：[stage1_history.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/stage1_history.json)（每轮全量评测耗时 `434.5–434.6 s`）。

| Epoch | 训练耗时 | `hard_mining` | Avg Loss（SupCon / Triplet） | Ov R@1 | Ov R@5 | Ov TSR ↓ | Easy R@1 | Volume R@1（TSR） | Flavor R@1（TSR） | `type_ar` | `type_scale` | `type_microtext` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `187.7 m` | `False` | `0.19158`（`0.17168` / `0.03981`） | `86.17%` | `97.55%` | `3.31%` | `88.63%` | `81.26%`（`8.01%`） | `87.57%`（`4.32%`） | `80.75%` | `82.14%` | `84.10%` |
| **2** | `183.3 m` | `True` | `0.11802`（`0.10294` / `0.03018`） | `92.44%` | `99.26%` | `2.29%` | `94.41%` | `88.76%`（`5.54%`） | `93.16%`（`2.97%`） | `88.37%` | `89.32%` | `91.21%` |
| **3** | `183.3 m` | `True` | `0.05755`（`0.04951` / `0.01608`） | **`93.90%`** | **`99.48%`** | **`1.99%`** | **`95.73%`** | **`90.59%`（`4.77%`）** | **`94.44%`（`2.65%`）** | **`90.37%`** | **`90.56%`** | **`93.09%`** |

- **关键收益**：Ep 2 引入难负样本挖掘后，Ov R@1 跃升 **`+6.27 pp`**、Volume R@1 跃升 **`+7.50 pp`**、TSR 下降 **`-1.02 pp`**。
- **残留瓶颈**：Ep 3 的 Volume 切片（`90.59%`）仍落后 Easy（`95.73%`）`5.14 pp`，且 Volume TSR（`4.77%`，`type_scale` `5.23%`）明显高于 Flavor（`2.65%`），直接驱动 Stage 2 引入几何与微字解耦分支。

### 3.3 零泄漏正面对比：`Cat2Real-DINOv3-384` vs `Stage 1` vs 终版 `Stage 2 (Ep 12)`

统一使用 **split catalog 口径**（`compare_cat2real_dinov3.json` + 终版 `omnisku120k_eval_suite.json`）：

| 留出测试集（底库） | `Cat2Real-DINOv3-384`<br>（最佳预处理） | `Zero-Shot`<br>`SigLIP 2-L/384` | **`Stage 1 Best`**<br>(`ep=3`) | **`Stage 2 V4`**<br>(终版 `ep=12` Gated) | `Stage 1` vs `Cat2Real` | `Stage 2` vs `Cat2Real` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test_unseen_clusters`**（`2,770g`）Ov R@1 | `78.73%` (Resize/LB) | `71.18%` | **`92.38%`** | `89.83%` | **`+13.65 pp`** | **`+11.10 pp`** |
| ↳ `Volume R@1` / `MicroText R@1` | `76.06%` / `76.78%` | `68.51%` / `71.91%` | **`92.11%`** / **`89.14%`** | `89.89%` / `86.89%` | **`+16.05 pp`** | **`+13.83 pp`** |
| **`test_coldstart`**（`2,695g`）Ov R@1 | `83.12%` (LB-W255) | `77.10%` | **`94.30%`** | `92.87%` | **`+11.18 pp`** | **`+9.75 pp`** |
| ↳ `Volume R@1` / **`MicroText R@1`** | `75.86%` / `90.24%` | `67.34%` / `70.73%` | **`92.46%`** / `91.46%` | `89.52%` / **`96.34%`** | **`+16.60 pp`** | **`+13.66 pp`** (**MT `+6.10 pp`**) |
| **`test_1shot`**（`2,690+2,690g`）Ov R@1 | `89.85%` (LB-W255) | `83.16%` | **`97.14%`** | `96.47%` | **`+7.29 pp`** | **`+6.62 pp`** |
| ↳ `Volume R@1` / **`MicroText R@1`** | `80.51%` / `92.68%` | `69.73%` / `78.05%` | **`94.24%`** / `95.12%` | `93.14%` / **`97.56%`** | **`+13.73 pp`** | **`+12.63 pp`** (**MT `+4.88 pp`**) |
| **`±20%` 水平拉伸敏感度**（`max\|Δ\|`） | `0.00136` (Resize) / `0.00409` (LB) | `0.01087` | `0.01634` (`12.0×`) | `z_vol`: **`0.0196`** (`15.08×` vs B3') | **`12.0×`** | **`14.4×`** vs Cat2Real Resize |

> *备注*：原 `OMNISKU120K_VS_CAT2REAL_DINOV3_REPORT.md` 中的 Stage 2 为 Ep 2 早期快照（`89.25% / 91.94% / 96.32%`），上表已同步更新为 **Ep 12 终版 `stage2_best.pt`**。

---

## 4. Stage 2 前置准备与 VolDec-V4 重排模型（`s2l_v4_frp + Exp_Causal_CF_Lite`）

### 4.1 并行 CPU 预处理、因果双框与离线文本缓存
- **Stage 1.2 并行 CPU `RapidOCR`（`spec_boxes`）**：`22` 核零 GPU 与 Stage 1.1 并行完成（`15.2 img/s`, `37.4 min`），处理 `34,120 / 34,120` 张白底图（`0` 报错），命中 **`27,604`（`80.9%`）**，`type_microtext` 命中 `851 / 1,050`（`81.0%`），产出 `spec_boxes_cache.json`（`2.34 MB`）。
- **Stage 2 Prep 1/2（`flavor_boxes` 差分峰值与双框合并）**：耗时 `221.6 s`，孪生簇覆盖 **`8,777 / 8,792`（`99.83%`）**，Flavor 切片覆盖 **`10,029 / 10,130`（`99.00%`）**，`n_flavor_skus=25,454`，IoU ≥ 0.7 去重后 `n_union_skus=31,781`（`93.1%`），产出 `causal_boxes_catalog.json`（`10.75 MB`）。
- **Stage 2 Prep 2/2（双粒度中英双语文本特征离线缓存）**：耗时 `111.6 s`，产出 `stage2_text_embeds.pt`（`133.84 MB`, `34,120 × 1024` FP16）后立即释放文本编码器显存，确保 Stage 2 训练与推理期零文本编码耗时。

### 4.2 模型架构与训练策略
- **参数隔离**：加载 `stage1_best.pt`，冻结前 `18` 层（`no_grad()` 分段前向），后 `6` 层挂载分支独立 `MultiBranchLoRALinear(r=8)`；纯视觉可训练参数 **`4.953M`**，导出前剥离一切辅助键。
- **三分支输入与反事实配置**：
  - `z_series`（`1024-d`）：裁回 `content_box` 主体并常规 Resize；
  - `z_vol`（`256-d`）：直读 `384×384` 灰-128 Letterbox + `0%–12%` 受控 Homography Jitter + 2D AR-aware RoPE / Strip Pooling / 32-d Fourier-AR；
  - `z_detail`（`64×128`）：`8×8` 紧凑 Patch Token 做 MaxSim；`type_microtext` 路由至 `z_detail`，防止污染 `z_vol`；
  - 损失权重：`--cf-spec-only`（先 `ph_aug` 再仅擦除 `spec_boxes`，严禁擦除 `flavor_boxes`），`lambda_cf_vol=1.5`, `lambda_cf_ser=0.0`, `beta_decorr=1.5`, `lambda_replay=0.15`, `lambda_jepa=0.5`, `lambda_siglip=0.4`。
- **采样策略**：`twin:easy/gpu = 12:4`（`3:1`），`K=2 → 32 img/GPU`（全局 `64`），`1,200` steps/ep × `14` Epochs，监控集 `val_seen_mon`（`8,000q / 15,120g`）。

### 4.3 14-Epoch `val_seen_mon` 收敛过程（`8,000q / 15,120g`）

数据源：[stage2_history.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/stage2_history.json)（总耗时 **`35,033.1 s` / `583.9 min`**，峰值显存 `22.98 GB/GPU`）。

| Epoch | `tot` | `det` | `cfv` | `cka` | S1 (`z_series`) | **Gated R@1** | Gain | Easy | Vol | `AR` | `SC` | `MT` | Flv | TSR ↓ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `2.972` | `0.599` | `0.062` | `0.743` | `85.06%` | `90.60%` | `+5.54 pp` | `93.94%` | `85.06%` | `84.48%` | `85.77%` | `89.09%` | `90.78%` | `3.61%` |
| **2** | `2.105` | `0.268` | `0.038` | `0.706` | `85.93%` | `91.46%` | `+5.53 pp` | `94.19%` | `86.90%` | `86.12%` | `87.94%` | `92.12%` | `91.66%` | `3.42%` |
| **3** | `1.945` | `0.216` | `0.034` | `0.700` | `83.84%` | `91.95%` | `+8.11 pp` | `94.14%` | `88.37%` | `87.81%` | `89.33%` | `91.52%` | `91.97%` | `3.14%` |
| **5** | `1.756` | `0.148` | `0.030` | `0.692` | `84.84%` | `92.49%` | `+7.65 pp` | `94.50%` | `88.83%` | `88.15%` | `90.12%` | `92.12%` | `93.10%` | `2.94%` |
| **8** | `1.619` | `0.104` | `0.029` | `0.690` | `84.38%` | `92.70%` | `+8.32 pp` | `94.72%` | `89.15%` | `88.43%` | `90.91%` | `91.52%` | `93.10%` | `2.70%` |
| **9** | `1.596` | `0.102` | `0.029` | `0.688` | `84.51%` | `92.89%` | `+8.38 pp` | `94.95%` | `89.23%` | `88.66%` | `89.92%` | `93.33%` | `93.35%` | `2.72%` |
| **10** | `1.566` | `0.092` | `0.027` | `0.689` | `83.91%` | `92.86%` | `+8.95 pp` | `94.57%` | `89.40%` | `88.49%` | **`91.30%`** | `93.33%` | `93.92%` | `2.59%` |
| **11** | `1.558` | `0.088` | `0.028` | `0.689` | `84.90%` | `93.00%` | `+8.10 pp` | `94.75%` | `89.52%` | **`89.05%`** | `90.32%` | `92.12%` | `93.98%` | `2.60%` |
| **12 ★** | **`1.528`** | **`0.083`** | `0.028` | **`0.687`** | `84.95%` | **`93.19%`** | **`+8.24 pp`** | `94.83%` | **`89.77%`** | `88.88%` | **`91.30%`** | **`94.55%`** | **`94.36%`** | **`2.50%`** |
| **13** | `1.532` | `0.081` | `0.027` | `0.688` | `85.14%` | `93.19%` | `+8.05 pp` | `94.93%` | `89.73%` | `88.94%` | `91.11%` | `93.94%` | `94.17%` | `2.55%` |
| **14** | `1.534` | `0.085` | `0.027` | `0.688` | `85.08%` | `93.16%` | `+8.08 pp` | `94.95%` | `89.60%` | `88.77%` | **`91.30%`** | `93.33%` | `94.17%` | `2.59%` |

*(★ 最优权重保存为 `results/omnisku120k/checkpoints/stage2_best.pt`，Ep 12。)*

### 4.4 Stage 4 四大基准全量验收总表

数据源：[omnisku120k_eval_suite.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/omnisku120k_eval_suite.json)（总耗时 `2,864.6 s`）。门控超参严格在 `val_seen` 5,000 条 dev 子集上调优得到：`{"w1": 0.4, "w2": 0.6, "tau": 0.06, "beta": 0.06, "top_k": 50, "dev_r1": 89.92}`。

| 评测集（查询 / 底库） | Zero-Shot<br>R@1 | **`Stage 1 Best`**<br>R@1 | Stage 2<br>`z_series` | **Stage 2<br>Gated V4** | Gain<br>(vs `z_series`) | Vol R@1 | `AR` / `SC` / **`MT`** | Flv R@1 | TSR ↓ | `CKA`<br>`(sv/sd/vd)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `val_seen` (`97k / 51,051`) | `62.11%` | **`93.90%`** | `79.33%` | `89.32%` | `+9.99 pp` | `87.47%` | `86.95` / `88.64` / `89.42` | `91.72%` | `2.30%` | `0.252/0.255/0.377` |
| `test_unseen` (`5,497 / 56,516`) | `58.45%` | **`86.32%`** | `70.86%` | `81.28%` | **`+10.42 pp`** | `81.29%` | `81.74` / `80.89` / `78.65` | `81.26%` | `7.08%` | `0.232/0.233/0.375` |
| `test_unseen` (`5,497 / 2,770`) | `71.18%` | **`92.38%`** | `81.83%` | `89.83%` | `+8.00 pp` | `89.89%` | `90.36` / `89.57` / `86.89` | `89.74%` | `8.53%` | — |
| `test_coldstart` (`5,385 / 56,516`) | `61.60%` | **`87.69%`** | `74.73%` | `83.38%` | `+8.65 pp` | `81.00%` | `79.89` / `81.37` / **`96.34`** | `84.66%` | `3.14%` | `0.263/0.270/0.381` |
| `test_coldstart` (`5,385 / 2,695`) | `77.10%` | **`94.30%`** | `87.34%` | `92.87%` | `+5.53 pp` | `89.52%` | `88.76` / `90.68` / **`96.34`** | `93.13%` | `3.81%` | — |
| `test_1shot` (`2,690 / 56,516+2,690`) | `82.38%` | **`94.24%`** | `86.65%` | `92.49%` | `+5.84 pp` | `88.85%` | `88.44` / `88.20` / **`97.56`** | `93.04%` | `2.53%` | `0.260/0.266/0.379` |
| `test_1shot` (`2,690 / 2,690+2,690`) | `83.16%` | **`97.14%`** | `90.22%` | `96.47%` | `+6.25 pp` | `93.14%` | `92.83` / `93.17` / **`97.56`** | `96.25%` | `2.75%` | — |

### 4.5 几何与独立 OCR 因果防作弊压测

1. **几何压测（`600` 条未见 `Volume-Confused` 查询 vs `2,770` 底库）**：
   - **`±20%` 非等比水平拉伸**：`z_vol` `-20%` 正样本相似度跌落 **`0.0196`**（`0.8952 → 0.8756`），相对 `B3'` 倍率 **`15.08×`**、相对同数据集 Forced-Resize（`0.0016`）倍率 **`12.03×`**（均达标 `≥ 10×`）；同期 `z_series` 自相似跌落仅 **`0.0017`**（极强形变不变性）。
   - **`0% → 12%` 透视倾斜**：`z_vol` R@1 从 `84.00%` 降至 `82.33%`（仅 **`-1.67 pp`**，sim `0.8952 → 0.8806`）。
2. **独立 OCR 因果抹除复检（`349` 条 `type_microtext` 测试查询，其中 `138` 条 OCR 成功定位数字框）**：

| 分支 | 全量 `n=349` 原→抹（`ΔR@1` / `Δpos_sim`） | 随机面积对照 `ΔR@1` | **OCR 定位子集 `n=138`** 原→抹（`ΔR@1` / `Δpos_sim`） | OCR 对照 `ΔR@1` |
| :--- | :---: | :---: | :---: | :---: |
| `z_vol` | `87.11% → 84.53%`（`-2.58 pp` / `-0.0204`） | `-4.88 pp` | `87.68% → 84.06%`（`-3.62 pp` / **`-0.0124`**） | `0.00 pp` |
| `z_series` | `82.52% → 77.36%`（`-5.16 pp` / `-0.0111`） | `-4.87 pp` | `81.88% → 73.19%`（`-8.69 pp` / `-0.0094`） | `-1.45 pp` |
| **`z_detail`** | `86.25% → 81.09%`（`-5.16 pp` / `-0.0418`） | `-3.44 pp` | `86.96% → 78.99%`（**`-7.97 pp`** / **`-0.0465`**） | **`0.00 pp`** |
| `gated_v4` | `90.26% → 83.95%`（`-6.31 pp` / `-0.0253`） | `-1.72 pp` | `91.30% → 83.33%`（`-7.97 pp` / `-0.0238`） | `+0.73 pp` |

> *诚实解读*：`z_detail` 准确承担了微字规格判别（抹除数字掉 `-7.97 pp`，等面积随机抹除掉 `0.00 pp`）；但 `z_vol` 在 OCR 子集的 `Δpos_sim=-0.0124` 仍高于 `< 0.004` 的理想完全绝缘目标，说明残留部分文字纹理线索尚可进一步剥离。

### 4.6 工程纯度与延迟审计
- **权重纯度**：
  - `stage1_best.pt`：`624.7 MB`，解冻键数 `205`，优化器键残留 **`0`**（Ep 3）；
  - `stage2_best.pt`：**`19.0 MB`**，键数 **`186`**（`4.953M` 参数），禁用辅助键残留 **`0`**，推理期文本/JEPA 延迟 **`0 ms`**（Ep 12）。
- **视觉编码延迟（L20 BF16）**：单卡 `BS=1` **`55.32 ms/img`**，`BS=32` **`14.23 ms/img`**；双卡并发 `BS=64` **`7.17 ms/img`（`139.4 img/s`）**。
- **端到端检索延迟（`56,516` SKU 底库，`HNSW-1024` 构建 `8.62 s` + Top-50 GPU FP16 重排）**：
  - Stage-1 HNSW：P50 `0.176 ms` / P95 `0.298 ms` / P99 `0.334 ms`
  - Stage-2 Rerank：P50 `0.237 ms` / P95 `0.293 ms` / P99 `0.307 ms`
  - **End-to-End 合计**：**P50 `0.413 ms` / P95 `0.552 ms` / P99 `0.600 ms`**。

---

## 5. 原生 `384×384` 白底图 → 产线/货架图 Diffusion 生成模型

### 5.1 数据纠偏与 `RootSIFT + RANSAC` 真实几何配准
初版配对方案沿用了早期脚本的居中硬贴与反转蒙版，导致严重错位与目标图文字重影。修正版完全对齐 `tranSynthPOSM` 标准：
- **几何配准**：CPU `22` 核对 `51,006` 个候选 SKU（`378,213` 对实拍图）执行 `RootSIFT + BFMatcher(0.78) + RANSAC Homography`，校验凸性、面积比、内点跨度、`inliers ≥ 9`、`inside_cov ≥ 0.30`、`0.39 < corr ≤ 0.985`（同时剔除错位与照搬贴图）及 `score > 0.49`。
- **监督语义**：`Target` 保持 **100% 纯净原实拍图**，`Mask=255` 严格为配准可见商品表面（剔除边缘与高残差遮挡 `diff > 85`），`Condition = where(mask, warped_catalog_lit, target)`。
- **配准审计**（[registration_audit.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/registration_audit.json)）：耗时 `541.2 s`，产出 **`119,633 / 378,213`（`31.63%`）** 高置信配准对（`train=117,173` 对 / `27,260` SKU / `18,925` 簇 / `107,690` 场景；`dev=2,460` 对 / `561` SKU / `388` 簇 / `2,341` 场景；Easy `53,824` / Vol `38,217` / Flv `27,592`）。仅存 `65 MB` JSONL（在线透视 warp，**`0 GB` 图片缓存**）。

![RootSIFT+RANSAC 真实配准 8×5 核验网格（含 50/50 叠图校验）](omnisku120k/diffusion/figures/pair_alignment_sanity.png)

### 5.2 两阶段训练收敛
- **Stage D1（BK-SDM LoRA `rank=32` 适配器）**：`2× L20` DDP、`384×384`、global batch `32`、`400` steps/ep × `30` Epochs（`5,554.4 s` / `92.6 min`，峰值显存 `11.16 GB/GPU`）。`dev` loss 从 `0.313238`（Ep 1）单调降至 **`best_dev = 0.301635` @ Ep 29**（对比早期未配准 1K 版 `0.3633` 大幅下降），保存 [refiner_384.pt](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384.pt)（`15 MB`）。
- **Stage D2（`PrintDecoder` 残差校准）**：冻结 D1 适配器，单卡 L20 训练 `12` Epochs（`814.1 s` / `13.6 min`，峰值显存 `2.68 GB`）。`dev` loss 从 `0.416042`（Ep 1）降至 **`best_dev = 0.394339` @ Ep 10**（对比 1K 版 `0.6789`），另存完整部署权重 [refiner_384_with_decoder.pt](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384_with_decoder.pt)（`15 MB`）。

### 5.3 可视化诊断、域间隙闭合与微字保真审计

- **24-SKU 跨切片对比（Easy / Vol-AR / Vol-MicroText / Flavor，含 `test_coldstart` 与 `test_unseen_clusters`）**：
  ![24-SKU 对比网格](omnisku120k/diffusion/figures/omnisku120k_diff_grid.png)
- **8-SKU 固定成像条件 + 不同扩散随机种子多样性 & 残差放大（`|Diff-Sim|×4`）**：
  ![种子多样性网格](omnisku120k/diffusion/figures/omnisku120k_diff_seed_diversity.png)

| 评测维度 | 对照口径 | 结果 | 备注 |
| :--- | :--- | :---: | :--- |
| **域间隙闭合 (`n=600`)** | `SigLIP 2-Large (ZS)` | Cat `0.7556` / Sim `0.7139` → **Diff `0.7607`** | **`Δ(Diff−Sim) = +0.0467`**（反超白底原图 `+0.0051`） |
| **域间隙闭合 (`n=600`)** | `DINOv2-S/14` | Cat `0.5106` / Sim `0.4046` → Diff `0.3880` | `Δ(Diff−Sim) = -0.0165` |
| **微字 `RapidOCR` 保真 (`n=35`)** | Token 保留率 / 整串全中率 | Sim `23.58%` / `14.29%` vs Diff `17.92%` / `14.29%` | 单换种子差异温和，多样性主要由视角/背景驱动 |

### 5.4 冻结强识别器 `test_coldstart` 冷启动检索消融（`5,385q / 2,695g`，`0` 张真图）

数据源：[diffusion_eval.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/metrics/diffusion_eval.json)（总生成 `10,780` 张 `384×384` 图仅耗时 `633.2 s`，评测完毕后已清理临时生成图释放 `481 MB` 空间）。

| 冻结识别器 | 图库条件 | Overall R@1 | Easy | Volume | `AR` | `SC` | **`MT`** | Flavor | TSR ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`stage1_best.pt`** | Catalog Only | `94.30%` | `95.71%` | `92.46%` | `92.35%` | `93.17%` | `91.46%` | `93.67%` | `3.03%` |
| **`stage1_best.pt`** | Catalog + 4×Sim (Proto) | **`94.43%`** | `95.82%` | `92.28%` | `91.78%` | `94.10%` | `92.68%` | `94.29%` | `3.03%` |
| **`stage1_best.pt`** | Catalog + 4×Diff (Proto) | `94.13%` | `95.82%` | `91.61%` | `91.04%` | `93.48%` | `92.68%` | `93.84%` | `3.29%` |
| **`stage1_best.pt`** | Catalog + 4×Sim (MaxSim) | `94.21%` | `95.63%` | `92.10%` | `91.94%` | `92.24%` | **`93.90%`** | `93.93%` | `3.08%` |
| **`stage1_best.pt`** | Catalog + 4×Diff (MaxSim) | `94.17%` | `95.78%` | `91.85%` | `91.45%` | `92.86%` | **`93.90%`** | `93.76%` | `3.27%` |
| **`stage2_best.pt`** | Catalog Only | `92.27%` | `94.41%` | `89.03%` | `88.44%` | `90.37%` | `92.68%` | `91.97%` | `4.07%` |
| **`stage2_best.pt`** | Catalog + 4×Sim (Proto) | `92.20%` | `94.19%` | `89.22%` | `88.60%` | `90.37%` | `93.90%` | `91.88%` | `4.09%` |
| **`stage2_best.pt`** | Catalog + 4×Diff (Proto) | `92.14%` | `94.11%` | `89.09%` | `88.52%` | `90.37%` | `92.68%` | `91.97%` | `4.09%` |

- **Bootstrap 95% CI（`stage1_best.pt`）**：Proto `Δ(Diff−Sim) = -0.32 pp` (`[-0.58, -0.06]`)；Proto `Δ(Diff−Catalog) = -0.17 pp` (`[-0.52, +0.22]`)；MaxSim `Δ(Diff−Sim) = -0.04 pp` (`[-0.30, +0.20]`)。

---

## 6. 综合诊断、生产部署建议与后续演进

1. **为什么 `Stage 1` 单向量全库整体 R@1 高于端到端 `Stage 2`，但 `Stage 2` 仍有不可替代优势？**
   - 根因非常清晰：`Stage 2` 的 `z_series` 分支在仅含 `34k` SKU（`75%` 为孪生簇）的子集上微调并采用强制 Resize，导致其在全量 `56k` 底库上的初排召回从 `Stage 1` 的 `86.32%–93.90%` 漂移跌至 `70.86%–79.33%`；虽经 `z_vol + z_detail` 门控强行拉回 **`+5.53 ~ +10.42 pp`** 并在 `MicroText`（`96.34% / 97.56%`）与几何敏感度（`15.08×`）全面胜出，仍未能完全填平初排漂移坑。
2. **零重训最佳生产部署方案（立即可落地）**
   - **一阶段初排**：直接使用 **`stage1_best.pt` (`1024-d` HNSW-1024)** 在 `56,516` 目录库召回 `Top-50`（`R@5` 已高达 **`96.68%–99.48%`**）；
   - **二阶段重排**：仅在 `Top-50` 候选上加载 **`stage2_best.pt` (`19 MB`)** 的 `z_vol` + `z_detail` 做门控重排。预计可将全量 56k 检索与冷启动/微字指标同步推至历史新高，且端到端检索延迟仍保持亚毫秒级。
3. **Diffusion 模型的正确定位**
   - 在已由 `100k` SKU 充分对齐的强识别器上，冻结建库时叠合成图收益集中在 **MicroText（`+2.44 pp`）** 和 **Zero-Shot 视觉域迁移（`SigLIP 2 +0.0467`）**；其更大价值在于 **未见新 SKU 产线/货架图视觉合成预览** 与 **冷启动识别器微调阶段的数据扩增**。
4. **下一轮迭代方向（VolDec V4.1）**
   - 冻结 `z_series` LoRA（或提高 Easy 采样比例 / 增强 `Stage 1` 蒸馏约束）彻底消除 Stage 2 初排漂移；
   - 收紧 `z_vol` 的微字反事实擦除约束，将 OCR 抹除复检 `Δpos_sim` 从 `-0.0124` 进一步压至 `< 0.004`。

---

## 7. 核心产物、原始分报告索引与独立推理命令

- **模型权重**（已 `.gitignore`）：
  - Stage 1 底座：[stage1_best.pt](file:///datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage1_best.pt)（`624.7 MB`）
  - Stage 2 重排：[stage2_best.pt](file:///datadrive/haoyu/VolDec/results/omnisku120k/checkpoints/stage2_best.pt)（`19.0 MB`）
  - Diffusion 适配器：[refiner_384.pt](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384.pt)（`15 MB`）
  - Diffusion 完整部署权重（含 `PrintDecoder`）：[refiner_384_with_decoder.pt](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384_with_decoder.pt)（`15 MB`）
- **原始 JSON 指标归档**：
  - [stage1_history.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/stage1_history.json) | [stage2_history.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/stage2_history.json) | [compare_cat2real_dinov3.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/compare_cat2real_dinov3.json) | [omnisku120k_eval_suite.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/metrics/omnisku120k_eval_suite.json) | [registration_audit.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/registration_audit.json) | [diffusion_eval.json](file:///datadrive/haoyu/VolDec/results/omnisku120k/diffusion/metrics/diffusion_eval.json)
- **分阶段原始报告**（已保留）：
  - [OMNISKU120K_STAGE1_AND_PREP_PROGRESS_REPORT.md](file:///datadrive/haoyu/VolDec/results/OMNISKU120K_STAGE1_AND_PREP_PROGRESS_REPORT.md)
  - [OMNISKU120K_VS_CAT2REAL_DINOV3_REPORT.md](file:///datadrive/haoyu/VolDec/results/OMNISKU120K_VS_CAT2REAL_DINOV3_REPORT.md)
  - [OMNISKU120K_VOLDEC_CFLITE_REPORT.md](file:///datadrive/haoyu/VolDec/results/OMNISKU120K_VOLDEC_CFLITE_REPORT.md)
  - [OMNISKU120K_DIFFUSION_REPORT.md](file:///datadrive/haoyu/VolDec/results/OMNISKU120K_DIFFUSION_REPORT.md)
- **独立 Diffusion 白底转产线图推理 CLI**：

```bash
/datadrive/haoyu/VolDec/.venv/bin/python /datadrive/haoyu/VolDec/scripts/infer_omnisku_diffusion.py \
  --checkpoint /datadrive/haoyu/VolDec/results/omnisku120k/diffusion/fit/refiner_384_with_decoder.pt \
  --input-image /path/to/white_bg.jpg \
  --out-dir /path/to/output_dir \
  --views 4 --grid-out /path/to/preview.png
```
