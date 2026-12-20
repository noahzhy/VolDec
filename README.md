# VolDec

*Rethinking Scale Invariance for Cross-Domain Volume-Confusable Product Retrieval*

## MVP 实验报告（中文）
- **1,000-SKU 扩展实验报告（500 Easy + 250 Volume + 250 Flavor）**：[`results/MVP_1K_REPORT.md`](results/MVP_1K_REPORT.md)（指标见 [`results/1k/metrics/`](results/1k/metrics/)，图表见 [`results/1k/figures/`](results/1k/figures/)）
- **首轮 100-SKU MVP 报告（50 Easy + 25 Volume + 25 Flavor）**：[`results/MVP_REPORT.md`](results/MVP_REPORT.md)（指标见 [`results/metrics/`](results/metrics/)，图表见 [`results/figures/`](results/figures/)）

## 代码结构
- `voldec/`：核心模块（保比例 Letterbox 与几何元信息、C×M×K 孪生簇采样器、物理隔离三分支网络与防中毒损失、两阶段撞车门控重排器、货架合成器、统一评测指标）
- `scripts/`：数据集构建、基线评估、Diffusion 微调与生成、VolDec 消融训练、冷启动/未见簇压测、RapidOCR 级联、反事实拉伸与延迟压测脚本
