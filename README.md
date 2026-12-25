# VolDec

*Rethinking Scale Invariance for Cross-Domain Volume-Confusable Product Retrieval*

## 核心报告（已整合为 2 篇主报告）
- **方法论与架构演进白皮书**：[`results/VOLDEC_TECHNICAL_WHITEPAPER.md`](results/VOLDEC_TECHNICAL_WHITEPAPER.md)（物理几何解耦、分支独立子空间、选择性因果干预、56k 工程表征律及 `MVP-100 → MVP-1K` 演进定论）
- **全量实验、跨库评测与生产落地总报告**：[`results/OMNISKU120K_MASTER_REPORT.md`](results/OMNISKU120K_MASTER_REPORT.md)（`OmniSKU-120K` 56k 全库对决、PMS 正面图清理、`SigLIP 2-Base-384` 优化消融、11 组抗熟脸后处理与三类错判归因、跨库 `RP2K` 全榜单含 `EmbeddingGemma-2`、几何/因果/延迟审计及 `384×384` Diffusion 生成模型）
- **历史分阶段原始报告归档**：[`results/archive/`](results/archive/)（22 份旧版分报告无损归档）

## 代码结构
- `voldec/`：核心模块（保比例 Letterbox 与前景紧裁、单边实拍退化增强、C×M×K 孪生簇采样器、物理隔离三分支网络与防中毒损失、零泄漏后处理与归因、两阶段碰撞门控重排器）
- `scripts/`：数据集构建（[`scripts/omnisku/README.md`](scripts/omnisku/README.md)）、Stage 1/2 DDP 训练、Diffusion 配准与训练、统一 56k + RP2K 评测及 `EmbeddingGemma-2` 基准脚本
