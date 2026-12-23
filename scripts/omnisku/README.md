# OmniSKU 双表构建

从项目根目录运行。环境需要 PyTorch、Transformers、FAISS、NetworkX、OpenCV、NumPy、Pillow、Requests 和 PyArrow。本地视觉权重位于 `models/siglip2-base-patch16-224`。只在拉取主表时需要通过环境变量提供有 Bucket 读取权限的 `HF_TOKEN`，图片请求不使用该凭据。

```bash
python scripts/omnisku/bucket.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MALLOC_ARENA_MAX=2 python -u scripts/omnisku/build.py --production --device cuda:1 --processes 10 --threads 16 --cleanup
```

默认输出目录为 `data/omnisku120k/`。下载中断后可重新执行第一条命令。已备齐两张主表后，重复执行第二条即可续跑。不要在同一目录内同时启动两个构建任务。切换输入、参数或修改处理逻辑后使用新目录。`--cleanup` 仅在验收通过后清理本次暂存的两张 CSV。验收通过的标志是 `READY`。

## 划分规则

- 输入仅为 Bucket 的 `merged/sku/sku_pms_export.csv` 和 `merged/sku/crops.csv`。忽略旧的训练、验证文件和主表中的历史计数。条码和标题去掉首尾空格后精确比较，整组排除重复的非空条码或同名 SKU。排除 Other、Others、其他和常见占位名称。跳过指向多个 SKU 的 URL 和不明确的 ProductIds。
- 所有 PMS 候选分别检测四条边。每条边的像素中至少 85% 的 RGB 三个通道均不低于 245，且各通道方差均值不超过 1500 时列为白底。每个 SKU 按列顺序取第一张合格白底，其余非白底候选并入实拍池。边缘白度属于启发式判断，背景不纯或贴边的目录图可能被分入实拍池。无白底且至少两张实拍的 SKU 仅用于 Stage 1。
- 仅对白底图估计前景。按掩膜包围盒等比归一化，使用 SigLIP2 池化特征和余弦相似度构建双向 15 近邻图。前景 LAB 直方图相似度至少 0.57，余弦至少 0.83，前景长宽比相差至多 55%，结合去规格后的标题相似度过滤。Louvain 之后再做簇内两两约束，避免仅因同品牌就连成大簇。完全相同的白底图保持同簇。单例标 Easy，同量纲规格不同标 Volume-Confused，其余多成员簇标 Flavor-Confused。类别和子类型均为自动推断。
- 种子为 42。对有实拍候选的两个孪生类别分别按簇留约 10% 给未见测试。各类别再按总簇数留约 5% 给冷启动，要求该簇每个 SKU 至少有两张候选。没有上新时间字段，冷启动模拟未见 SKU。两个测试切片的实拍仅来自 crops 主表。
- 实拍候选按 URL 排序后等分到多个区间，区间内随机抽取，优先不同原图。裁框文件名中的 32 位十六进制原图标识用于全局场景分配。无法识别的 URL 仅能保证 URL 隔离，无法证明不同 URL 一定来自不同物理场景。报告按切片列出 `known_scene` 与 `url_fallback`。没有可用时间或设备列。
- 每 SKU 训练最多 8 张，验证最多 2 张。仅有 1–2 张时优先训练。测试每 SKU 最多 2 张。下载失败、像素重复或场景冲突可能使每个 SKU 实际数量低于上限。拒绝与目录图处理后 JPEG 相同的实拍，以及全局重复的实拍 JPEG。下载失败的 URL 记录在 `failed_urls.csv`。
- 所有图在内存中转 RGB，透明区域合成白底。目录图四边预填充长边的 2.5%，至少 2 像素。双三次等比缩放后居中贴到 384 × 384 的 RGB 128 灰色画布，JPEG 质量 90。归一化 `content_box` 包含白色安全边距，右下角取开区间。中性灰区域经过 JPEG 编码后边界附近会有色差。

## 训练和评测

每个 `wds/<split>/shard-000000.tar` 包含同名的 `.jpg` 与 `.json`。常规分片 4,000 对。不足 2,000 对的尾片与前一片合并或均分，生产验收要求每片 2,000–5,000 对。元数据中的 `partition` 是 SKU 所属分区，`split` 是图像所在切片。

**训练必须按白名单筛选目录图**。`wds/catalog_white/` 同时含训练和评测锚点。Stage 1 严格使用 `sorted_train_skus.json`。Stage 2 只使用 `stage2_twin_skus.json` 的键，保留训练中有白底的孪生 SKU，并按孪生与 Easy 约 3 比 1 抽取 Easy。前景长宽比的相对极差为最大值除以最小值减一。规格簇中极差至少 0.10 标为 type_ar，否则规格比至少 1.30 标为 type_scale，其余为 type_microtext。

`test_coldstart` 只用白底图建库。单样本评测按 `test_1shot.json` 配对使用该切片中的 support 和 query。两种协议复用图片，各自报告结果。只有两张不同场景实拍均可用的 SKU 才进入单样本评测。

`sku_to_shard_index.parquet` 每行定位一张图片。按 `sku_id`、`split` 或 `partition` 过滤，`shard` 相对输出根目录，`offset` 指向 JPEG 内容首字节，`size` 表示 JPEG 字节数。

```python
from pathlib import Path
import pyarrow.parquet as pq

root = Path("data/omnisku120k")
rows = pq.read_table(root / "sku_to_shard_index.parquet",
                     filters=[("split", "=", "train_full")])
row = rows.slice(0, 1).to_pylist()[0]
with (root / row["shard"]).open("rb") as f:
    f.seek(row["offset"])
    jpeg = f.read(row["size"])
```

## 验收

`report.json` 汇总各切片的样本、SKU、分片、字节数、抽查数量和隔离结果。`inputs.json` 保存输入 SHA-256 和随机种子。`blacklist_stats.json` 与 `sampling_stats.json` 分别记录过滤和抽样。验收逐条核对 tar 数据、JPEG 哈希与索引，每片随机解码至多 24 对，检查尺寸、内容区域及离边界至少 16 像素的灰色填充。构建期间 `work/` 保存预处理后的目录图、抽样计划和断点数据库。保留时可复验。复制训练数据时可以跳过该目录。

```bash
OPENBLAS_NUM_THREADS=1 python scripts/omnisku/test_pipeline.py
python scripts/omnisku/verify.py --production
```
