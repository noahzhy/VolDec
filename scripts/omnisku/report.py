"""Write a compact, human-readable companion to the verification report."""
from pathlib import Path
import json


def markdown(root, report):
    r = report
    rows = []
    for split, st in r['splits'].items():
        rows.append(f"| {split} | {st['skus']:,} | {st['images']:,} | {st['shards']} | "
                    f"{st['bytes']/1e9:.3f} | {st.get('known_scene',0):,} | "
                    f"{st.get('url_fallback',0):,} | {st['decoded']:,} |")
    totals = r['availability']
    purge = r['blacklist']
    catalog = r['catalog']
    stats = r['sampling']
    refill = stats.get('refill')
    update = ''
    if refill:
        hist = refill['post_distribution']
        update = f"""## 训练集补采

训练集从 {refill['before']:,} 张增至 **{r['splits']['train_full']['images']:,} 张**。本次为 {refill['verified_skus']:,} 个已有 SKU 补入 {refill['verified_additions']:,} 张实拍，其中 {refill['origin']['crops']:,} 张来自实拍主表，{refill['origin']['pms']:,} 张来自 PMS 非白底图。验证集、两套测试集、1-shot 配对及训练白名单均保持不变。

有 {refill['newly_full']:,} 个 SKU 补满 8 张，仍有 {refill['post_under8']:,} 个不足 8 张。新增图片均通过 URL 与图像哈希去重，其中 {refill['same_scene']:,} 张和同 SKU 的其他训练图来自相同原图，{refill['url_fallback']:,} 张只能按 URL 识别场景。

| 每个 SKU 的训练图数 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SKU 数 | {' | '.join(f'{hist[str(i)]:,}' for i in range(1,9))} |

已下载上一版的用户只需替换 `{refill['shard']}`、`sku_to_shard_index.parquet`、`sampling_stats.json`、`report.json` 和 `README.md`。旧样本的键和分片内偏移保持不变。

"""
    content = f"""# OmniSKU 跨域检索数据集

共 **{r['unique_skus']:,} 个 SKU**、**{r['total_images']:,} 张图**。WebDataset 分片合计 {r['tar_bytes']/1e9:.3f} GB。各切片内 SKU 去重，目录图、训练和验证之间的 SKU 会重叠。

| 切片 | SKU | 图片 | 分片 | GB | 可识别场景的实拍 | 仅按 URL 隔离的实拍 | 解码抽检 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

{update}## 数据范围

- 输入 PMS 共 {purge['input_skus']:,} 个 SKU，重复条码涉及 {purge['barcode_skus']:,} 个，完全重名涉及 {purge['title_skus']:,} 个，占位符涉及 {purge['placeholder_skus']:,} 个。合并剔除 {purge['total_blacklisted_skus']:,} 个。
- 实拍主表共 {stats['crop_rows']:,} 行，跳过多标签或无效 ID 共 {stats.get('ambiguous_or_invalid_id',0):,} 行。仅拉取划分后抽中的实拍，训练每 SKU 最多 8 张，验证与各测试每 SKU 最多 2 张。样本不足时不重复补齐。
- 最终白底与实拍齐全的 SKU 共 {totals.get('has_both',0):,} 个，仅有实拍的 SKU 共 {totals.get('real_only',0):,} 个。
- 首轮构建中 PMS 下载或解码失败 {catalog['errors']:,} 条，抽中实拍失败 {r['failed_real_urls']:,} 条，去掉重复实拍 {r['duplicate_images']:,} 张，因下载后样本不足移除 {r['dropped_after_download']:,} 个 SKU。见 [失败清单](failed_urls.csv)。

## 训练与评测

1. Stage 1 用 [训练白名单](sorted_train_skus.json) 的 {r['stage1_skus']:,} 个 SKU。目录分片含测试锚点，训练时须按白名单或索引的 `partition=train_full` 过滤。
2. Stage 2 用 [孪生训练子集](stage2_twin_skus.json)，含 {r['stage2_twins']:,} 个孪生 SKU 和 {r['stage2_easy']:,} 个 Easy SKU。子类型由前景长宽比、标题规格和视觉聚簇自动推断。
3. 1-shot 评测用 [配对表](test_1shot.json) 的 {r['test_1shot_skus']:,} 个 SKU。支持图和查询图来自冷启动切片，不额外存储图片。冷启动评测仅以白底图建库。
4. [Parquet 索引](sku_to_shard_index.parquet) 的 shard 字段为相对路径，offset 和 size 以字节为单位，可直接读取 JPEG。

## 验收通过

逐一核对了 tar 成对成员、JPEG 哈希、样本元数据、索引偏移和单 SKU 数量上限。随机抽检 JPEG 为 384 × 384，内容框与缩放几何一致。灰边检测避开 JPEG 压缩影响的交界区域。

训练、未见簇测试与冷启动测试两两没有共同的 SKU 或簇。训练和验证没有共同 URL 或可识别的场景 ID。主表无显式场景列，对无法从文件名恢复原图 ID 的记录，仅验证了 URL 和图像内容去重，无法保证不同 URL 来自不同物理场景。

详见 [验收数据](report.json)、[过滤统计](blacklist_stats.json)、[抽样统计](sampling_stats.json) 和 [主表指纹](inputs.json)。
"""
    (root/'README.md').write_text(content, encoding='utf8')


if __name__ == '__main__':
    root = Path('data/omnisku120k')
    markdown(root, json.loads((root/'report.json').read_text()))
