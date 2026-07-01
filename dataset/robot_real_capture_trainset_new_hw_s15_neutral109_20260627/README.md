# Prepared Dataset

本目录为整理后的训练数据，不包含 raw run 的 `samples/preview/fresh/original/pairs` 图片目录。

## 处理规则

- 第一次 lower run 已整体排除。
- 第一次 jaw run 仅保留 `quality_weight >= 0.9` 的主体 scan 样本。
- 所有导出数据均排除 `anchor` 和 `anchor_transition`。
- 所有导出数据均使用 `sample_quality.npz` 的 `train_mask`。
- 每个任务目录下包含 `dataset.npz`、`dataset.csv`、`manifest.json` 和精简诊断文件。

## 样本统计

- `baseline_scan_800`
- `mouth_no_jaw_600`
- `jaw_634`
- `lower_1000`
- `brows_600`
- `eyelids_600`
- `eyeballs_600`
- `upper_600`

## 来源说明

- `jaw_634` = 第一次 jaw 保留 334 条高权重样本 + 第二次 jaw 300 条样本。
- `lower_1000` 只来自第二次 lower；第一次 lower 没有进入本整理包。
- 具体来源 run、过滤数量、诊断文件路径以各子目录的 `manifest.json` 为准。

## 模型读取建议

优先审计并训练：

- `mouth_no_jaw_600`
- `jaw_634`
- `lower_1000`

上半脸相关数据先作为备选或后续补充：

- `brows_600`
- `eyelids_600`
- `eyeballs_600`
- `upper_600`

训练前仍需完成 baseline/delta 选择、几何特征审计、通道覆盖检查和 feature weight 配置。

## 权重读取

每个任务目录的 `dataset.npz` 已经内嵌逐样本权重和追溯字段：

- `quality_weight`
- `train_mask`
- `source_run`
- `source_sample_index`

模型 loader 应优先读取 `dataset.npz` 内的 `quality_weight/train_mask`。`diagnostics/` 下的 `sample_quality.npz` 用于回溯和审计，不要依赖它作为当前整理包的唯一权重来源。

训练前必须打印每个任务的 `quality_weight min/mean/max`。其中 `jaw_634` 的最小值应约为 `0.9001`；如果全部变成 1，说明 loader 没有正确读取内嵌权重。
