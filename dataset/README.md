# Dataset 目录说明

这里集中保存训练和数据分析相关内容。采集源码在 `dataset_capture/`，demo 运行输出在 `demo/outputs/` 或 `run_archive/demo_outputs_*`，不要放进这里。

## 总览

```text
dataset/
├── robot_real_capture_trainset_new_hw_s15_neutral109_20260627/
│   └── 真实机器人采集后整理出的训练集；新硬件，S15 neutral=109，2026-06-27
├── robot_real_capture_quality_reports_new_hw_20260627/
│   └── 对应真实采集 run 的质量报告、anchor 漂移、对齐检查图
├── morpheus_audio_to_raw_blendshape_targets/
│   └── 音频经过 Morpheus 后得到的原始 BS target，用于尺度分析和伪数据生成
├── pseudo_motor_sequence_trainsets/
│   └── 用 Morpheus BS target + 正向模型/优化器生成的伪电机时序训练集
├── source_audio_chinese_public_mscene_samples/
│   └── MSceneSpeech 中文公开音频样本，作为外部语音来源
└── demo_audio_and_morpheus_bs_cache/
    └── demo/排查用音频和对应 Morpheus BS 缓存；不是 demo 输出
```

## 真实采集训练集

路径：

```text
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/
```

含义：

- 来源：Windows 实机采集后整理。
- 硬件：2026-06-26 后的新硬件。
- 关键条件：S15 neutral 已修正为 `109`。
- 用途：训练/审计机器人电机到 MediaPipe BS/几何响应。
- 不包含 raw 图片目录，只保留训练用 `dataset.npz`、`dataset.csv`、`manifest.json` 和精简诊断。

主要下半脸数据：

- `mouth_no_jaw_600`
- `jaw_634`
- `lower_1000`
- `baseline_scan_800`

保留但当前不作为 demo 主线的上半脸数据：

- `brows_600`
- `eyelids_600`
- `eyeballs_600`
- `upper_600`

## 真实采集质量报告

路径：

```text
dataset/robot_real_capture_quality_reports_new_hw_20260627/
```

含义：

- 来源：从 `dataset_capture/diagnostics/` 移出的历史诊断 run。
- 用途：回溯真实采集质量，不直接作为训练输入。
- 内容：alignment contact sheet、anchor drift summary、post-capture analysis、部分诊断 npz。

里面保留原始 run 名：

- `new_hw_full_20260627_01`
- `new_hw_jaw_lower_upper_20260627_04`

## Morpheus 原始 BS Target

路径：

```text
dataset/morpheus_audio_to_raw_blendshape_targets/
```

含义：

- 来源：音频经过 Morpheus 推理得到的 raw blendshape 序列。
- 用途：分析音频 BS 动态范围、中性段、情绪分布，并作为伪电机数据生成的 target。

子目录：

- `emotiontalk_selected_640clips_scale_stats_v1/`：EmotionTalk 筛选出的 640 条音频、Morpheus BS 和尺度统计。
- `local_test_source_audio/`：本地测试音频，例如 angry/happy/ted 等。
- `local_test_morpheus_bs_raw/`：本地测试音频对应的 Morpheus raw BS。
- `morpheus_bs_stats_v1/`：Morpheus raw BS 统计报告。
- `silence_audio_morpheus_bs_probe/`：静音段探针，用于判断静音时 Morpheus 输出。

## 伪电机时序训练集

路径：

```text
dataset/pseudo_motor_sequence_trainsets/
```

含义：

- 来源：Morpheus BS target 经过 adapter/正向模型/优化器生成。
- 用途：训练 inverse MLP/后续 TCN，把音频 BS 序列映射成 S11-S19 电机序列。

当前子目录：

- `lower_inverse_pseudo_trainset_v1_20260628/`：第一版 lower inverse 伪电机训练集，包含 `bs_all_lower_base` 和 `bs_all_geo_aux_lower_base` 两套 label。
- `lower_inverse_pseudo_v2_mouth_primitives_reports_20260629/`：第二版 mouth-primitives 方案的伪数据生成和训练报告；当前本地只保留 reports。

## 中文公开音频

路径：

```text
dataset/source_audio_chinese_public_mscene_samples/
```

含义：

- 来源：MSceneSpeech public samples。
- 用途：为 Morpheus 生成更多中文语音 BS target，后续用于尺度分析和伪训练数据。

## Demo 音频 BS 缓存

路径：

```text
dataset/demo_audio_and_morpheus_bs_cache/
```

含义：

- 来源：demo/实机排查阶段使用过的中文音频及 Morpheus BS。
- 用途：复现实机对比、跳过 Morpheus 推理直接跑 mapping。
- 注意：这是“可复现缓存”，不是 demo 输出目录。

## 当前读取建议

模型训练/审计优先读取：

```text
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/mouth_no_jaw_600/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/jaw_634/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/lower_1000/
dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/
dataset/morpheus_audio_to_raw_blendshape_targets/
```

真实采集任务目录的 `dataset.npz` 已内嵌逐样本权重：

- `quality_weight`
- `train_mask`
- `source_run`
- `source_sample_index`

训练 loader 应优先读取 `dataset.npz` 内的 `quality_weight/train_mask`。验证方式：训练前打印每个任务的 `quality_weight min/mean/max`；`jaw_634` 的最小值应约为 `0.9001`。
