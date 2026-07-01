# Mouth Model Optimization - 2026-06-29

## 目标

优化 lower/mouth inverse MLP，使嘴巴开合主要由模型本体输出，而不是依赖 runtime 的 `jaw_s19_compensation` / `lower_lip_open_compensation`。

## 问题定位

旧模型：

```text
checkpoint = mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide/checkpoint.pt
```

在 `news2.wav` 上的诊断：

```text
jawOpen target -> raw MLP S19 corr = -0.086
raw S19 p50/p95/max = -0.020 / -0.001 / 0.007
```

结论：

```text
旧模型本体基本没有学会 jawOpen -> S19 张嘴。
之前能张嘴主要靠 runtime 手写 jawOpen -> S19 负向补偿。
```

伪标签分析：

```text
dataset = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bs_all_geo_aux_lower_base
jawOpen -> pseudo label S19 corr = -0.048
jawOpen -> pseudo label S17 corr = -0.170
jawOpen -> pseudo label S18 corr = -0.141
```

所以这不是训练轮数问题，而是伪标签监督信号问题。

## 训练改动

训练脚本新增：

```text
--mouth-label-repair jaw_lip_open
--mouth-repair-jaw-open-ref
--mouth-repair-s19-gain
--mouth-repair-s17-gain
--mouth-repair-s18-gain
--mouth-repair-mix
--channel-loss-weights
```

语义：

```text
jawOpen target 增大 -> S19 motor delta 减小
jawOpen target 增大 -> S17/S18 motor delta 增大
```

这一步把 runtime 里已经验证有效的 jaw/lip 规则前移到训练标签，让 MLP 学会它。

## 当前候选模型

推荐候选：

```text
mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide_mouth_repair_strong/checkpoint.pt
```

训练产物：

```text
mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide_mouth_repair_strong/training_artifacts/
```

训练参数：

```bash
/opt/miniconda3/envs/mediapipe/bin/python mapping_model/lower_mapping/training/train_mlp_inverse.py \
  --dataset-dir dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bs_all_geo_aux_lower_base \
  --out-dir mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide_mouth_repair_strong/training_artifacts \
  --arch wide \
  --epochs 500 \
  --patience 80 \
  --batch-size 4096 \
  --device cpu \
  --mouth-label-repair jaw_lip_open \
  --mouth-repair-s19-gain 2.00 \
  --mouth-repair-s17-gain 1.05 \
  --mouth-repair-s18-gain 1.15 \
  --channel-loss-weights S19=3.0,S17=2.0,S18=2.0 \
  --bound-penalty 0.5
```

训练结果：

```text
best_epoch = 296
test_loss = 0.020714
test_mae = 0.029043
test_mae_p95 = 0.106322
```

## news2 对比

旧模型 + runtime 补偿：

```text
S17 range = 70..108
S18 range = 62..95
S19 range = 170..205
jawOpen target -> raw MLP S19 corr = -0.086
```

strong 新模型，无 runtime jaw/lip 补偿：

```text
S17 range = 70..107
S18 range = 62..95
S19 range = 170..205
jawOpen target -> raw MLP S19 corr = -0.953
jawOpen target -> smoothed S19 corr = -0.954
jawOpen target -> smoothed S17 corr = 0.740
jawOpen target -> smoothed S18 corr = 0.990
```

结论：

```text
strong 新模型已经把嘴巴开合学进模型本体。
实机测试时建议先关闭 runtime jaw/lip 补偿，避免重复放大。
```

## 验证命令

诊断：

```bash
/opt/miniconda3/envs/mediapipe/bin/python mapping_model/lower_mapping/diagnose_mouth_runtime.py \
  --blendshape-npy demo/outputs/timing_full_news2/morpheus_bs_raw.npy \
  --audio-wav demo/sample_audio/news2.wav \
  --checkpoint mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide_mouth_repair_strong/checkpoint.pt \
  --no-jaw-s19-compensation \
  --no-lower-lip-compensation \
  --out-json mapping_model/lower_mapping/reports/news2_mouth_runtime_diagnosis_mouth_repair_strong_no_comp.json \
  --device cpu
```

生成 demo CSV：

```bash
/opt/miniconda3/envs/mediapipe/bin/python demo/demo.py \
  --audio-wav demo/sample_audio/news2.wav \
  --checkpoint mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide_mouth_repair_strong/checkpoint.pt \
  --no-jaw-s19-compensation \
  --no-lower-lip-compensation \
  --generate-only \
  --device cpu
```

dry-run：

```bash
/opt/miniconda3/envs/mediapipe/bin/python demo/demo.py \
  --audio-wav demo/sample_audio/news2.wav \
  --checkpoint mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide_mouth_repair_strong/checkpoint.pt \
  --no-jaw-s19-compensation \
  --no-lower-lip-compensation \
  --dry-run \
  --no-play-audio \
  --device cpu
```

## 注意

当前尚未覆盖 demo 默认权重：

```text
demo/models/lower_inverse/checkpoint.pt
```

原因是需要先做一次实机确认。确认 strong 新模型效果更好后，再把 demo 默认 checkpoint 替换为 strong，并把 runtime jaw/lip 补偿默认关闭。
