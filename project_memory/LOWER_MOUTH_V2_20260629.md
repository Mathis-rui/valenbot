# Lower-Mouth V2 Handoff 2026-06-29

## 目标

解决旧 lower inverse 模型依赖 runtime 手写补偿的问题，把下巴张嘴、下唇打开、嘴角/嘴唇细节尽量前移到伪标签生成和 MLP 学习中。

## 执行边界

- 伪数据生成和训练均在 4090：`Slai_Lab_4090`。
- 4090 项目目录：`/home/hailab/yaorui/mapping_training`。
- 4090 Python：`/home/hailab/miniconda3/envs/yaorui_mapping_training/bin/python`。
- Mac 只拉回模型/报告并接入 demo；旧模型没有覆盖。

## 新代码和数据

远端代码：

```text
/home/hailab/yaorui/mapping_training/mapping_model/lower_mouth_v2/
```

远端 v2 伪数据：

```text
/home/hailab/yaorui/mapping_training/dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_v2_mouth_primitives_reports_20260629/
```

本地报告：

```text
mapping_model/lower_mouth_v2/reports/pseudo_lower_v2_mouth_primitives/
```

本地 demo 模型：

```text
demo/models/lower_inverse_v2_mouth_primitives_physical/checkpoint.pt
demo/models/lower_inverse_v2_mouth_primitives_physical/adapter_config.json
```

本地 demo 新入口：

```text
demo/demo_v2.py
demo/mapping_model/lower_mouth_v2/
```

## V2 伪数据策略

输入仍来自 Morpheus raw 52D BS，先过 lower adapter，然后加入少量 input-only mouth semantic hints：

```text
mouthStretchLeft/Right: 0.10
mouthLowerDownLeft: 0.05
mouthUpperUpLeft/Right: 0.04
mouthFrownLeft/Right: 0.025
```

这些 hint 让逆模型能看到 stretch/lowerDownLeft 等细节，但不作为完整 forward reconstruction 强监督。

优化 motor label 时，在原有 forward-model reconstruction loss 外加入 mouth priors：

```text
S19: jawOpen/open_drive -> negative delta，张嘴
S17/S18: lower lip/open_drive -> positive delta，下唇打开
S13/S15: smile/dimple -> 嘴角抬起方向
S14/S16: stretch/dimple -> 嘴角后拉方向
pucker/funnel 高时抑制嘴角误动
```

沿用关键优化参数：

```text
target_gain=0.70
steps=340
lr=0.04
motor_l2=0.003
velocity_weight=0.04
motor_limit=1.0
saturation_l2=0.002
saturation_start=0.95
saturation_run_l2=0.5
mouth_prior_weight=0.32
```

## 伪数据生成结果

只生成当前实机表现更好的 label version：

```text
bs_all_geo_aux_lower_base
```

结果：

```text
clips=651
frames=69959
recon_abs_mean mean=0.02176
recon_abs_p95 mean=0.08497
motor_bound_invalid_ratio mean=0
global motor ge_098_ratio=0.02521
max_run_ge_098=1
corr_jawOpen_S19 mean=-0.64293
corr_lowerLeft_S17 mean=0.75943
corr_lowerRight_S18 mean=0.26351
```

注意：`corr_jawOpen_S19 max=0.222`，说明极少数 clip 中 jawOpen 与 S19 局部相关可能弱或反向；但 p95 仍是 `-0.235`，整体方向正确。后续如果实机仍有局部口型异常，优先检查这些异常 clip 的音频/BS 分布，而不是先改 runtime。

## 训练模型

模型结构：

```text
wide physical MLP
32 -> 256 -> 256 -> 128 -> 9
```

输出物理范围：

```text
S11 [-1, 0]
S12 [0, 1]
S13 [-1, 1]
S14 [-1, 1]
S15 [-1, 1]
S16 [-1, 0]
S17 [0, 1]
S18 [0, 1]
S19 [-1, 0]
```

训练参数：

```text
epochs=600
early stopping patience=90
batch_size=4096
lr=8e-4
weight_decay=1e-4
dropout=0.03
loss=smooth_l1 beta=0.04
frame_weight=mixed_gate
speech_min_weight=0.55
```

通道 loss weights：

```text
S19=3.0
S17=2.0
S18=2.0
S13=1.35
S14=1.25
S15=1.35
S16=1.25
S11/S12=1.0
```

训练结果：

```text
best_epoch=151
test_loss=0.01760
test_mae=0.02909
test_mae_p95=0.11311
pred_bound_invalid_ratio=0
```

关键 test per-channel MAE：

```text
S17=0.01401
S18=0.01999
S19=0.02322
S13=0.03461
S14=0.03212
S15=0.01778
S16=0.02134
```

## Demo 接入

新增入口，不覆盖旧入口：

```bash
/opt/miniconda3/envs/mediapipe/bin/python demo/demo_v2.py --audio-wav demo/sample_audio/news2.wav --dry-run --no-play-audio --device cpu
```

Windows：

```bat
C:\ProgramData\miniconda3\envs\demo\python.exe demo\demo_v2.py --audio-wav demo\sample_audio\news2.wav --serial --port COM5 --device cpu
```

v2 默认关闭旧 runtime 补偿：

```text
jaw_s19_compensation=False
lower_lip_compensation=False
```

调试时才显式打开：

```text
--jaw-s19-compensation
--lower-lip-compensation
```

## 本地验证

使用已有 raw Morpheus BS 跳过 Morpheus 推理验证：

```bash
/opt/miniconda3/envs/mediapipe/bin/python demo/demo_v2.py \
  --audio-wav demo/sample_audio/news2.wav \
  --blendshape-npy demo/outputs/news2_mouth_repair_strong_no_comp/morpheus_bs_raw.npy \
  --name verify_lower_v2_news2_dry \
  --dry-run --no-play-audio --device cpu
```

结果：

```text
rows=451
clipped=0
frozen={}
```

lower v2 输出范围：

```text
S17 range 70..107
S18 range 62..94
S19 range 170..205
```

这说明新模型不靠旧 runtime 补偿也能驱动下巴和下唇大幅度开合。

## 下一步建议

1. 同步 `demo/demo_v2.py`、`demo/mapping_model/lower_mouth_v2/`、`demo/models/lower_inverse_v2_mouth_primitives_physical/` 到 Windows。
2. 用 `news2.wav` 和 `qa.wav` 各做一次实机观察，对比旧 strong runtime 补偿版。
3. 如果 v2 实机嘴型幅度过大，先调 `--motor-output-scale` 或 `--target-gain`，不要先恢复旧补偿。
4. 如果嘴角过强或不自然，优先调 v2 伪数据里的 corner prior 和 semantic hint scale，再重训；不要在 runtime 硬写嘴角规则。
