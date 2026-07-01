# Demo Final Structure - 2026-06-30

本次整理目标：

```text
demo/ 只保留最终可运行链路和第三版 lower-mouth 逆向模型
旧的第一版 demo 模型、strong 模型、中间模型全部移到 demo 外
历史调试输出移到 demo 外
```

## 当前正式入口

```text
demo/demo.py
```

`demo/demo.py` 现在只是薄包装，实际调用：

```text
demo/demo_v2.py
```

这样后续继续运行 `demo/demo.py` 就会默认跑第三版模型，不会误跑最开始的旧 lower 模型。

## 当前 demo 模型

```text
demo/models/lower_inverse_v3/checkpoint.pt
demo/models/lower_inverse_v3/adapter_config.json
demo/models/morpheus/model.pth
```

`demo/mapping_model/lower_mouth_v2/runtime.py` 的默认路径已经改为：

```text
DEFAULT_CHECKPOINT = demo/models/lower_inverse_v3/checkpoint.pt
DEFAULT_ADAPTER_CONFIG = demo/models/lower_inverse_v3/adapter_config.json
```

## 当前默认参数

已经固化在 `demo/demo_v2.py`：

```text
mouth_open_floor       = 0.40
mouth_open_gamma       = 0.85
mouth_open_knee        = 0.78
mouth_open_high_ratio  = 0.82
mouth_open_cap         = 0.92
lower_lip_sync         = 0.88

mouth_corner_shaping       = enabled
mouth_corner_threshold     = 0.12
mouth_corner_stretch_gain  = 0.72
mouth_corner_gamma         = 0.58
```

嘴角增强使用 `mouthStretch / mouthDimple / mouthSmile` 经过 adapter 归一化后的综合嘴角驱动，并按超阈值量连续放大：

```text
boost = ((drive - threshold) / (1 - threshold)) ^ gamma * gain
```

## 归档位置

旧模型：

```text
model_archive/lower_inverse_legacy_20260630/v1_original_demo/
model_archive/lower_inverse_legacy_20260630/v1_original_training/
model_archive/lower_inverse_legacy_20260630/intermediate_mouth_repair/
model_archive/lower_inverse_legacy_20260630/v2_strong/
```

旧入口：

```text
run_archive/legacy_demo_entrypoints_20260630/demo_v1_original.py
```

历史输出：

```text
run_archive/demo_outputs_20260630/
```

## 验证

本地验证命令：

```bash
/opt/miniconda3/envs/mediapipe/bin/python demo/demo.py \
  --audio-wav demo/sample_audio/news2.wav \
  --blendshape-npy run_archive/demo_outputs_20260630/verify_lower_v2_news2_skip_morpheus/morpheus_bs_raw.npy \
  --name verify_clean_final_demo_20260630 \
  --generate-only \
  --device cpu
```

结果：

```text
rows=451 clipped=0 frozen={}
```

验证输出已归档到：

```text
run_archive/demo_outputs_20260630/verify_clean_final_demo_20260630/
```
