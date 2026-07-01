# Codebase Cleanup 2026-07-01

本次整理目标：先固定 `dataset_capture/` 和 `mapping_model/` 的目录职责，减少临时输出和历史报告对后续协作的干扰。

## Dataset Capture

`dataset_capture/` 现在定位为采集源码目录：

- 保留采集脚本、配置、限位、Windows 使用说明和空输出占位。
- `dataset_capture/runs/` 只作为新采集输出目录。
- `dataset_capture/diagnostics/` 只作为新诊断输出目录。
- 已删除旧 `iter/` CSV replay 采集脚本；它不属于当前主采集链路。
- Python 缓存已清理。

历史诊断输出已移到：

```text
dataset/robot_real_capture_quality_reports_new_hw_20260627/
```

## Mapping Model

`mapping_model/` 现在定位为模型开发源码目录：

- 保留 `lower_mapping/` 的 lower/audio-mouth inverse mapping 开发代码。
- 移除旧 runtime 诊断 JSON。
- 移除只包含报告的 `lower_mouth_v2/` 目录。

历史伪数据生成/训练报告已移到：

```text
dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_v2_mouth_primitives_reports_20260629/reports/
```

历史 lower runtime 诊断 JSON 已移到：

```text
model_archive/lower_mapping_runtime_diagnostics_20260701/
```

正式 demo 使用的第三版 lower 模型仍在：

```text
demo/models/lower_inverse_v3/
```

## Git 注意

新增根目录 `.gitignore`，先忽略：

- Python 缓存。
- `demo/outputs/`。
- `dataset_capture/runs/`。
- `dataset_capture/diagnostics/`。
- `run_archive/` 的本地历史输出。

数据集、模型权重和 Morpheus 依赖是否进入协作仓库，后续封 git 前需要单独决定。
