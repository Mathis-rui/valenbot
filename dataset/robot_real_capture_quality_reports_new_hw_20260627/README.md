# Dataset Capture Diagnostics Archive

2026-07-01 从 `dataset_capture/diagnostics/` 移出的历史采集诊断输出。

包含：

```text
new_hw_full_20260627_01/
new_hw_jaw_lower_upper_20260627_04/
```

这些目录保留用于追溯新硬件初期采集和 post-capture 分析，不再放在采集源码目录中。后续采集产生的新诊断默认仍写入 `dataset_capture/diagnostics/`，但该目录作为临时输出目录，不应提交到 git。
