# Mapping Model

这个目录现在只保留模型侧可维护代码，不再混放训练输出、诊断输出和旧模型权重。

当前状态：

```text
mapping_model/
└── lower_mapping/     # lower face / mouth inverse mapping 的开发与训练代码
```

正式 demo 链路不从这里直接读取权重。当前可运行 demo 已封装在：

```text
demo/
demo/models/lower_inverse_v3/
```

历史模型权重放在：

```text
model_archive/
```

历史训练/伪数据报告放在：

```text
dataset/pseudo_motor_sequence_trainsets/
```

历史 runtime 诊断 JSON 放在：

```text
model_archive/lower_mapping_runtime_diagnostics_20260701/
```

已放弃的 upper/all mapping 不再保留在这个目录中。上半脸当前走手写微表情策略，不走 mapping 模型。
