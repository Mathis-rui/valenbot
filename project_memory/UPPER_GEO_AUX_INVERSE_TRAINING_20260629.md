# Upper Geo-Aux Inverse Training 2026-06-29

本记录用于后续链路整合和上半脸模型继续训练。

## 任务边界

```text
lower 现有版本保持不动。
本轮只训练 upper 的 landmark+bs 版，也就是使用 bs_all_geo_aux/upper/base 正向模型生成伪 motor label。
逆模型输入仍然是 adapter 后的 upper BS delta，不直接输入 landmark。
```

## 维度与通道

```text
forward teacher = mapping_model/new_hw_bs_landmark_hybrid/reports/train_v1/bs_all_geo_aux/upper/base/checkpoint.pt
teacher active_channels = S1,S2,S3,S4,S5,S6,S7,S8,S9,S10
teacher bs_names = 19 upper BS
teacher geo_dim = 21

inverse input_dim = 19
inverse output_dim = 10
inverse motor_channels = S1-S10
```

19 个 upper BS：

```text
browDownLeft, browDownRight, browInnerUp,
browOuterUpLeft, browOuterUpRight,
eyeBlinkLeft, eyeBlinkRight,
eyeLookDownLeft, eyeLookDownRight,
eyeLookInLeft, eyeLookInRight,
eyeLookOutLeft, eyeLookOutRight,
eyeLookUpLeft, eyeLookUpRight,
eyeSquintLeft, eyeSquintRight,
eyeWideLeft, eyeWideRight
```

## 伪数据集

```text
local dataset = dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/
remote host = Slai_Lab_4090
remote root = /home/hailab/yaorui/mapping_training
env = yaorui_mapping_training
device = cuda
size = 48M
clips = 651
frames = 69959
label version = bs_all_geo_aux_upper_base
```

生成脚本：

```text
mapping_model/morpheus_adapter_pseudo_inverse/generate_temporal_pseudo_dataset.py
```

生成参数：

```text
dataset_name = pseudo_upper_temporal_geo_aux_v1
adapter_config = mapping_model/morpheus_adapter_pseudo_inverse/configs/scale_adapter_emotiontalk_v2_detail/upper/adapter_config.json
forward_model = bs_all_geo_aux_upper_base
fps = 30
target_gain = 0.70
energy_threshold_ratio = 0.03
energy_abs_threshold = 1e-4
steps = 300
lr = 0.04
motor_l2 = 0.003
velocity_weight = 0.04
motor_limit = 1.0
saturation_l2 = 0.001
saturation_start = 0.98
saturation_run_l2 = 0.08
feasible_motor_bounds_enforced = true
```

本地审计：

```text
quality report = dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/quality_report.html
bounds audit = dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/bounds_audit_local.html
label semantics = dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/label_semantics.html

files = 651
frames = 69959
values = 699590
invalid_count = 0
invalid_ratio = 0.0
```

伪标签质量指标：

```text
recon_abs_mean.mean = 0.037148
recon_abs_p95.mean = 0.148806
motor_abs_p95.mean = 0.961465
global motor >=0.98 ratio = 0.064711
global max run >=0.98 = 17 frames
```

解释：upper 伪标签有明显贴边，尤其眼/眉相关通道容易到软限位。这不是数据越界，bounds audit 为 0 invalid；但说明 target_gain=0.70 对 upper 偏激进。若实机上半脸过大或生硬，下一版优先尝试 `target_gain=0.55-0.60` 或提高 saturation penalty。

## 训练结果

训练脚本：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/train_mlp_inverse.py
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/run_4090_pseudo_upper_geo_aux_v1.sh
```

训练公共参数：

```text
epochs = 1000
patience = 160
batch_size = 4096
lr = 1e-3
weight_decay = 1e-4
dropout = 0.03
loss = smooth_l1
frame_weight = mixed_gate
speech_min_weight = 0.50
grad_clip = 1.0
bound_penalty = 2.0
```

新增训练约束：

```text
--bound-penalty 2.0
```

作用：对模型预测到 `limits_manual.json` 物理无效方向的输出加惩罚。标签本身已经 0 invalid；这个 penalty 只减少模型输出阶段的小幅无效侧漂移。

base：

```text
checkpoint = mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_upper_geo_aux_v1/bs_all_geo_aux_upper_base/base/checkpoint.pt
report = mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_upper_geo_aux_v1/bs_all_geo_aux_upper_base/base/training_report.html
best_epoch = 357
test_mae = 0.048797
test_mae_p95 = 0.212902
test_pred_invalid_ratio_before_runtime_clamp = 0.091093
test_target_invalid_ratio = 0.0
```

wide：

```text
checkpoint = mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_upper_geo_aux_v1/bs_all_geo_aux_upper_base/wide/checkpoint.pt
report = mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_upper_geo_aux_v1/bs_all_geo_aux_upper_base/wide/training_report.html
best_epoch = 209
test_mae = 0.047387
test_mae_p95 = 0.207644
test_pred_invalid_ratio_before_runtime_clamp = 0.080531
test_target_invalid_ratio = 0.0
```

当前推荐：

```text
优先试 wide。
base 同时保留，作为更稳的小模型对照。
```

## Runtime 注意

1. upper runtime 必须像 lower runtime 一样启用 physical feasible clamp。MLP `tanh` 只保证 `[-1,1]`，不保证单向通道不会输出极小幅无效方向。
2. 本轮模型 raw prediction 仍有约 8-9% 的无效方向输出，主要是接近 0 的小漂移；feasible clamp 后 smoke invalid=0。
3. 加载 checkpoint 时必须按 `checkpoint["run_config"]["dropout"]` 构建 MLP。训练时 dropout=0.03；eval 模式下 Dropout 不随机生效，但模型层编号需要一致。
4. S7/S8 在 `limits_manual.json` 里仍是 `calibrated=false`。本轮按用户要求训练完整 S1-S10；若右眼球硬件实际不可用，后续应训练/接入 drop S7,S8 的 upper 版本。
5. upper 伪标签贴边较多，实机若过激，下一版不要先改 runtime scale，优先重新生成 upper pseudo dataset 调 `target_gain` / saturation penalty。

## 本地验证

```text
py_compile passed on local and 4090.
local smoke generation passed: 19 -> 10.
local bounds audit passed: invalid_count=0.
local checkpoint load/inference passed with dropout=0.03.
sample inference shape = (16, 10)
sample inference after feasible clamp invalid_ratio = 0.0
```
