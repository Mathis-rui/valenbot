# Chain Integration Handoff: Pseudo Lower MLP

更新时间：2026-06-28

这份文档给下一个负责链路整合的 agent 使用。目标是把 Morpheus audio -> BS -> adapter -> MLP inverse -> lower motor command 接起来。

## 当前结论

已经完成：

```text
1. Morpheus raw BS 数据整理
2. lower scale adapter
3. lower pseudo temporal dataset
4. lower MLP inverse 建模
5. 4090 bounded pseudo label 重训
6. 训练结果拉回本地
7. Morpheus runtime 默认接入 no sign-invert / no S19 special compensation 链路
```

当前推荐模型：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_lower_v1/bs_all_geo_aux_lower_base/wide/checkpoint.pt
```

推荐备用模型：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_lower_v1/bs_all_geo_aux_lower_base/base/checkpoint.pt
```

优先接 `geo_aux/wide`；如果实机出现抖动、过拟合感、动作太锐，再试 `geo_aux/base`。

## 数据集

正式 lower 时序伪逆向数据集：

```text
dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/
```

目录结构：

```text
pseudo_lower_v1/
  manifest_all.jsonl
  summary.json
  quality_report.html
  bs_all_lower_base/
    manifest.jsonl
    summary.json
    clips/*.npz
    optimization_curves/*.json
  bs_all_geo_aux_lower_base/
    manifest.jsonl
    summary.json
    clips/*.npz
    optimization_curves/*.json
```

规模：

```text
source clips = 651
samples = 1302
per teacher = 651 clips / 69959 frames
```

每个 npz 关键字段：

```text
model_input_bs_delta [T, 32]  # MLP 输入
label_motor_delta    [T, 9]   # MLP 标签，S11-S19
morpheus_bs_raw      [T, 52]  # 原始 Morpheus BS
speech_gate          [T]
commands             [T, 21]
```

两个 teacher label 不要默认混训。

## Adapter

当前 lower adapter：

```text
mapping_model/morpheus_adapter_pseudo_inverse/configs/scale_adapter_emotiontalk_v2_detail/lower/adapter_config.json
```

核心策略：

```text
Morpheus neutral = raw 0
robot neutral = delta 0
lower deadzone = Morpheus positive p05, min 0.005
high = Morpheus positive p99
weak_robot = very low weight remap, max 0.02 per source
silence/no-speech = audio-energy gate
```

注意：纯静音 Morpheus 仍可能输出明显 BS，所以 runtime 不能只靠 deadzone，必须接 audio-energy gate 或等价 VAD。

## MLP 逆向模型

代码目录：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/
```

模型结构：

```text
base: 32 -> 128 -> 128 -> 64 -> 9, tanh
wide: 32 -> 256 -> 256 -> 128 -> 9, tanh
```

输入：

```text
model_input_bs_delta [T, 32]
```

输出：

```text
label_motor_delta [T, 9], motor_channels = S11,S12,S13,S14,S15,S16,S17,S18,S19
```

如果 runtime 不希望驱动 S19，可以训练或接 8 维版本：

```bash
--drop-motor-channels S19
```

但这次 4090 正式训练的推荐 checkpoint 是 9 维 S11-S19。

## 4090 训练结果

远端：

```text
host = Slai_Lab_4090
remote = /home/hailab/yaorui/mapping_training/
env = yaorui_mapping_training
gpu = NVIDIA GeForce RTX 4090 24GB
torch = 2.12.1+cu130
```

本地结果：

```text
mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_lower_v1/
```

总览：

```text
comparison_report.html
comparison_summary.json
```

结果排序：

```text
1. bs_all_geo_aux_lower_base / wide
   best_epoch = 235
   val_mae = 0.03038
   test_mae = 0.03009
   test_mae_p95 = 0.10811
   raw_pred_invalid_side_ratio = 17.10%

2. bs_all_geo_aux_lower_base / base
   best_epoch = 585
   val_mae = 0.03035
   test_mae = 0.03040
   test_mae_p95 = 0.10911
   raw_pred_invalid_side_ratio = 18.90%

3. bs_all_lower_base / wide
   best_epoch = 196
   val_mae = 0.03441
   test_mae = 0.03034
   test_mae_p95 = 0.11682
   raw_pred_invalid_side_ratio = 19.91%

4. bs_all_lower_base / base
   best_epoch = 426
   val_mae = 0.03486
   test_mae = 0.03108
   test_mae_p95 = 0.11775
   raw_pred_invalid_side_ratio = 12.60%
```

判断：

```text
geo_aux teacher 明显优于 bs_all teacher。
wide 比 base 稍好，但差距不大。
当前优先接 geo_aux/wide；实机不稳时用 geo_aux/base 对照。
bounded pseudo dataset 标签审计 invalid_count=0；raw MLP 仍有小幅无效侧噪声，runtime 只做 feasible clamp，不做 sign-invert。
```

## 链路整合建议

整合顺序：

```text
1. Morpheus 生成 raw BS [T, 52]
2. 禁止随机 blink / 微表情 / 平滑后处理进入 adapter 输入
3. lower adapter: raw BS -> robot lower BS delta [T, 32]
4. MLP checkpoint: lower BS delta -> motor delta [T, 9]
5. 回填到 S11-S19
6. 根据当前硬件策略决定 S19 是否实际发送
7. 后处理：音频 gate、少量 motor smoothing、安全限幅、转 command
8. 实机播放验证
```

需要注意：

```text
1. checkpoint 输出是 normalized motor delta，范围 [-1, 1]，不是 uint8 command。
2. 需要用 checkpoint 里的 standardizer 对输入 BS delta 标准化。
3. checkpoint 里保存了 bs_names 和 motor_channels，runtime 必须严格按这个顺序。
4. 训练时使用的 input 是 adapter 后的 robot reachable BS delta，不是 Morpheus raw 52D。
5. 不要把 blink/微表情策略写进 MLP 输入侧；那些策略应在 motor timeline 后处理阶段处理。
6. MLP 是 frame-wise，不建模上下文；若嘴型时序仍不清晰，下一步再做 TCN。
7. 默认 runtime 不做 sign-invert，不做 S19 jawOpen 手工补偿；只做物理可行 motor_delta clamp。
8. no_special 验证下 S19 仍偏弱：happy 200..205, ted1 194..205, angry1 203..205。后续要增强张嘴，应改伪标签权重或模型输出约束，不要把 sign-invert 打回来。
```

## Runtime 已完成部分

当前已新增 runtime：

```text
mapping_model/morpheus_adapter_pseudo_inverse/runtime_lower_inverse.py
```

运行说明：

```text
mapping_model/morpheus_adapter_pseudo_inverse/RUNTIME_INTEGRATION.md
```

speech 模块交接：

```text
audio_wav + Morpheus raw BS
raw BS 支持 .npy，也支持 .npz
.npz 推荐 key = morpheus_bs_raw
不要传机器人 MediaPipe blendshape
```

默认链路：

```text
Morpheus raw BS [T,52]
-> lower adapter
-> geo_aux/wide MLP
-> S11-S19 motor delta
-> S1-S21 command timeline
```

默认参数：

```text
input_fps = 30
output_fps = 50
output_fps cap = 50
target_gain = 0.70
motor_smooth_sec = 0.08
post_smooth_sec = 0.04
max_step_delta = 6
prepend_neutral_sec = 0.50
append_neutral_sec = 0.45
hardware audio_offset = 0.50
limit_direction_correction = false
primary_negative_direction_correction = false
jaw_s19_compensation = false by default
feasible_motor_clamp = true
```

本地已校验样例：

```text
happy_bounded_geo_aux_wide_no_special:
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_bounded_geo_aux_wide_no_special/commands_timeline_geo_aux_wide.csv
  rows = 246
  transition_rows = 4
  clipped_rows = 0
  frozen_changed = {}
  limit_direction_correction = false
  jaw_s19_compensation = false
  S19 range = 200..205

ted1_bounded_geo_aux_wide_no_special:
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/ted1_bounded_geo_aux_wide_no_special/commands_timeline_geo_aux_wide.csv
  rows = 1136
  transition_rows = 17
  clipped_rows = 0
  frozen_changed = {}
  limit_direction_correction = false
  jaw_s19_compensation = false
  S19 range = 194..205

angry1_bounded_geo_aux_wide_no_special:
  csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/angry1_bounded_geo_aux_wide_no_special/commands_timeline_geo_aux_wide.csv
  rows = 238
  transition_rows = 6
  clipped_rows = 0
  frozen_changed = {}
  limit_direction_correction = false
  jaw_s19_compensation = false
  S19 range = 203..205
```

实机优先级：

```text
1. 先发 happy_bounded_geo_aux_wide_no_special。
2. 如果 wide 有抖动或过拟合感，再生成并发 happy_bounded_geo_aux_base_no_special。
3. 如果两个都偏锐，先调 runtime 平滑或 motor_output_scale，不直接重训。
4. ted1_bounded_geo_aux_wide_no_special 作为长样例，只在短样例确认安全后发送。
```

当前阻塞：

```text
本地链路已完成；Windows 实机发送前需要同步 CSV/summary 到 slai_lab_workcomputer。
上一次 scp 被审批层中断；必须等用户明确同意后再复制并执行真实串口发送。
2026-06-28 已同步 no_special 新模型链路和 happy_bounded_geo_aux_wide_no_special CSV 到 Windows，并完成一次 COM5 真实输出。
Windows 端硬件限位为新硬件配置：S15 neutral=109，S19 neutral=205，S20/S21 frozen。
```

更新：2026-06-28 已完成一次实机发送：

```text
以下是历史发送记录，不代表当前 no_special 重训模型已同步并发送。
sample = happy_geo_aux_wide_50fps
csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_geo_aux_wide_50fps/commands_timeline_geo_aux_wide.csv
rows = 248
transition_rows = 6
clipped_rows = 0
frozen_changed = {}
audio_offset = 0.5
port = COM5
final_neutral = sent
```

注意：

```text
COM4 不存在。
当前 Windows 端 USB 串口是 COM5，VID:PID=CAFE:4011。
后续实机发送默认使用 COM5。
```

更新：2026-06-28 已完成 no_special bounded geo_aux/wide 远端输出：

```text
sample = happy_bounded_geo_aux_wide_no_special
csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_bounded_geo_aux_wide_no_special/commands_timeline_geo_aux_wide.csv
rows = 246
transition_rows = 4
clipped_rows = 0
frozen_changed = {}
audio_offset = 0.5
audio_start_row = 28/246
port = COM5
final_neutral = sent
sign-invert = false
jaw_s19_compensation = false
```

更新：2026-06-28 已完成 S19 手写补偿版远端输出：

```text
sample = happy_bounded_geo_aux_wide_s19_comp
csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/happy_bounded_geo_aux_wide_s19_comp/commands_timeline_geo_aux_wide.csv
rows = 248
transition_rows = 6
clipped_rows = 0
frozen_changed = {}
audio_offset = 0.5
audio_start_row = 28/248
port = COM5
final_neutral = sent
sign-invert = false
jaw_s19_compensation = true
S19 local command range = 171..205
```

更新：2026-06-28 已完成中文音频 S19 手写补偿版远端输出：

```text
sample = chinese_qa2_long_bounded_geo_aux_wide_s19_comp
audio = dataset/demo_audio_and_morpheus_bs_cache/chinese_qa2_long.wav
csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/chinese_qa2_long_bounded_geo_aux_wide_s19_comp/commands_timeline_geo_aux_wide.csv
audio_duration_sec = 11.810
rows = 654
transition_rows = 15
clipped_rows = 0
frozen_changed = {}
audio_offset = 0.5
audio_start_row = 31/654
port = COM5
final_neutral = sent
sign-invert = false
jaw_s19_compensation = true
S19 local command range = 188..205
```

更新：2026-06-28 已完成中文音频 S19 手写补偿 gain=2 远端输出：

```text
sample = chinese_qa2_long_bounded_geo_aux_wide_s19_comp_gain2
audio = dataset/demo_audio_and_morpheus_bs_cache/chinese_qa2_long.wav
csv = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_lower_inverse/chinese_qa2_long_bounded_geo_aux_wide_s19_comp_gain2/commands_timeline_geo_aux_wide.csv
audio_duration_sec = 11.810
rows = 654
transition_rows = 15
clipped_rows = 0
frozen_changed = {}
audio_offset = 0.5
audio_start_row = 31/654
port = COM5
final_neutral = sent
sign-invert = false
jaw_s19_compensation = true
jaw_s19_gain = 2.0
S19 local command range = 175..205
```

历史更新：2026-06-28 曾用 S19 jawOpen 手工补偿排查电机方向：

```text
问题：
  S19 jawOpen 物理张嘴方向是负向：205 -> 170。
  旧 geo_aux MLP 原始 S19 delta 多为正数，正 delta 会被夹到 205，导致实机嘴巴不张。

当时新增的调试参数：
  --jaw-s19-compensation
  --limit-direction-correction = false
  --primary-negative-direction-correction = false

motor_delta 统一定义：
  + = command 大于 neutral，往 soft_max 方向走
  - = command 小于 neutral，往 soft_min 方向走

当前 bounded 重训后默认规则：
  1. S11-S19 都保留 MLP 原始物理 motor_delta，不做符号反转。
  2. --jaw-s19-compensation 默认关闭，只作为可选诊断 fallback。
  3. sign-invert 版本已废弃，不再作为默认实机版本。
  4. 默认只启用 feasible_motor_clamp，夹掉单边通道接近 0 的无效侧噪声。

旧调试样例，仅作历史参考：
  sample = happy_geo_aux_wide_physical_s19jaw_fix
  status = ok
  rows = 252
  transition_rows = 10
  clipped_rows = 0
  frozen_changed = {}
  S19 range = 172..205
  limit_direction_correction = false

  sample = chinese_qa2_long_physical_s19jaw_fix
  status = ok
  rows = 663
  transition_rows = 24
  clipped_rows = 0
  frozen_changed = {}
  S19 range = 196..205
  limit_direction_correction = false
```

## 推荐下一步

```text
1. 不要把 S19 偏弱继续当成串口、音频 offset 或播放脚本问题排查。
2. 当前 pseudo label 已修正并完成重训；若还要增强张嘴，优先调伪标签生成权重/S19 监督，而不是恢复 sign-invert。
3. 若继续发短样例，默认端口用 COM5。
```

## 重要更新：sign-invert 为什么更好看（2026-06-28）

用户反馈：`physical_s19jaw_fix` 实机效果不如之前 `sign_invert_fix`。

已定位：

```text
根因不是 physical motor_delta 定义错误。
根因是 pseudo label 生成阶段没有按 limits_manual 约束每个电机的物理可行方向。

当前 lower 电机实际可行动作范围：
  S11 [-1, 0]
  S12 [0, 1]
  S13 [-1, 1]
  S14 [-1, 1]
  S15 [-1, 1]
  S16 [-1, 0]
  S17 [0, 1]
  S18 [0, 1]
  S19 [-1, 0]

当前 geo_aux/wide inverse MLP 会在这些单边通道上大量输出无效方向。
这些无效方向被转成真实 command 时会夹回 neutral，所以 physical runtime 看起来弱/不动。
```

关键证据：

```text
raw MLP output invalid-side ratio:

happy:
  S11 32.5%, S12 53.8%, S16 72.6%, S17 53.8%, S18 93.2%, S19 98.3%

chinese_qa2_long:
  S11 75.5%, S12 23.1%, S16 53.8%, S17 36.3%, S18 32.1%, S19 95.8%

ted1:
  S11 63.1%, S12 9.0%, S16 52.4%, S17 16.2%, S18 62.2%, S19 77.0%
```

完整诊断文件：

```text
mapping_model/morpheus_adapter_pseudo_inverse/DIRECTION_DIAGNOSIS_20260628.md
```

工程结论：

```text
sign-invert 看起来更好，是因为它偶然把部分无效侧输出翻到了可动物理侧。
这只是当前坏标签模型的临时视觉补偿，不是正确模型方案。

正确修法：
  1. pseudo label 优化时对每个 motor 加物理可行 delta bounds。
  2. 重新生成 pseudo dataset。
  3. 重训 inverse MLP。
  4. runtime 增加 invalid-side audit/clamp，作为防线。

短期演示可做 one-sided fold fallback：
  S11/S16/S19 -> -abs(raw)
  S12/S17/S18 -> +abs(raw)
  S13/S14/S15 保持双向
但这不应作为最终方案。
```

## 已完成：Bounded Pseudo Lower Labels（2026-06-28）

本轮已经在 4090 上重新生成 lower pseudo labels，并拉回本地覆盖正式路径。

```text
local dataset = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/
remote host = Slai_Lab_4090
remote root = /home/hailab/yaorui/mapping_training
remote old backup = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628_unbounded_backup_20260628
env = yaorui_mapping_training
device = cuda
```

修正内容：

```text
旧 pseudo label 生成把所有 lower motor 都当 [-1, 1] 双向可动。
新生成逻辑按 limits_manual.json 对每个 motor_delta 做物理可行区间投影：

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

新增/修改脚本：

```text
mapping_model/morpheus_adapter_pseudo_inverse/generate_pseudo_micro_dataset.py
mapping_model/morpheus_adapter_pseudo_inverse/generate_temporal_pseudo_dataset.py
mapping_model/morpheus_adapter_pseudo_inverse/audit_pseudo_motor_bounds.py
mapping_model/morpheus_adapter_pseudo_inverse/diagnose_pseudo_label_semantics.py
```

正式生成参数：

```text
dataset_name = pseudo_lower_temporal_v1_bounded
source_clips = 651
label_versions = bs_all_lower_base, bs_all_geo_aux_lower_base
npz files = 1302
frames = 139918
target_gain = 0.70
steps = 300
lr = 0.04
motor_l2 = 0.003
velocity_weight = 0.04
motor_limit = 1.0
saturation_l2 = 0.002
saturation_start = 0.95
saturation_run_l2 = 0.50
audio gate = max(1e-4, 0.03 * clip_energy_p95)
```

本地最终审计：

```text
bounds audit json = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bounds_audit_local.json
bounds audit html = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bounds_audit_local.html
semantic json = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/label_semantics_local.json
semantic html = dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/label_semantics_local.html

files = 1302
frames = 139918
values = 1259262
invalid_count = 0
invalid_ratio = 0.0
```

语义检查要点：

```text
S19 label range 已变为 [-1, 0]。
bs_all_lower_base jawOpen -> S19: corr=-0.2025, coef=-0.2800
bs_all_geo_aux_lower_base jawOpen -> S19: corr=-0.0480, coef=-0.0526
```

状态更新：

```text
1. 已使用新的 bounded pseudo_lower_v1 完成 inverse MLP 重训。
2. 本地 remote_4090_pseudo_lower_v1 已覆盖为 bounded label 模型；旧 unbounded 模型只保留 backup。
3. 重训后的 runtime 默认关闭 sign-invert/fold，也关闭 S19 jawOpen 手工补偿。
4. runtime 保留 invalid-side audit/clamp，作为硬件限位防线。
```

## Upper Geo-Aux Inverse 训练补充（2026-06-29）

完整记录：

```text
project_memory/UPPER_GEO_AUX_INVERSE_TRAINING_20260629.md
```

本轮未改 lower 链路。新增 upper 逆模型如下：

```text
dataset = dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/
label version = bs_all_geo_aux_upper_base
input = 19 upper BS delta
output = S1-S10 motor delta
teacher = mapping_model/new_hw_bs_landmark_hybrid/reports/train_v1/bs_all_geo_aux/upper/base/checkpoint.pt
```

推荐 checkpoint：

```text
wide = mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_upper_geo_aux_v1/bs_all_geo_aux_upper_base/wide/checkpoint.pt
base = mapping_model/morpheus_adapter_pseudo_inverse/inverse_mlp/reports/remote_4090_pseudo_upper_geo_aux_v1/bs_all_geo_aux_upper_base/base/checkpoint.pt
```

指标：

```text
pseudo bounds invalid = 0
base test_mae = 0.048797, test_mae_p95 = 0.212902
wide test_mae = 0.047387, test_mae_p95 = 0.207644
```

整合要求：

```text
1. upper runtime 必须启用 feasible motor clamp。
2. 加载 checkpoint 时使用 checkpoint.run_config.dropout 构建 MLP。
3. S7/S8 calibrated=false，实机若右眼球不可用，先不要直接把这两个通道作为效果问题归因到模型。
4. upper pseudo label 贴边较多，实机过激时优先重新生成 pseudo dataset 调 target_gain/saturation，不要只改 runtime scale。
```

## Full-Face Runtime 实机测试补充（2026-06-29）

新增脚本：

```text
mapping_model/morpheus_adapter_pseudo_inverse/runtime_full_inverse.py
```

已完成一次 upper+lower 同时输出的中文音频实机测试：

```text
audio = dataset/source_audio_chinese_public_mscene_samples/MSceneSpeech_public_samples/audio/demo/news2.wav
raw_bs = dataset/demo_audio_and_morpheus_bs_cache/morpheus_bs_raw/demo/news2.npy
local output = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_full_inverse/news2_full_upper_lower_morpheus_blink_v1/
remote output = C:\Users\sshuser\mapping\mapping_model\morpheus_adapter_pseudo_inverse\reports\runtime_full_inverse\news2_full_upper_lower_morpheus_blink_v1\
serial = COM5
```

使用：

```text
upper wide + lower wide
morpheus_blink = true
jaw_s19_compensation = true
lower_lip_open_compensation = true
feasible_motor_clamp = true
```

检查结果：

```text
rows = 498
transition_rows = 56
clipped_rows = 0
frozen_changed = {}
audio_offset_sec = 0.483
sent ok, final neutral sent
```

## Full-Face Runtime 眼部锁定对比（2026-06-29）

用于排查眼球/眼皮乱动：基于同一 full-face runtime 生成 `qa.wav`，关闭 Morpheus blink，然后在最终 CSV 中把眼球/眼皮通道固定到 manual neutral。

```text
audio = dataset/source_audio_chinese_public_mscene_samples/MSceneSpeech_public_samples/audio/demo/qa.wav
raw_bs = dataset/demo_audio_and_morpheus_bs_cache/morpheus_bs_raw/demo/qa.npy
local output = mapping_model/morpheus_adapter_pseudo_inverse/reports/runtime_full_inverse/qa_full_upper_lower_eye_locked_v1/
remote output = C:\Users\sshuser\mapping\mapping_model\morpheus_adapter_pseudo_inverse\reports\runtime_full_inverse\qa_full_upper_lower_eye_locked_v1\
locked = S5=105, S6=80, S7=85, S8=85, S9=65, S10=102
rows = 585
transition_rows = 33
clipped_rows = 0
frozen_changed = {}
audio_offset_sec = 0.482
status = sent ok, final neutral sent
```
