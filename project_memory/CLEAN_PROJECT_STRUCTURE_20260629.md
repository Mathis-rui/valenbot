# Clean Project Structure - 2026-06-29

本轮决策：

```text
upper mapping 放弃
full/all-face mapping 放弃
当前主线拆成：
1. lower mapping
2. 微表情策略
```

当前有效目录：

```text
mapping_model/lower_mapping/
mapping_model/微表情策略/
demo/
```

Demo 当前原则：

```text
demo/ 是端到端演示包，不包含 dataset_capture/ 数据采集代码。
demo/runtime_core/ 只保留舵机限位和串口协议。
demo/morpheus_runtime/ 只保留 Morpheus 最小推理代码 audio -> raw 52D BS。
demo/mapping_model/ 使用 ASCII 路径，避免 Windows 中文路径/import 问题。
```

舵机方向：

```text
demo/runtime_core/hardware_config.py 的 ServoSpec 已加入：
decrease_effect / increase_effect / soft_min_effect / soft_max_effect / direction_status。
含义是“舵机数值变小/变大对应的物理动作”，不要和 blendshape delta 正负混用。
README.md 中同步有人可读方向表。
```

lower mapping：

```text
runtime = mapping_model/lower_mapping/runtime.py
serial player = mapping_model/lower_mapping/serial_player.py
checkpoint = mapping_model/lower_mapping/models/bs_all_geo_aux_lower_wide/checkpoint.pt
adapter = mapping_model/lower_mapping/configs/lower_adapter_config.json
training entry = mapping_model/lower_mapping/training/train_mlp_inverse.py
```

微表情策略：

```text
policy = mapping_model/微表情策略/micro_expression_policy.py
S5-S8 = locked neutral by default
S9/S10 = blink / speech-open / silent-droop
S1-S4 = hand-written emotion brow templates
S11-S19 = untouched, from lower mapping
```

Demo：

```text
entry = demo/demo.py
sample audio = demo/sample_audio/qa.wav
sample audio = demo/sample_audio/news2.wav
lower checkpoint copy = demo/models/lower_inverse/checkpoint.pt
lower adapter copy = demo/models/lower_inverse/adapter_config.json
morpheus model = demo/models/morpheus/model.pth
```

`demo/models/morpheus/model.pth` 是硬链接，和 `Morpheus-Software/pretrain_model/model.pth` inode 相同，不额外复制 2.4GB 数据。

Demo 链路：

```text
audio wav
-> Morpheus raw 52D BS, no Morpheus post-processing / random blink
-> lower inverse MLP
-> micro-expression overlay
-> S1-S21 CSV
-> dry-run / serial send
```

本地生成：

```bash
/opt/miniconda3/envs/mediapipe/bin/python demo/demo.py --generate-only
```

本地 dry-run：

```bash
/opt/miniconda3/envs/mediapipe/bin/python demo/demo.py \
  --audio-wav demo/sample_audio/qa.wav \
  --dry-run \
  --no-play-audio
```

Windows 实机：

```bash
C:\ProgramData\miniconda3\envs\demo\python.exe demo\demo.py --audio-wav demo\sample_audio\news2.wav --serial --port COM5 --device cpu
```

Windows 环境：

```text
host = slai_lab_workcomputer
project = C:\Users\sshuser\mapping
demo dir = C:\Users\sshuser\mapping\demo
demo zip = C:\Users\sshuser\mapping\demo.zip
conda env = demo
python = C:\ProgramData\miniconda3\envs\demo\python.exe
installed = torch cpu, numpy, scipy, soundfile, tqdm, transformers==4.26.0, pyserial
不要使用 mapping_capture 环境运行 demo。
```

已删除：

```text
mapping_model/direct_inverse/
mapping_model/forward_inverse_model/
mapping_model/morpheus_adapter_pseudo_inverse/
mapping_model/new_hw_bs_landmark_hybrid/
dataset/pseudo_motor_sequence_trainsets/pseudo_upper_geo_aux_v1/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/upper_600/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/brows_600/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/eyeballs_600/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/eyelids_600/
```

保留数据：

```text
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/baseline_scan_800/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/jaw_634/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/lower_1000/
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/mouth_no_jaw_600/
dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/
```

验证结果：

```text
py_compile passed
demo full audio -> Morpheus -> lower -> micro-expression -> CSV passed
demo dry-run playback passed
rows = 574
clipped_rows = 0
frozen_changed = {}
audio_offset_sec = 0.500
final neutral = true hardware neutral
```

Windows 验证结果：

```text
demo env import passed
news2.wav generate-only passed
rows = 462
clipped_rows = 0
frozen_changed = {}

news2.wav dry-run passed
transition_rows = 20
audio_offset_sec = 0.500
final neutral = true hardware neutral
```
