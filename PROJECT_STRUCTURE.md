# Project Structure

当前项目只保留两条主线：

```text
Morpheus-Software/          # Morpheus audio -> raw 52D blendshape
mapping_model/              # lower mapping development code only
微表情策略/                  # hand-written upper-face micro-expression overlay
demo/                       # audio -> mapping -> micro-expression -> serial demo
dataset/                    # real capture trainsets, Morpheus BS targets, pseudo motor sequence trainsets
dataset_capture/            # hardware config, limits, capture utilities
run_archive/                # local historical outputs, ignored except README
model_archive/              # old model weights kept outside demo
project_memory/             # historical notes and handoff records
```

说明：

```text
dataset_capture/ 只保留在项目根目录，用于后续采集。
dataset_capture/runs/ 和 dataset_capture/diagnostics/ 是临时输出目录，内容不进 git。
mapping_model/ 只保留 lower 模型开发代码。
数据集、采集诊断、伪训练集报告统一在 dataset/。
历史模型权重和 runtime 诊断统一在 model_archive/。
demo/ 内部不包含 dataset_capture/，只包含 runtime_core/ 的限位和串口协议。
morpheus_runtime/ 是 demo 内的 Morpheus 最小推理代码，不是额外模型或训练代码。
```

已停止使用并清理：

```text
upper mapping
full/all-face mapping
old direct_inverse baseline
old forward_inverse_model
old new_hw_bs_landmark_hybrid forward models
```

Runtime policy:

```text
lower face: mapping_model/lower_mapping runtime + lower inverse MLP
upper face: no mapping model; use mapping_model/微表情策略 overlay
eyeballs: S5-S8 locked to neutral by default
eyelids: S9/S10 hand-written blink/open/droop
brows: S1-S4 hand-written emotion templates
mouth: S11-S19 from lower mapping
```

One-command demo:

```bash
/opt/miniconda3/envs/mediapipe/bin/python demo/demo.py --generate-only
```

Windows serial demo:

```bat
cd /d C:\Users\sshuser\mapping
C:\ProgramData\miniconda3\envs\demo\python.exe demo\demo.py --audio-wav demo\sample_audio\news2.wav --serial --port COM5 --device cpu
```
