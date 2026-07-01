# Demo

当前 `demo/` 是最终端到端演示包，只跑第三版 lower-mouth 逆向模型。

```text
wav 音频
-> Morpheus raw 52D blendshape
-> lower inverse v3
-> 张嘴/嘴角 runtime shaping
-> 微表情策略
-> S1-S21 舵机 CSV
-> dry-run / 串口发送
```

## 目录

```text
demo.py
```

最终入口。默认等价于当前选定的第三版模型和参数。

```text
demo_v2.py
```

第三版实现入口。保留这个名字是为了兼容之前的测试命令；新使用优先跑 `demo.py`。

```text
models/
```

运行权重，只保留 demo 需要的模型：

- `models/morpheus/model.pth`：Morpheus 音频到 raw BS 模型。
- `models/lower_inverse_v3/checkpoint.pt`：当前选定的 lower-mouth 逆向模型。
- `models/lower_inverse_v3/adapter_config.json`：当前 adapter 配置。
- `models/huggingface/jonatasgrosman_wav2vec2-large-xlsr-53-english/`：Morpheus 内容语音编码器。
- `models/huggingface/r-f_wav2vec-english-speech-emotion-recognition/`：Morpheus 情绪语音编码器。

旧版 lower 模型不在 demo 内，已移到 `../model_archive/lower_inverse_legacy_20260630/`。

注意：`models/morpheus/model.pth` 单文件超过 GitHub LFS 2GB 限制，因此不进入 git。clone 项目后需要单独下载或从共享盘复制该文件，并放到：

```text
demo/models/morpheus/model.pth
```

```text
morpheus_runtime/
```

Morpheus 最小推理代码，只负责 `audio -> raw 52D blendshape`。

```text
mapping_model/
```

demo 内部运行代码：

- `lower_mapping/`：通用 adapter、舵机转换、串口播放工具。
- `lower_mouth_v2/`：当前 lower inverse v3 的模型结构和 runtime。
- `micro_expression_policy/`：眨眼、眼皮、眉毛等微表情策略。

```text
runtime_core/
```

舵机限位、串口协议、Morpheus 推理包装。不包含数据采集代码。

```text
sample_audio/
```

示例音频：`news2.wav`、`qa.wav`。

```text
outputs/
```

运行输出目录。历史调试输出已移到 `../run_archive/demo_outputs_20260630/`。

## 当前默认参数

第三版默认参数已经固化在 `demo_v2.py`：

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

嘴角增强使用的是 `mouthStretch / mouthDimple / mouthSmile` 归一化融合后的综合嘴角驱动值，不是某一个 Morpheus 原始 BS 的直接阈值。

## Windows 运行

Windows demo 环境：

```text
C:\ProgramData\miniconda3\envs\demo\python.exe
```

### 安装依赖

推荐 Python 3.10：

```bat
conda create -n demo python=3.10 -y
conda activate demo
cd /d C:\Users\sshuser\mapping
python -m pip install --upgrade pip
python -m pip install -r demo\requirements.txt
```

也可以使用 demo 内的 conda 环境文件：

```bat
cd /d C:\Users\sshuser\mapping\demo
conda env create -f environment.yml
conda activate demo
```

检查依赖和模型文件：

```bat
python demo\check_environment.py
```

如果检查结果里 `external_model_assets.models/morpheus/model.pth.ok = false`，说明缺少 Morpheus 主权重。把外部下载的 `model.pth` 放到 `demo\models\morpheus\model.pth` 后重新检查。

如果这台机器需要指定 CUDA 版 PyTorch，先按 PyTorch 官方命令安装对应 `torch`，再执行：

```bat
python -m pip install -r demo\requirements.txt
```

生成文件，不发送：

```bat
cd /d C:\Users\sshuser\mapping
C:\ProgramData\miniconda3\envs\demo\python.exe demo\demo.py --audio-wav demo\sample_audio\news2.wav --generate-only --device cpu
```

dry-run：

```bat
cd /d C:\Users\sshuser\mapping
C:\ProgramData\miniconda3\envs\demo\python.exe demo\demo.py --audio-wav demo\sample_audio\news2.wav --dry-run --no-play-audio --device cpu
```

实机发送：

```bat
cd /d C:\Users\sshuser\mapping
C:\ProgramData\miniconda3\envs\demo\python.exe demo\demo.py --audio-wav demo\sample_audio\news2.wav --serial --port COM5 --device cpu
```

如果已经有 Morpheus raw BS，可以跳过 Morpheus 推理：

```bat
C:\ProgramData\miniconda3\envs\demo\python.exe demo\demo.py --audio-wav demo\sample_audio\news2.wav --blendshape-npy demo\outputs\some_run\morpheus_bs_raw.npy --serial --port COM5 --device cpu
```

## Mac 运行

```bash
/opt/miniconda3/envs/mediapipe/bin/python -m pip install -r demo/requirements.txt
/opt/miniconda3/envs/mediapipe/bin/python demo/check_environment.py
/opt/miniconda3/envs/mediapipe/bin/python demo/demo.py --audio-wav demo/sample_audio/news2.wav --generate-only --device cpu
```

## 依赖说明

`demo/requirements.txt` 覆盖 demo 运行所需的直接依赖：

```text
numpy
scipy
soundfile
tqdm
pyserial
transformers==4.26.0
tokenizers
safetensors
huggingface-hub
torch
```

说明：

- `pyserial` 只在 `--serial` 实机发送时需要，但仍写入依赖，避免 Windows 实机缺包。
- `winsound` 是 Windows Python 标准库，不需要安装。
- Morpheus 的 Wav2Vec2 代码依赖旧版 Transformers API，`transformers` 当前固定为 `4.26.0`。
- demo 已内置 Morpheus 依赖的两个 HuggingFace wav2vec 模型，默认优先读取 `demo/models/huggingface/`。
- 如果删除了内置 wav2vec 模型，Morpheus 会回退到 HuggingFace cache/repo；离线运行则需要设置 `MORPHEUS_HF_CACHE` 或恢复 `demo/models/huggingface/`。

## 常用参数

```text
--audio-wav PATH                 输入音频
--blendshape-npy PATH            使用已有 Morpheus raw BS，跳过音频推理
--name NAME                      输出子目录名
--generate-only                  只生成文件
--dry-run                        只预览发送流程
--serial --port COM5             串口发送
--no-play-audio                  不播放音频
--emotion friendly|happy|angry|sad|surprise|concern|neutral
--emotion-strength 0.35          微表情强度
--no-blink                       关闭眨眼
--no-micro-expression            关闭微表情
```

## 输出

每次运行会在 `outputs/<name>/` 生成：

```text
morpheus_bs_raw.npy              Morpheus 原始 BS
commands_lower_mapping_v2.csv    lower mapping 舵机序列
commands_demo.csv                最终发送序列
demo_bundle.npz                  调试用打包数据
summary.json                     运行摘要
```

正常输出应看到：

```text
rows=xxx clipped=0 frozen={}
```

## 舵机方向

这里记录的是舵机数值方向，不是 blendshape 的正负方向。

```text
通道   范围(min/neu/max)   数值变小                         数值变大
S1     90/90/150           回中性，无更小有效空间             左眉尾抬起
S2     50/90/90            右眉尾抬起                       回中性，无更大有效空间
S3     90/90/135           回中性，无更小有效空间             左眉心抬起
S4     60/90/90            右眉心抬起                       回中性，无更大有效空间
S5     90/105/116          左眼球耦合轴，待实机确认           左眼球耦合轴，待实机确认
S6     70/80/108           左眼球耦合轴，待实机确认           左眼球耦合轴，待实机确认
S7     69/85/102           右眼球耦合轴，当前锁定/未校准       右眼球耦合轴，当前锁定/未校准
S8     85/85/105           右眼球耦合轴，当前锁定/未校准       右眼球耦合轴，当前锁定/未校准
S9     25/65/74            右眼皮闭合                       右眼皮睁开
S10    85/102/145          左眼皮睁开                       左眼皮闭合
S11    65/92/92            左脸颊/酒窝抬起                  回中性，无更大有效空间
S12    83/83/115           回中性，无更小有效空间             右脸颊/酒窝抬起
S13    65/90/113           左嘴角抬起                       左嘴角控制1反向/释放，待确认
S14    86/94/106           左嘴角控制2反向/释放              左嘴角向后拉
S15    75/109/111          右嘴角控制1反向/释放              右嘴角抬起
S16    87/110/110          右嘴角向后拉                     回中性，无更大有效空间
S17    70/70/108           回中性，无更小有效空间             左下唇向下/向外拉
S18    62/62/95            回中性，无更小有效空间             右下唇向下/向外拉
S19    170/205/205         张嘴                             闭嘴/回中性，无更大有效空间
S20    122/137/147         脖子方向待确认，demo 冻结          脖子反方向待确认，demo 冻结
S21    178/178/178         无功能，冻结                     无功能，冻结
```
