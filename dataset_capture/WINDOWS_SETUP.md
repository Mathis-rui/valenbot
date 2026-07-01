# Windows 实机采集环境说明

这台 Windows 机器负责真实硬件测试：Logi 相机、串口上位机、机器人头都接在 Windows 上。Mac 主要负责写代码和 dry-run，Windows 负责 pull/同步代码后做实机采集。

## 1. 推荐工作流

```text
Mac 写代码
  -> 同步到 Windows
Windows 运行 dry-run / 相机预览 / 串口小样本采集
  -> 采集结果留在 Windows
  -> 需要训练或分析时再同步回 Mac
```

同步代码优先用 Git。如果暂时没有 Git 仓库，也可以先压缩整个 `mapping` 文件夹复制到 Windows，但后续频繁改限位和脚本时，Git 会省很多时间。

## 2. 安装 Python 环境

推荐用 Miniconda 或 Anaconda，新建一个干净环境：

```bat
conda create -n mapping_capture python=3.10 -y
conda activate mapping_capture
```

进入项目目录后安装依赖：

```bat
pip install -r dataset_capture\requirements.txt
```

如果下载慢，可以先只装必需包：

```bat
pip install mediapipe opencv-python numpy pyserial
```

检查依赖：

```bat
python -c "import cv2, numpy, mediapipe, serial; print('ok')"
```

## 3. Logi 相机设置

先用 Logi 软件手动调好相机，再运行脚本。第一版不在代码里强行控制曝光/白平衡/对焦，因为厂商驱动不一定稳定响应 OpenCV 设置。

建议设置：

- 分辨率：`1920x1080`
- FPS：`30`
- 关闭自动曝光，固定曝光/增益
- 关闭自动白平衡，固定色温
- 关闭自动对焦，手动调到眼睛和嘴巴都清晰
- 关闭 RightLight、自动构图、美颜、动态补光等自动增强

调好后先跑原来的实时预览：

```bat
python mediapipe\detect_realtime.py
```

如果能看到稳定关键点，再进入真实采集流程。

### 摄像头 ID 不对时

当前 `slai_lab_workcomputer` 上已确认目标 Logi 画面是 `--camera-id 0 --camera-backend dshow`，`1920x1080@30fps` 可用，MediaPipe 置信度默认 `0.85`。Windows 的“默认摄像头”和 OpenCV 的 `camera_id=0/1/2` 不一定一致；Logi 软件、OpenCV 后端和实时流占用都可能让 ID 变化。如果后续插拔设备或打开/关闭实时流导致 ID 变化，先用探测脚本保存每个 ID 的截图：

```bat
python dataset_capture\camera_probe.py --backend dshow --max-id 8
```

输出目录类似：

```text
dataset_capture\diagnostics\camera_probe\20260617_194000\
├── camera_0_dshow.png
├── camera_1_dshow.png
└── camera_2_dshow.png
```

打开截图看哪张是 Logi。比如 `camera_0_dshow.png` 是 Logi，真实采集就加：

```bat
python dataset_capture\collect.py ^
  --serial ^
  --port COM5 ^
  --allow-uncalibrated ^
  --camera-id 0 ^
  --camera-backend dshow ^
  --region upper ^
  --samples 5
```

如果 `dshow` 探测不到，再试：

```bat
python dataset_capture\camera_probe.py --backend msmf --max-id 8
```

## 4. 串口确认

先打开设备管理器，确认控制板端口；当前实机已验证为 `COM5`。也可以用上位机软件连一次，确认：

- 波特率：`115200`
- 协议帧：`AA + mode + S1...S21 + 55`
- mode 默认：`0`

真实采集前不要同时打开上位机软件和 Python 脚本占用同一个串口。

## 5. 先跑 dry-run

在 Windows 项目目录里运行：

```bat
conda activate mapping_capture
python dataset_capture\collect.py --dry-run --region upper --samples 5
python dataset_capture\collect.py --dry-run --region lower --samples 5
```

检查输出：

```text
dataset_capture\runs\<run_name>\
├── commands.csv
├── metadata.json
└── run_config.json
```

`commands.csv` 里应能看到每条 S1-S21 和 `AA ... 55` 协议帧。

### 手动设置软限位

软限位优先读取：

```bat
dataset_capture\limits_manual.json
```

你可以直接手动编辑每个通道：

```json
"S9": {"soft_min": 94, "neutral": 100, "soft_max": 106, "calibrated": false, "notes": "眼皮通道。"}
```

保存后重新运行 dry-run 或采集脚本即可生效。脚本会校验：

- `soft_min <= neutral <= soft_max`
- 数值在 `0-255`
- S15 当前新硬件 neutral 已改为 `109`，以 `limits_manual.json` 为准
- S20 脖子通道记录为 `122/137/147`，但采集执行值始终冻结在 `neutral=137`
- S21 当前无功能，采集执行值始终冻结在 `neutral=178`

## 5.5 相机 / MediaPipe 预检

这一步不动电机、不打开串口，只确认 Logi 画面和 MediaPipe 输出：

```bat
python dataset_capture\camera_mediapipe_check.py --frames 12
```

如果输出里大部分帧是 `OK top: ...`，并且 `detection_rate` 接近 100%，说明相机与 MediaPipe 基本可用。预览帧和摘要会保存在：

```text
dataset_capture\diagnostics\camera_mediapipe_check\时间戳\
```

实时预览可用：

```bat
python dataset_capture\mediapipe_stream.py
```

然后在 Windows 浏览器打开：

```text
http://127.0.0.1:8765/
```

如果是从 Mac 通过 SSH 端口转发查看，Mac 浏览器同样打开 `http://127.0.0.1:8765/`。

注意：实时流会持续占用相机。看完后一定在运行它的终端按 `Ctrl+C` 退出；如果忘了退出，后续采集可能出现目标相机黑帧、打不开，或者 camera ID 从 `1` 变成 `0` 这类变化。远程排查命令：

```bat
netstat -ano
tasklist /FI "PID eq <PID>"
taskkill /PID <PID> /F
```

## 5.6 命名姿态

采集脚本把几个姿态概念分开：

- `hardware_neutral`：硬件安全默认位，来自上位机默认 TX 帧。
- `activation_eyes_closed`：激活/待机用闭眼姿态；当前还是占位，等 S9/S10 标定后再写入真正闭眼值。

先列出姿态，不动电机：

```bat
python dataset_capture\send_pose.py --list
```

预览某个姿态的协议帧：

```bat
python dataset_capture\send_pose.py --pose hardware_neutral --dry-run
```

真实发送硬件默认位：

```bat
python dataset_capture\send_pose.py --serial --port COM5 --allow-uncalibrated --pose hardware_neutral
```

## 6. 小样本真实采集

确认机器人供电、Logi 相机和串口都准备好后，先做很小的样本：

```bat
python dataset_capture\collect.py ^
  --serial ^
  --port COM5 ^
  --allow-uncalibrated ^
  --region upper ^
  --samples 5 ^
  --burst-frames 5
```

再测试下半脸：

```bat
python dataset_capture\collect.py ^
  --serial ^
  --port COM5 ^
  --allow-uncalibrated ^
  --region lower ^
  --samples 5 ^
  --burst-frames 5
```

第一轮真实采集只看三件事：

- 机器人没有异常拉扯、卡死、异响
- `preview/` 和 `samples/` 图像清晰
- `dataset.npz` 里有有效样本，`failures.csv` 不是大量失败

采集脚本默认会在每条电机指令后等待 `1.2s`，再丢弃 `12` 帧相机缓冲，然后才保存 burst。这个步骤用于避免 DirectShow/Logi 返回旧帧，导致指令和图片错位。不要把 `--camera-flush-frames` 设为 `0`，除非只是做速度测试。

当前冻结通道：S20 是脖子通道，软限位记录为 `122/137/147`，但表情采集和 mapping 中长期冻结在 neutral `137`；S21 当前无功能，冻结在 neutral `178`。S7/S8 和 S19 在新硬件上不沿用旧冻结结论，是否采集以当前软限位和采集任务为准。协议帧仍保持 S1-S21 共 21 维。

## 7. Mac 远程控制 Windows

推荐组合是：SSH 管命令，远程桌面管 GUI。

SSH 适合：

- `git pull`
- 安装依赖
- 跑 dry-run
- 启动采集脚本
- 查看输出目录

远程桌面适合：

- 调 Logi 软件
- 看实时相机画面
- 观察机器人表情和机械状态

Windows 自带 RDP 有时会切到新会话，可能影响相机/USB/桌面 GUI。实机调试更推荐 AnyDesk、Parsec、Chrome Remote Desktop、向日葵这类能看当前桌面的工具。

### 开启 Windows OpenSSH Server

用管理员 PowerShell 执行：

```powershell
Get-WindowsCapability -Online | Where-Object Name -like 'OpenSSH.Server*'
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType Automatic
New-NetFirewallRule -Name sshd -DisplayName 'OpenSSH Server' -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22
```

Mac 上连接：

```bash
ssh Windows用户名@WindowsIP
```

进入项目目录后运行：

```bat
conda activate mapping_capture
python dataset_capture\collect.py --dry-run --region upper --samples 5
```

## 8. 常见问题

### 找不到相机

先确认 Logi 软件能看到画面，再试：

```bat
python mediapipe\detect_realtime.py
```

如果脚本打不开相机，先跑：

```bat
python dataset_capture\camera_probe.py --backend msmf --max-id 8
```

根据保存截图选择 `--camera-id`。这台 workcomputer 当前优先配合 `--camera-backend dshow` 使用。

### 串口被占用

关闭上位机软件，重新插拔控制板，再跑脚本。Windows 同一时间通常只能一个程序占用 `COM5`。

### MediaPipe 自检失败

先跑：

```bat
python mediapipe\detect_realtime.py
```

如果它能正常跑，但采集脚本自检失败，可以临时加：

```bat
--skip-mediapipe-preflight
```

### 真实采集没有有效样本

检查 `preview/` 图片是否清晰、机器人脸是否占画面高度约 `60%-75%`、光照是否稳定、Logi 自动曝光/自动对焦是否关闭。
