# Dataset Capture 使用手册

这个目录用于采集机器人人头的 mapping 数据。硬件协议保留 S1-S21 共 21 个通道。2026-06-26 新硬件切换后，本轮采集重点是 lower/audio-mouth：脸颊、嘴角、嘴唇、下巴/张嘴，用于后续音频驱动嘴部表情还原。

当前锁定规则：

- S15：右嘴角控制1，当前新硬件 `neutral=109`，已写入 `limits_manual.json`。
- S20：脖子通道，本轮采集锁定在 `limits_manual.json` 设置的 neutral。
- S21：当前无功能通道，锁定在 neutral。
- S19：下巴/嘴巴开合通道，已加入 `lower` 和 `jaw` 采集区域。

旧硬件数据已删除；新硬件需要重新标定、重新采集、重新审计权重。

## 当前结论

- Mac 主要用于写代码、整理数据和后续训练。
- Windows 实机负责连接 Logi 相机、串口控制板和机器人人头。
- Windows 主机别名：`slai_lab_workcomputer`
- Windows 项目目录：`C:\Users\sshuser\mapping`
- Windows Python：`C:\Users\57862\.conda\envs\mapping_capture\python.exe`
- 串口：当前实测 USB 控制板为 `COM5`；`COM4` 在这台 Windows 上是 Unknown 状态，不要直接用。
- 相机：`--camera-id 0 --camera-backend dshow`
- 相机规格：`1920x1080@30fps`
- MediaPipe 置信度：`0.85`
- 默认每采集 `300` 组姿态休息 `180` 秒。
- 默认在开头/中间/结尾各采 `3` 条 `hardware_neutral` anchor，并在采集结束后自动分析漂移。
- 默认真实发送时用 `--order-strategy nearest` 排序；采样计划会把远目标展开成连续可采样路径点，`--max-step-delta 10` 只作为异常跳变兜底。
- 当前 Mac 本地已有整理后的训练入口：`dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/`。
- 2026-07-01 起，`dataset_capture/` 固定为采集源码目录；历史诊断输出已移到 `dataset/robot_real_capture_quality_reports_new_hw_20260627/`。`runs/` 和 `diagnostics/` 只保留为空输出占位，不再混放历史数据。

## 文件结构

```text
dataset_capture/
├── collect.py                 # 主采集脚本
├── campaign_collect.py        # 批量采集编排脚本
├── config.py                  # 默认配置、分区、通道定义、冻结/风险标记
├── limits_manual.json         # 手动软限位，当前采集以它为准
├── hardware.py                # 串口协议 AA + mode + 21 bytes + 55
├── camera.py                  # OpenCV 相机封装
├── extractor.py               # MediaPipe blendshape / landmarks 提取
├── storage.py                 # dataset.npz / csv / metadata 落盘
├── camera_probe.py            # 探测 OpenCV camera id
├── camera_mediapipe_check.py  # 不动电机的相机和 MediaPipe 预检
├── mediapipe_stream.py        # 本机实时 MediaPipe 预览
├── alignment_check.py         # 重发样本指令，检查图片和指令是否对齐
├── analyze_anchor_drift.py    # 分析 start/middle/end anchor 的漂移，并输出训练质量过滤文件
├── prepare_dataset_export.py  # 过滤/合并 Windows raw run，导出 dataset/ 下的训练包
├── blendshape_render_probe.py # 可选：MediaPipe blendshape 可视化诊断
├── blender_render_arkit.py    # 可选：Blender 灰模渲染后端
├── send_pose.py               # 发送命名姿态
├── requirements.txt           # Windows / Mac Python 依赖
├── runs/                      # 新采集输出目录；内容不提交
└── diagnostics/               # 新相机探测、预检、对齐抽检输出；内容不提交
```

## 环境准备

Windows 实机建议使用 conda 环境：

```bat
conda create -n mapping_capture python=3.10 -y
conda activate mapping_capture
pip install -r dataset_capture\requirements.txt
```

如果只想确认依赖：

```bat
python -c "import cv2, numpy, mediapipe, serial; print('ok')"
```

Mac 上如果只做 dry-run 和训练，可以使用自己的 Python 环境；真实串口和相机采集优先在 Windows 上跑。

## 同步代码到 Windows

小改动可以直接用 `scp`：

```bash
scp dataset_capture/collect.py dataset_capture/config.py dataset_capture/README.md slai_lab_workcomputer:/C:/Users/sshuser/mapping/dataset_capture/
```

如果新增脚本，比如 `alignment_check.py`：

```bash
scp dataset_capture/alignment_check.py slai_lab_workcomputer:/C:/Users/sshuser/mapping/dataset_capture/
```

远程执行命令的基本形式：

```bash
ssh slai_lab_workcomputer "cd /d C:\Users\sshuser\mapping && C:\Users\57862\.conda\envs\mapping_capture\python.exe dataset_capture\collect.py --dry-run --region mouth_no_jaw --samples 5"
```

## Logi 相机设置

相机参数建议在 Logi 软件里手动锁定，脚本只负责请求分辨率/FPS 和读取画面。

建议设置：

- 分辨率：`1920x1080`
- FPS：`30`
- 关闭自动曝光，固定曝光/增益
- 关闭自动白平衡，固定色温
- 关闭自动对焦，手动调到眼睛和嘴巴都清晰
- 关闭 RightLight、自动构图、美颜、动态补光等自动增强

当前 Windows 实机确认可用：

```text
--camera-id 0 --camera-backend dshow
```

如果插拔相机、打开/关闭实时流后 camera id 变化，先探测：

```bat
python dataset_capture\camera_probe.py --backend dshow --max-id 8
```

打开输出目录里的截图，确认哪张是 Logi。若 `dshow` 找不到，再试：

```bat
python dataset_capture\camera_probe.py --backend msmf --max-id 8
```

## 串口和协议

默认串口参数：

- 端口：当前 Windows 实机用 `COM5`
- 波特率：`115200`
- mode：`0`
- 帧格式：`AA + mode + S1...S21 + 55`

真实采集前，关闭上位机软件或其他占用串口的程序。Windows 同一时间通常只能一个程序占用这个 USB 串口。

## 通道和分区

通道维度始终是 S1-S21 共 21 维。

- `upper`: S1-S10，眉毛、眼球、眼皮
- `lower`: S11-S19，脸颊、嘴角、嘴唇、下巴/张嘴；本轮重点区域
- `all`: S1-S19；当前可采样表情通道全集，不含 S20/S21
- `baseline_scan`: S1-S19，baseline 附近扫动区域；campaign 中按 `local_scan` 采样
- `brows`: S1-S4，眉毛补采
- `eyeballs`: S5-S8，眼球补采
- `eyelids`: S9/S10，眼皮补采
- `mouth_no_jaw`: S13-S18，嘴角和嘴唇补采，不含下巴
- `jaw`: S19，下巴/张嘴补采

特殊通道：

- S15：右嘴角控制1。2026-06-27 已把当前新硬件 neutral 改为 `109`；旧诊断 run 里如看到 S15 neutral 为 `97`，应标记为 neutral 更新前数据。
- S9/S10：眼皮通道。当前硬件下 S9 数值过大、S10 数值过小接近睁眼极限；采样脚本默认降低这些极限侧出现频率。
- S19：下巴/嘴巴开合，加入 lower/audio-mouth 采集。
- S20：脖子，执行时冻结在 `neutral`，本轮 lower/audio-mouth 不控制它。
- S21：当前无功能，执行时冻结在 `neutral`。

眼皮当前数值：

- S9：软限位 `25/65/74`，睁眼极限侧是高端；默认常规采样上界约为 `70`，只有 `0.08` 概率采到完整高端 `74`。
- S10：软限位 `85/102/145`，睁眼极限侧是低端；默认常规采样下界约为 `92`，只有 `0.08` 概率采到完整低端 `85`。

当前软限位以这个文件为准：

```text
dataset_capture/limits_manual.json
```

修改规则：

- 每个通道需要满足 `soft_min <= neutral <= soft_max`
- 数值必须在 `0-255`
- `neutral` 是采集脚本未采样通道保持的位置，不一定等于“表情中性脸”
- S20/S21 即使手动写了其他范围，当前执行时也会被 clamp 到各自 neutral

当前关键 neutral：

- S15：`109`，来自 baseline_scan 低 blendshape 样本检查后确认，用作当前右嘴角控制1的硬件保持位。
- S20：`137`，脖子冻结位。
- S21：`178`，当前无功能冻结位。

注意：`baseline_scan_800` 中 blendshape 最小的候选样本同时包含 `S9=73` 和 `S15=109`。本次只确认并更新 S15；S9 不因此改 neutral，除非后续单独做眼皮机械确认。

## 采集前预检

### 1. Dry-run

dry-run 不连接串口、不打开相机，只生成采样计划和协议帧：

```bat
python dataset_capture\collect.py --dry-run --region upper --samples 5
python dataset_capture\collect.py --dry-run --region lower --samples 5
python dataset_capture\collect.py --dry-run --region all --samples 5
```

检查输出：

```text
dataset_capture\runs\<run_name>\
├── commands.csv
├── metadata.json
└── run_config.json
```

`commands.csv` 中应能看到每条 S1-S21 指令和 `AA ... 55` 协议帧。

### 2. 相机 / MediaPipe 预检

这一步不动电机、不打开串口：

```bat
python dataset_capture\camera_mediapipe_check.py --frames 12 --camera-id 0 --camera-backend dshow --confidence 0.85
```

输出在：

```text
dataset_capture\diagnostics\camera_mediapipe_check\<timestamp>\
```

如果大部分帧检测成功，且预览图清晰，说明相机和 MediaPipe 可用。

### 3. 实时流预览

```bat
python dataset_capture\mediapipe_stream.py --camera-id 0 --camera-backend dshow --confidence 0.85
```

Windows 浏览器打开：

```text
http://127.0.0.1:8765/
```

看完后在终端按 `Ctrl+C` 退出。实时流会持续占用相机，如果忘记退出，后续采集可能黑帧、打不开相机，或 camera id 变化。

排查端口占用：

```bat
netstat -ano | findstr 8765
taskkill /PID <PID> /F
```

## 小样本真实采集

先做 5-10 组，确认机器人没有异常声音、卡死或拉扯过大。

```bat
python dataset_capture\collect.py ^
  --serial ^
  --port COM5 ^
  --allow-uncalibrated ^
  --region mouth_no_jaw ^
  --samples 10 ^
  --burst-frames 5 ^
  --camera-id 0 ^
  --camera-backend dshow ^
  --confidence 0.85 ^
  --save-sample-every 1 ^
  --name mouth_no_jaw_smoke_10
```

确认：

- `metadata.json` 的 `status` 是 `completed`
- `failures.csv` 没有大量失败
- `dataset.npz` 维度正确
- `samples/` 图像清晰且脸部占画面主要区域

## 正式采集

推荐命令模板：

```bat
python dataset_capture\collect.py ^
  --serial ^
  --port COM5 ^
  --allow-uncalibrated ^
  --region mouth_no_jaw ^
  --samples 300 ^
  --burst-frames 5 ^
  --camera-id 0 ^
  --camera-backend dshow ^
  --confidence 0.85 ^
  --save-sample-every 1 ^
  --name mouth_no_jaw_300_YYYYMMDD_01
```

参数说明：

- `--region mouth_no_jaw`：嘴巴区域，采嘴角、嘴唇 S13-S18；下巴/张嘴单独用 `--region jaw`
- `--sampling-mode random`：完整软限位随机路径采样；随机目标之间会展开成连续样本点
- `--sampling-mode scan`：完整软限位单/双通道离散扫描路径；用于嘴巴、下巴、眉毛这类单部位任务
- `--sampling-mode edge_scan`：软限位两端附近专项扫描；用于极限位/软上限附近补采，目标仍会被展开成连续路径，避免 max 直接跳 min
- `--sampling-mode local_scan`：baseline 附近单/双通道扫描；眼/眼皮/下巴默认总窗口 `16`，眉毛/脸颊/嘴巴默认总窗口 `24`
- `--local-scan-span 0`：默认按通道窗口；触到软限位时窗口会整体推到可走方向，尽量扫满 16/24 区间
- `--order-strategy nearest`：默认按相邻命令距离重排，尽量减少每一步硬件跳变
- `--max-step-delta 10`：真实发送时的兜底保护；采样计划本身会尽量保证相邻可采样点单通道变化不超过 10
- `--step-wait 0.04`：只有出现兜底转场命令时才会使用的等待时间
- `--lock-channels S1,S2`：本次采集临时锁定某些通道，锁定后保持 neutral
- `--lock-regions eyeballs,brows`：本次采集临时锁定某些区域，适合局部机构不稳定时继续采别的区域
- `--extreme-sample-probability 0.08`：S9/S10 这类边界敏感通道只有少量概率采到极限侧全范围
- `--include-edge-extremes`：显式允许 S9/S10 使用完整软限位，建议只用于短时间极限补采
- `--samples`：姿态数量
- `--burst-frames 5`：每个姿态拍 5 帧，MediaPipe 成功帧取均值
- `--save-sample-every 1`：每个姿态保存一张抽检图，方便对齐验证
- `--anchor-repeats 3`：默认在开头、中间、结尾各重复采 3 条 hardware neutral anchor，用于检查漂移；不想采 anchor 时设为 `0`
- `--anchor-analysis auto`：真实采集结束后自动分析 anchor 漂移，并生成训练质量过滤文件
- `--stabilize-wait 1.2`：发电机指令后等待 1.2 秒
- `--camera-flush-frames 12`：稳定后丢弃 12 帧相机缓冲，避免读到旧画面
- `--rest-every-samples 300`：默认每 300 组休息
- `--rest-seconds 180`：默认每次休息 3 分钟

采 `300` 组不会在最后白等；采 `301` 或更多时，第 `300` 组后会休息。采 `900` 组会在第 `300` 和第 `600` 组后休息。

如果只是短诊断，不想休息：

```bat
python dataset_capture\collect.py --serial --port COM5 --allow-uncalibrated --region mouth_no_jaw --samples 20 --rest-every-samples 0
```

baseline 附近扫描用 `local_scan`。每条指令只让 1 个或 2 个可采样通道在局部窗口内偏离 neutral，其余通道保持 neutral；S20/S21 锁定：

```bat
python dataset_capture\collect.py ^
  --serial ^
  --port COM5 ^
  --allow-uncalibrated ^
  --region baseline_scan ^
  --sampling-mode local_scan ^
  --samples 800 ^
  --burst-frames 5 ^
  --camera-id 0 ^
  --camera-backend dshow ^
  --confidence 0.85 ^
  --save-sample-every 1 ^
  --name baseline_scan_800_YYYYMMDD_01
```

scan/local_scan 模式的 `commands.csv` 会额外记录 `sampling_mode` 和 `moving_channels`，方便之后检查每条样本实际扫描了哪些通道。

局部补采示例：

```bat
python dataset_capture\collect.py --serial --port COM5 --allow-uncalibrated --region brows --sampling-mode scan --samples 200 --name brows_scan_200_YYYYMMDD_01
python dataset_capture\collect.py --serial --port COM5 --allow-uncalibrated --region eyeballs --samples 200 --name eyeballs_200_YYYYMMDD_01
python dataset_capture\collect.py --serial --port COM5 --allow-uncalibrated --region eyelids --samples 200 --name eyelids_200_YYYYMMDD_01
python dataset_capture\collect.py --serial --port COM5 --allow-uncalibrated --region mouth_no_jaw --sampling-mode scan --samples 200 --name mouth_no_jaw_scan_200_YYYYMMDD_01
python dataset_capture\collect.py --serial --port COM5 --allow-uncalibrated --region jaw --sampling-mode scan --samples 80 --name jaw_scan_80_YYYYMMDD_01
```

新硬件第一轮完整采集推荐顺序：

```bat
python dataset_capture\campaign_collect.py --campaign-name new_hw_full_YYYYMMDD_01 --preset new_hardware_full_v1 --port COM5
```

该 preset 的主体样本数：

- `baseline_scan`: 800，`local_scan`，按 16/24 局部窗口扫 baseline 附近
- `mouth_no_jaw`: 600，`scan`，完整软限位单/双通道扫描路径
- `jaw`: 600，`scan`，完整软限位单通道扫描路径
- `lower`: 1000，`random`，完整软限位随机路径采样
- `brows`: 600，`scan`，完整软限位单/双通道扫描路径
- `eyelids`: 600，`random`
- `eyeballs`: 600，`random`
- `upper`: 600，`random`

采样计划会把 random/scan 的远目标展开成连续路径点；这些路径点都会拍照并进入 dataset。目标相邻样本的单电机变化尽量不超过 `10`，`--max-step-delta 10` 只作为真实发送时的兜底保护。

anchor 前后的回中路径也会保存为 `sampling_mode=anchor_transition`，避免为了采 anchor 产生无图白走。`anchor_transition` 是额外样本，`--samples` 仍表示主体样本数。

campaign 输出规则：

- 正式 run 写入 `dataset_capture\runs\<campaign-name>\<run-name>\`
- 对齐抽检、anchor 分析和 campaign 日志仍写入 `dataset_capture\diagnostics\`
- 临时 probe 不要和正式 campaign 共用同一个 `campaign-name`

眼皮极限补采要谨慎，建议小样本、有人看着硬件：

```bat
python dataset_capture\collect.py ^
  --serial ^
  --port COM5 ^
  --allow-uncalibrated ^
  --region eyelids ^
  --sampling-mode scan ^
  --samples 40 ^
  --include-edge-extremes ^
  --name eyelid_extreme_scan_40_YYYYMMDD_01
```

漂移检查建议每个正式 run 都加 anchor：

```bat
python dataset_capture\collect.py ^
  --serial ^
  --port COM5 ^
  --allow-uncalibrated ^
  --region upper ^
  --samples 600 ^
  --anchor-repeats 3 ^
  --burst-frames 5 ^
  --camera-id 0 ^
  --camera-backend dshow ^
  --confidence 0.85 ^
  --save-sample-every 1 ^
  --name upper_600_YYYYMMDD_01
```

注意：`--samples` 表示主体样本数，anchor 是额外追加的样本，不会挤掉主体样本。比如 `--samples 600 --anchor-repeats 3` 会实际执行 `609` 条命令。anchor 采用 `hardware_neutral`，会在 `commands.csv` / `dataset.csv` / `dataset.npz` 中标记：

- `sampling_mode=anchor`
- `anchor_group=start|middle|end`
- `anchor_repeat_index=0..N-1`
- `body_sample_index` 为空

主体样本会保留 `body_sample_index`，方便忽略 anchor 后恢复原始采样顺序。

采集结束后脚本会自动分析 anchor 漂移。也可以手动重跑：

```bat
python dataset_capture\analyze_anchor_drift.py --run upper_600_YYYYMMDD_01
```

输出在：

```text
dataset_capture\diagnostics\anchor_drift_<run_name>_<timestamp>\
├── anchor_drift_summary.json
├── anchor_drift.csv
├── anchor_top_blend_deltas.csv
├── sample_quality.csv
└── sample_quality.npz
```

它会用 start anchor 的 MediaPipe 均值作为基线，比较 middle/end anchor 的 blendshape 和 landmarks 差异。这个分析用于发现长时间采集中硬件回不到同一位置、相机状态漂移、或机械疲劳导致的响应变化。

自动优化策略：

- `quality.status=ok`：训练时排除 anchor，主体样本可正常使用。
- `quality.status=warn`：训练时读取 `sample_quality.npz` 的 `quality_weight`，对漂移附近样本降权。
- `quality.status=fail`：训练时排除 `train_mask=False` 的样本；优先复采或只保留漂移前片段。
- 每条样本还会合并 burst 内稳定性：同一姿态 5 帧差异过大时，`sample_quality.npz` 会降低 `quality_weight`，严重时设 `train_mask=False`。

当前严格阈值：

- `blend_mean_abs_warn=0.012`，`blend_mean_abs_fail=0.030`
- `landmark_mean_l2_warn=0.004`，`landmark_mean_l2_fail=0.010`
- `detection_rate_warn=0.95`，`detection_rate_fail=0.85`
- `burst_blend_std_mean_warn=0.008`，`burst_blend_std_mean_fail=0.025`
- `burst_landmark_mean_l2_std_warn=0.003`，`burst_landmark_mean_l2_std_fail=0.008`

## 输出数据

真实采集输出：

```text
dataset_capture\runs\<run_name>\
├── dataset.npz
├── dataset.csv
├── commands.csv
├── failures.csv
├── metadata.json
├── run_config.json
├── preview\
├── samples\
└── failure_frames\
```

`dataset.npz` 字段：

- `motor`: `(N, 21)`，S1-S21 uint8 原始协议值
- `motor_normalized`: `(N, 21)`，按 0-255 归一化
- `blendshape`: `(N, 52)`，MediaPipe ARKit blendshape 均值
- `landmarks`: `(N, 478, 3)`，burst 内有效帧 landmarks 均值
- `channel_names`: 通道名
- `blendshape_names`: MediaPipe blendshape 名称
- `detection_rate`: 每个姿态的有效帧比例
- `burst_blend_std_mean` / `burst_blend_std_max`: 同一姿态 burst 内 blendshape 波动
- `burst_landmark_mean_l2_std` / `burst_landmark_max_l2_std`: 同一姿态 burst 内 landmark 抖动
- `region`: 采样分区

检查维度：

```bat
python -c "from pathlib import Path; import numpy as np; run=Path('dataset_capture/runs/<run_name>'); d=np.load(run/'dataset.npz', allow_pickle=True); print(d['motor'].shape, d['blendshape'].shape, d['landmarks'].shape, d['detection_rate'].min(), d['detection_rate'].mean())"
```

期望类似：

```text
(200, 21) (200, 52) (200, 478, 3) 1.0 1.0
```

## 对齐抽检

对齐抽检用于确认 `commands.csv` 中的指令和 `samples/sample_XXXXX.png` 保存图没有错位。它会真实重发样本对应的 S1-S21 指令，然后拍一张 fresh 图，生成左右对比：

- 左：采集时保存的原图
- 右：重发同一条指令后的 fresh 图

随机抽 10 张：

```bat
python dataset_capture\alignment_check.py ^
  --run <run_name> ^
  --port COM5 ^
  --count 10 ^
  --camera-id 0 ^
  --camera-backend dshow
```

指定样本抽检：

```bat
python dataset_capture\alignment_check.py ^
  --run <run_name> ^
  --port COM5 ^
  --indices 3,18,42,67,91 ^
  --camera-id 0 ^
  --camera-backend dshow
```

输出在：

```text
dataset_capture\diagnostics\alignment_<run_name>_<timestamp>\
├── alignment_contact_sheet.png
├── summary.json
├── original\
├── fresh\
└── pairs\
```

判断标准：

- 脸部姿态应该对应，尤其是眼球方向、眼皮开合、嘴角和嘴唇状态
- 背景显示器画面不同是正常的
- 如果多数样本明显不对应，该 run 不能作为严格 mapping 训练数据

## 拉回数据

从 Windows 拉回整个有效 run：

```bash
scp -r slai_lab_workcomputer:/C:/Users/sshuser/mapping/dataset_capture/runs/<run_name> dataset_capture/runs/
```

只拉回抽检图：

```bash
scp -r slai_lab_workcomputer:/C:/Users/sshuser/mapping/dataset_capture/diagnostics/alignment_<run_name>_* dataset_capture/diagnostics/
```

大数据集建议保留在 Windows 或外接盘，训练前再按需要同步到 Mac。

## 整理数据

当前推荐不要直接把 raw run 当训练入口，而是先用整理脚本按任务过滤、合并：

```bat
python dataset_capture\prepare_dataset_export.py --output dataset\robot_real_capture_trainset_new_hw_s15_neutral109_20260627
```

当前 Mac 本地整理包：

```text
dataset/robot_real_capture_trainset_new_hw_s15_neutral109_20260627/
```

这版整理规则：

- 只保留对应任务的主体采样模式。
- 排除 `anchor` 和 `anchor_transition`。
- 使用 `sample_quality.npz` 的 `train_mask`。
- 第一次 lower run 整体丢弃。
- 第一次 jaw run 只保留 `quality_weight >= 0.9` 的样本。
- 不拉回 raw `samples/preview/fresh/original/pairs` 图片目录。

整理后样本：

- `baseline_scan_800`
- `mouth_no_jaw_600`
- `jaw_634`
- `lower_1000`
- `brows_600`
- `eyelids_600`
- `eyeballs_600`
- `upper_600`

具体来源、过滤数量和诊断路径以每个子目录的 `manifest.json` 为准。

## 命名姿态

命名姿态用于区分硬件安全默认位和表情语义姿态：

- `hardware_neutral`：硬件安全默认位，来自上位机默认 TX 帧；未采样通道保持这个位置。
- `activation_eyes_closed`：激活/待机用闭眼姿态；当前仍是占位，需要后续根据眼皮通道重新定义。

列出姿态：

```bat
python dataset_capture\send_pose.py --list
```

预览协议帧，不控制电机：

```bat
python dataset_capture\send_pose.py --pose hardware_neutral --dry-run
```

真实发送：

```bat
python dataset_capture\send_pose.py --serial --port COM5 --allow-uncalibrated --pose hardware_neutral
```

## 清理规则

推荐保留：

- 已通过机器检查和对齐抽检的正式 run
- 该 run 对应的 `metadata.json`、`run_config.json`、`commands.csv`
- 关键版本的 `limits_manual.json`

可以删除：

- `diagnostics/` 下临时相机探测、临时对齐抽检图
- 小样本 smoke test
- 已确认错位或失败的旧 run

删除前先确认不要误删当前有效 run。

## 常见问题

### 相机打不开或黑帧

先关闭 Logi 软件、实时流、浏览器占用，再重试。必要时重新插拔相机，然后跑：

```bat
python dataset_capture\camera_probe.py --backend dshow --max-id 8
```

### MediaPipe 检测失败

检查预览图中脸是否清晰、光照是否稳定、脸是否占画面高度约 60%-75%。如果自检误报，但实时流能正常跑，可以临时加：

```bat
--skip-mediapipe-preflight
```

### 串口被占用

关闭上位机软件或其他 Python 进程。确认端口仍是 `COM5`。

### 采集速度慢

当前速度是为了减少错位风险：发指令后等待 `1.2s`，再丢弃 `12` 帧相机缓冲。除非只是做速度测试，不建议把 `--camera-flush-frames` 设为 `0`。

### 输出中文乱码

SSH 管道里 Windows 中文输出可能乱码，不影响数据。判断采集是否成功以 `metadata.json`、`dataset.npz` 和 `failures.csv` 为准。

## 后续训练提醒

当前数据方向是从电机指令到 MediaPipe 表情观测，后续训练时要明确目标：

- 如果要从目标 blendshape 预测电机值，需要训练 `blendshape -> motor` 的逆映射。
- 由于硬件自由度有限，当前 S20/S21 固定不参与训练；S19 虽然已纳入下巴/张嘴采集，但是否能覆盖 `jawOpen` 仍要看新硬件实测幅度，不能期待完全覆盖 52 维 ARKit blendshape。
- 训练前建议先做数据可视化：每个电机通道的分布、每个 blendshape 的方差、通道和 blendshape 的相关性。
- 第一版模型建议分区训练：上半脸和下半脸分开建模，再考虑整脸联合微调。
