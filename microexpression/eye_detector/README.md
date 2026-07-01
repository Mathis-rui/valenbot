# eye_detector — 眼内摄像头人脸追踪

让机器人眼球**实时追踪对话者的脸**（眼神接触）。用眼内双目摄像头 + MediaPipe 人脸检测 + 视觉伺服驱动眼球（S5-S8）。

## 链路
```
眼内双目(id1) → 切左右双目 + 顺时针转正90° → MediaPipe 人脸检测 → 算偏移 offset(脸相对画面中心)
  → FaceTracker 视觉伺服(按时间步进) → eye_gaze IK 解算 → S5-S8 串口帧(AA mode S1-S21 55)
```
**双线程**：后台线程读摄像头+检测（受摄像头限，限到 60fps）；主线程把眼球平滑滑向最新目标 + 发串口（60fps）。这样即使检测慢，眼球动作也流畅。

## 文件
| 文件 | 作用 |
|---|---|
| `face_track_live.py` | **实时主脚本**（双线程，串口驱动眼球） |
| `eye_track.py` | 双目切分 + 转正90° + MediaPipe 人脸检测 |
| `face_tracker.py` | 视觉伺服控制器（offset → 眼球角度，按时间步进帧率无关） |
| `blaze_face_short_range.tflite` | MediaPipe 人脸检测模型（近距离） |
| `cam_capture.py` | 抓一帧眼内/Logi 图的工具（调试用） |
| `cam1_eyecam.jpg` | 样例眼内图（`--test` 用） |
| `../eye_gaze.py` `../eye_gaze_calibration.json` | 上级目录：IK 解算 + 眼球标定（共享） |

## 用法
```bash
# 干跑（Mac，喂样例图走一遍逻辑，不开摄像头/串口）
python face_track_live.py --test

# 实机实时（Windows，眼内摄像头 id1 + 串口 COM5），默认 60fps
python face_track_live.py --serial --port COM5

# 只看不发串口（眼球不动，调试/标方向用，需本地有显示）
python face_track_live.py --no-serial --duration 20
```
**常用参数**（都有合理默认）：
- `--gain 40`：视觉伺服力度（度/秒每单位 offset）。追过头→调小，跟不上→调大。
- `--ctrl-smooth 0.30`：眼球滑向目标的跟手程度。滞后→调大，抖→调小。
- `--ctrl-fps 60` / `--det-fps 60`：主线程控制 / 检测频率。
- `--eye left|right`：用哪只眼的画面追。
- `--cam-width 800 --cam-height 300`：请求分辨率（实际给 640×240，为提帧率）。
- `--sign-lr 1 --sign-ud 1`：左右/上下方向符号（实测确认都=1，不用翻）。
- `--duration N`：跑 N 秒自动停（远程可控）。

## 部署（Windows 实机）
- 目录：`C:\Users\sshuser\mapping\eye_tracking\`
- 环境：`mapping_capture`（已有 mediapipe 0.10.35 / opencv 4.13 / pyserial；**无 scipy**，但 eye_gaze.py 已把 scipy 改成函数内延迟 import，不影响）
- 要传的文件：`face_track_live.py` `face_tracker.py` `eye_track.py` `eye_gaze.py` `eye_gaze_calibration.json` `blaze_face_short_range.tflite`

## 硬件 / 标定要点
- **眼内双目 id1**：原生 1600×600（左 800 + 右 800 并排，画面**逆时针转了 90°**，用前**顺时针转正**）。追踪用 **640×240**（请求 800×300）为提帧率。
- **方向**：实测确认**不用镜像**、左右上下符号都**不用翻**（画面方向 = 真实方向：你往左，脸在画面也往左）。
- **眼球范围**：软限位内对称 **±8.5°**；正视中心 S5=100/S6=82/S7=81/S8=91（见 `../eye_gaze_calibration.json`）。眼球追到 ±8.5° 边界 = 人移出了眼球能转到的范围（物理限制，正常）。

## 性能 / 关键经验
- 眼内双目 1600×600 **只有 10fps**（USB 带宽瓶颈）是滞后主因 → 降到 **640×240 可达 ~25-60fps**，滞后大减；双目结构和脸检测在 640×240 都正常。
- 视觉伺服**必须按时间步进 `×dt`**（帧率无关）——否则帧率一高（如 118fps）眼球会暴冲撞边界。

## 待办
1. ⚠️ **实机验证 60fps + 帧率无关修复版**（最新 `face_tracker.py`/`face_track_live.py` 还没传到 Windows 跑过）。
2. 按手感微调 `gain` / `ctrl-smooth` 定稿。
3. 叠加"**不死盯**"：追踪基准上偶尔看开/眨眼，更自然。
4. 接**对话状态机**：speaking 态追人脸、stop 态眼球归中不追（见 `../眼球联动策略.md` 和四态定义）。
