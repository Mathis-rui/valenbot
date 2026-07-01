# speaking — 说话态

## 进入条件
检测到**音频能量**（正在说话）。驱动信号：音频能量（已接入）+ 后续 YOLO 视觉（暂不接）。

## 当前脚本
### `eyelid.py` — 眼皮策略 ✅
- **平时位** S9=67 / S10=100（半睁）
- **起音抬眼**：每次开口起音（能量瞬时上升）那一下明显抬一下再落回（**不做持续微睁**）
- **眨眼**：全眨 + 半眨（半眨更快、闭比睁快），2~3.6s 随机间隔
- 输出端**双眼皮同步门**（绝不单眼动）
- 接口：`apply_eyelids(commands, times, speech_activity, seed=, blink=)`

## 待加
- `eyeball.py` — 眼球扫视-固视视线（S5-S8，复用 `../eye_gaze.py` 的 IK）
- `brow.py` — 眉毛（S1-S4）韵律

## 集成
demo 用独立副本 `demo/microexpr/eyelid.py`（改本脚本后需手动同步过去）。
demo 链路：`音频 → Morpheus → lower mapping(嘴) → microexpr/eyelid(眼皮) → 串口`。
