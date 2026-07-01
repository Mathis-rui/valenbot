#!/usr/bin/env python3
"""机械眼视线生成：IK 几何（对应这套机械眼）+ 软限位中点中心 + 数据标定符号。

链路：在 (theta=上下, psi=左右) 视线角空间生成「生命感（微游移/微扫视）+ 对话视线
（说话看着对方 / 停顿移开）」，经连杆 IK 解算到 S5-S8 电机，软限位内对称全空间（约 ±9°）。

标定来源与依据：
- 几何：microexpression/眼球通道解算.md 的 inverse_eye(theta,psi) 连杆运动学。
- 符号：eyeballs_600 数据标定，beta1(+)->S5/S7，beta2(-)->S6/S8（第二电机反向）。
- 中心：软限位几何中点（数据反推中心受 MediaPipe 机械眼偏置影响，不可靠，弃用）。
- 软限位：保持 limits_manual 不变。
详见 microexpression/eye_gaze_calibration.json。视线中心与左右符号最终以上位机实机为准。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
# 注意：scipy 仅 _ema/_ou 用到，改为函数内延迟导入，使追踪(只用 IK 解算)无需安装 scipy。

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset_capture.config import CHANNEL_NAMES, SERVO_SPECS

CALIB_PATH = Path(__file__).resolve().parent / "eye_gaze_calibration.json"
EYE_CHANNELS = ("S5", "S6", "S7", "S8")

# ---- 连杆 IK（眼球通道解算.md）----
_L = 25.8
_r = 11.5
_BALL = 6.5
_SY = 18.0


def inverse_eye(theta_deg: float, psi_deg: float) -> tuple[float, float]:
    """视线角(度) -> 两个连杆舵机相对中心位的摆角 beta1, beta2(度)。theta=上下, psi=左右。"""
    th = math.radians(theta_deg)
    ps = math.radians(psi_deg)
    p1x = _BALL * math.sin(th) * math.cos(ps) + _BALL * math.sin(ps)
    p1y = -_BALL * math.cos(ps) + _BALL * math.sin(th) * math.sin(ps)
    p2x = _BALL * math.sin(th) * math.cos(ps) - _BALL * math.sin(ps)
    p2y = _BALL * math.cos(ps) + _BALL * math.sin(th) * math.sin(ps)
    pz = _BALL * math.cos(th)
    x1, y1 = _L + p1x, _SY + p1y
    x2, y2 = _L + p2x, _SY - p2y
    z = pz - _BALL
    c1 = (x1 * x1 + y1 * y1 + _r * _r + z * z - _L * _L) / (2 * _r)
    c2 = (x2 * x2 + y2 * y2 + _r * _r + z * z - _L * _L) / (2 * _r)
    r1 = math.hypot(x1, y1)
    r2 = math.hypot(x2, y2)
    b1 = math.degrees(math.asin(max(-1.0, min(1.0, c1 / r1))) - math.atan2(y1, x1))
    b2 = math.degrees(math.asin(max(-1.0, min(1.0, c2 / r2))) - math.atan2(y2, x2))
    return b1, b2


@dataclass
class EyeCalib:
    """眼球视线标定。center=正视前方电机值；sign/swap=连杆到电机的符号映射。"""

    center: dict[str, float] = field(default_factory=lambda: {"S5": 98.0, "S6": 84.0, "S7": 80.0, "S8": 90.0})
    sign_b1: float = 1.0  # beta1 -> S5/S7
    sign_b2: float = -1.0  # beta2 -> S6/S8（数据标定：第二电机反向）
    swap: bool = False  # 实机若发现 beta1/beta2 接反则置 True
    theta_sign: float = 1.0  # 上下方向符号，实机校准
    psi_sign: float = 1.0  # 左右方向符号，实机校准
    max_angle_deg: float = 8.5  # 软限位内对称可达视线角（实机校准中心 psi=-9°）


def load_calib(path: Path = CALIB_PATH) -> EyeCalib:
    if not path.exists():
        return EyeCalib()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    gc = cfg["gaze_center_servo"]
    use = gc.get("use", "default_midpoint")
    center = {k: float(v) for k, v in gc.get(use, gc["default_midpoint"]).items()}
    sign = cfg.get("sign", {})
    rng = cfg.get("usable_range", {})
    max_angle = rng.get(
        "max_symmetric_angle_deg_calibrated_center",
        rng.get("max_symmetric_angle_deg_midpoint_center", 9.0),
    )
    return EyeCalib(
        center=center,
        sign_b1=float(sign.get("beta1", 1)),
        sign_b2=float(sign.get("beta2", -1)),
        max_angle_deg=float(max_angle),
    )


def gaze_to_servo(theta_deg: float, psi_deg: float, calib: EyeCalib) -> dict[str, float]:
    """单个视线角 -> S5-S8 电机值（已 clamp 到软限位）。左右眼共用同一视线角 => 共轭。"""
    b1, b2 = inverse_eye(calib.theta_sign * theta_deg, calib.psi_sign * psi_deg)
    if calib.swap:
        b1, b2 = b2, b1
    raw = {
        "S5": calib.center["S5"] + calib.sign_b1 * b1,
        "S6": calib.center["S6"] + calib.sign_b2 * b2,
        "S7": calib.center["S7"] + calib.sign_b1 * b1,
        "S8": calib.center["S8"] + calib.sign_b2 * b2,
    }
    out: dict[str, float] = {}
    for ch, val in raw.items():
        spec = SERVO_SPECS[ch]
        out[ch] = float(np.clip(val, spec.soft_min, spec.soft_max))
    return out


def _ema(x: np.ndarray, fps: float, tau: float) -> np.ndarray:
    from scipy.signal import lfilter
    a = math.exp(-1.0 / max(tau * fps, 1e-6))
    return lfilter([1.0 - a], [1.0, -a], x).astype(np.float32)


def _ou(n: int, fps: float, sigma: float, tau: float, rng: np.random.Generator) -> np.ndarray:
    """Ornstein-Uhlenbeck 微颤：低频、零均值、std≈sigma。用于固视微动。"""
    from scipy.signal import lfilter
    if n <= 0:
        return np.zeros((0,), dtype=np.float32)
    a = math.exp(-1.0 / max(tau * fps, 1e-6))
    x = lfilter([1.0], [1.0, -a], rng.normal(0.0, 1.0, n))
    s = float(np.std(x))
    return (x / s * sigma).astype(np.float32) if s > 1e-6 else x.astype(np.float32)


# 实时流策略：不分类四态，用 speech_activity∈[0,1] 在「静默」「说话」两基准间连续插值，
# 长静默自动触发一次「思考看开」，dialog_state 可选覆盖。详见 眼球联动策略.md。
# 说话基准(activity=1)：注视对方少、扫视多、固视短；静默基准(activity=0)：稳定注视、固视长。
GAZE_SPEAKING: dict[str, Any] = {"center_prob": 0.58, "center_jitter": 2.2, "hold_sec": (0.5, 1.2), "avert_deg": (4.0, 7.5), "vert_frac": 0.18}
GAZE_QUIET: dict[str, Any] = {"center_prob": 0.82, "center_jitter": 1.5, "hold_sec": (1.0, 2.3), "avert_deg": (3.5, 6.5), "vert_frac": 0.12}
SACCADE_FRAMES = 2
SILENCE_ACT_THRESHOLD = 0.2    # speech_activity 低于此算静默
THINKING_TRIGGER_SEC = 1.5     # 连续静默超过此秒数 -> 触发一次思考看开
THINKING_AVERT_DEG = (6.0, 8.5)
THINKING_HOLD_SEC = (0.9, 1.7)

# 固视微动：小幅、缓慢飘移（不是高频抖）。用户要求幅度小 -> 调 FIXATION_DRIFT_DEG。
FIXATION_DRIFT_DEG = 0.35  # 飘移幅度(度)，越小越微
FIXATION_DRIFT_TAU = 0.7   # 飘移时间常数(秒)，越大越慢


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _activity_params(act: float) -> dict[str, Any]:
    """按 speech_activity∈[0,1] 在静默(0)/说话(1)基准间插值出当前注视参数。"""
    t = float(np.clip(act, 0.0, 1.0))
    return {
        "center_prob": _lerp(GAZE_QUIET["center_prob"], GAZE_SPEAKING["center_prob"], t),
        "center_jitter": _lerp(GAZE_QUIET["center_jitter"], GAZE_SPEAKING["center_jitter"], t),
        "vert_frac": _lerp(GAZE_QUIET["vert_frac"], GAZE_SPEAKING["vert_frac"], t),
        "hold_sec": (
            _lerp(GAZE_QUIET["hold_sec"][0], GAZE_SPEAKING["hold_sec"][0], t),
            _lerp(GAZE_QUIET["hold_sec"][1], GAZE_SPEAKING["hold_sec"][1], t),
        ),
        "avert_deg": (
            _lerp(GAZE_QUIET["avert_deg"][0], GAZE_SPEAKING["avert_deg"][0], t),
            _lerp(GAZE_QUIET["avert_deg"][1], GAZE_SPEAKING["avert_deg"][1], t),
        ),
    }


def generate_gaze_angles(
    n: int,
    fps: float,
    seed: int,
    max_angle: float,
    speech_activity: np.ndarray | None = None,
    dialog_state: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """扫视-固视模型生成 (theta=上下, psi=左右) 视线角时间线（度）。

    动法 = 跳到注视点(saccade,~2帧) → 固视停留(小幅drift) → 再跳。注视点行为由
    speech_activity∈[0,1] 连续调制(0=静默稳定注视, 1=说话扫视多)；连续静默超过
    THINKING_TRIGGER_SEC 自动触发一次思考看开；dialog_state 给 'listening'/'thinking'
    时覆盖启发式。详见 眼球联动策略.md。
    """
    if n <= 0:
        return np.zeros((0,), np.float32), np.zeros((0,), np.float32)
    rng = np.random.default_rng(int(seed))
    if speech_activity is None:
        act = np.zeros((n,), dtype=np.float32)
    else:
        act = np.asarray(speech_activity, dtype=np.float32).reshape(-1)
        if len(act) < n:
            act = np.pad(act, (0, n - len(act)), mode="edge")
    act = np.clip(act[:n], 0.0, 1.0)

    theta = np.zeros((n,), dtype=np.float32)
    psi = np.zeros((n,), dtype=np.float32)
    cur_t, cur_p = 0.0, 0.0
    last_side = 0.0
    silence = 0
    trigger_frames = int(THINKING_TRIGGER_SEC * fps)
    a_d = math.exp(-1.0 / max(FIXATION_DRIFT_TAU * fps, 1e-6))
    s_d = FIXATION_DRIFT_DEG * math.sqrt(max(1.0 - a_d * a_d, 1e-6))

    def _ds(idx: int) -> str:
        if not dialog_state:
            return ""
        return str(dialog_state[min(idx, len(dialog_state) - 1)])

    i = 0
    while i < n:
        a = float(act[min(i, n - 1)])
        ds = _ds(i)
        p = _activity_params(a)
        think = ds == "thinking" or (ds == "" and silence >= trigger_frames)
        if think:
            # 思考：往一侧较大看开，停留偏久
            side = -1.0 if (last_side > 0 or (last_side == 0 and rng.random() < 0.5)) else 1.0
            last_side = side
            mag = float(rng.uniform(*THINKING_AVERT_DEG))
            tgt_p = float(np.clip(side * mag, -max_angle, max_angle))
            tgt_t = float(np.clip(rng.uniform(-1, 1) * 0.25 * mag, -max_angle, max_angle))
            hold = max(2, int(rng.uniform(*THINKING_HOLD_SEC) * fps))
            silence = 0
        else:
            center_prob = 0.95 if ds == "listening" else float(p["center_prob"])
            if rng.random() < center_prob:
                # 注视对方：中心附近小幅
                tgt_t = float(rng.uniform(-1, 1) * p["center_jitter"] * 0.5)
                tgt_p = float(rng.uniform(-1, 1) * p["center_jitter"])
            else:
                # aversion：往一侧看开（避免连续同侧），水平为主 + 小垂直分量
                side = -1.0 if (last_side > 0 or (last_side == 0 and rng.random() < 0.5)) else 1.0
                last_side = side
                mag = float(rng.uniform(*p["avert_deg"]))
                tgt_p = float(np.clip(side * mag, -max_angle, max_angle))
                tgt_t = float(np.clip(rng.uniform(-1, 1) * p["vert_frac"] * mag, -max_angle, max_angle))
            hold = max(2, int(rng.uniform(*p["hold_sec"]) * fps))
        # saccade（~2帧到位）
        for k in range(SACCADE_FRAMES):
            if i >= n:
                break
            f = (k + 1) / SACCADE_FRAMES
            theta[i] = cur_t + (tgt_t - cur_t) * f
            psi[i] = cur_p + (tgt_p - cur_p) * f
            silence = silence + 1 if act[i] < SILENCE_ACT_THRESHOLD else 0
            i += 1
        # 固视：缓慢小幅 drift（低频，非高频乱抖），左右眼共用故同步
        dt, dp = 0.0, 0.0
        for _ in range(hold):
            if i >= n:
                break
            dt = a_d * dt + float(rng.normal(0.0, s_d))
            dp = a_d * dp + float(rng.normal(0.0, s_d))
            theta[i] = tgt_t + dt
            psi[i] = tgt_p + dp
            silence = silence + 1 if act[i] < SILENCE_ACT_THRESHOLD else 0
            i += 1
        cur_t, cur_p = tgt_t, tgt_p
    theta = np.clip(theta, -max_angle, max_angle)
    psi = np.clip(psi, -max_angle, max_angle)
    return theta.astype(np.float32), psi.astype(np.float32)


def _infer_fps(times: np.ndarray, default: float = 50.0) -> float:
    if len(times) < 2:
        return default
    dt = float(np.median(np.diff(np.asarray(times, dtype=np.float32))))
    return 1.0 / dt if dt > 1e-6 else default


def apply_eye_gaze(
    commands: np.ndarray,
    times: np.ndarray,
    speech_activity: np.ndarray | None = None,
    calib: EyeCalib | None = None,
    seed: int = 20260629,
    dialog_state: list[str] | None = None,
    protect_neutral_edges: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """把 IK 视线写入 S1-S21 指令的 S5-S8。speech_activity∈[0,1] 连续驱动；dialog_state 可选覆盖。"""
    if calib is None:
        calib = load_calib()
    out = commands.astype(np.float32).copy()
    n = len(out)
    fps = _infer_fps(times)
    theta, psi = generate_gaze_angles(
        n, fps, seed, calib.max_angle_deg, speech_activity=speech_activity, dialog_state=dialog_state
    )

    idx = {c: CHANNEL_NAMES.index(c) for c in EYE_CHANNELS}
    for i in range(n):
        servo = gaze_to_servo(float(theta[i]), float(psi[i]), calib)
        for c in EYE_CHANNELS:
            out[i, idx[c]] = servo[c]

    # 保护首尾 neutral 边（与 micro_expression_policy 一致，眼球回中心，保音画同步）
    leading = trailing = 0
    if protect_neutral_edges and n > 0:
        center = {c: calib.center[c] for c in EYE_CHANNELS}
        for c in EYE_CHANNELS:
            out[0, idx[c]] = center[c]
            out[-1, idx[c]] = center[c]
        leading = trailing = 1

    rounded = np.rint(out).astype(np.int16)
    for c in EYE_CHANNELS:
        spec = SERVO_SPECS[c]
        rounded[:, idx[c]] = np.clip(rounded[:, idx[c]], spec.soft_min, spec.soft_max)

    # 硬保证：左右眼必须同步变化。某帧若只有一只眼相对前帧变了(量化导致),
    # 就把变了的那只眼回退到前帧值，等两只眼同一帧一起动。绝不单眼动。
    left_cols = (idx["S5"], idx["S6"])
    right_cols = (idx["S7"], idx["S8"])
    desync = 0
    for i in range(1, len(rounded)):
        l_changed = any(rounded[i, j] != rounded[i - 1, j] for j in left_cols)
        r_changed = any(rounded[i, j] != rounded[i - 1, j] for j in right_cols)
        if l_changed and not r_changed:
            for j in left_cols:
                rounded[i, j] = rounded[i - 1, j]
            desync += 1
        elif r_changed and not l_changed:
            for j in right_cols:
                rounded[i, j] = rounded[i - 1, j]
            desync += 1
    final = rounded.astype(np.uint8)

    report = {
        "fps": float(fps),
        "frames": int(n),
        "calib": {
            "center": calib.center,
            "sign_b1": calib.sign_b1,
            "sign_b2": calib.sign_b2,
            "swap": calib.swap,
            "max_angle_deg": calib.max_angle_deg,
        },
        "theta_deg": {"min": float(theta.min()), "max": float(theta.max()), "std": float(theta.std())},
        "psi_deg": {"min": float(psi.min()), "max": float(psi.max()), "std": float(psi.std())},
        "servo_range": {
            c: {"min": int(final[:, idx[c]].min()), "max": int(final[:, idx[c]].max()),
                "soft": [SERVO_SPECS[c].soft_min, SERVO_SPECS[c].soft_max]}
            for c in EYE_CHANNELS
        },
        "protected_edges": {"leading": leading, "trailing": trailing},
    }
    return final, report


# ---- 眨眼 S9/S10：基于眨眼运动学的「快闭慢睁」，双眼皮共轭 ----
# 硬件实测：电机走满行程(S9=25/S10=145)眼皮也只半闭(机械极限)，故 strength=1 即满行程。
BLINK_CLOSE_MS = 85    # 闭合相(快, 研究 50-100ms)，先慢后快加速
BLINK_OPEN_MS = 240    # 睁开相(慢, 研究 150-300ms)，late-opening 长尾
BLINK_HOLD_FRAMES = 1  # 闭合短暂保持
BLINK_STRENGTH = 1.0   # 最大闭合度(1=全闭, 机器人物理上=半闭)
# 眼皮闭合度 c∈[0,1] -> (S9右,S10左)。睁眼(c=0)=眼皮 neutral(用户指定基线), 全闭(c=1)=用户标定(半闭=机械极限)。
# neutral(65,102)->closed(25,137) 直线自动经过用户手测 1/2闭(56,110)/2/3闭(45,117), 左右对齐。
EYELID_OPEN_S9, EYELID_OPEN_S10 = 65.0, 102.0       # c=0 睁眼基线(neutral)
EYELID_CLOSED_S9, EYELID_CLOSED_S10 = 25.0, 137.0   # c=1 全闭(半闭=机械极限)
EYELID_OPENMAX_S9, EYELID_OPENMAX_S10 = 74.0, 85.0  # c<0 方向: 睁最大(抬眼, 说话瞬间略抬用)
BLINK_INTERVAL_SPEAK = (2.5, 4.0)  # 说话时眨眼间隔(秒)
BLINK_INTERVAL_QUIET = (3.5, 6.0)  # 静默时眨眼间隔(秒)


def blink_shape(fps: float, close_ms: float = BLINK_CLOSE_MS, open_ms: float = BLINK_OPEN_MS,
                hold: int = BLINK_HOLD_FRAMES, strength: float = BLINK_STRENGTH) -> np.ndarray:
    """一次眨眼的眼睑闭合度曲线 0→1→0：闭合 ease-in-out(接近最闭减速,轻柔不撞底) + 慢睁长尾。"""
    nc = max(2, round(close_ms / 1000.0 * fps))
    no = max(3, round(open_ms / 1000.0 * fps))
    tc = np.linspace(0.0, 1.0, nc)
    close = tc * tc * (3.0 - 2.0 * tc)                # 闭合：ease-in-out, 两端慢, 接近最闭时减速(轻柔到底)
    openp = (1.0 - np.linspace(0.0, 1.0, no)) ** 1.8  # 睁开：先快后慢长尾
    parts = [close]
    if hold > 0:
        parts.append(np.ones(hold, dtype=np.float64))
    parts.append(openp)
    return (np.concatenate(parts) * float(strength)).astype(np.float32)


# 眨眼深度+速度随机, 更自然。真人不总全闭, 半眨很多。深度 c_peak: 完整(接近全闭) /
# 半眨~1/2(多) / 半眨~2/3。c_peak 是峰值闭合度(从 neutral 起算), 1/2≈眨到行程一半。
BLINK_FULL_PROB = 0.20        # 完整眨眼(全闭), 少
BLINK_HALF_PROB = 0.55        # 半眨主深度(比1/2多闭些, 不到2/3) -- 多
# 剩余 0.25 = 稍深(接近2/3但不到)
# 注: neutral(c=0)≈用户1/3闭; c=0.22≈1/2闭(56,110), c=0.5≈2/3闭(45,117), c=1=全闭。
# 用户反馈: 1/2闭太高(浅), 多闭些但不到2/3 -> 半眨主深度 c0.28-0.42。
BLINK_DEPTH_FULL = (0.85, 1.0)
BLINK_DEPTH_HALF = (0.28, 0.42)      # 半眨主: 比1/2深, 不到2/3
BLINK_DEPTH_TWOTHIRD = (0.40, 0.46)  # 稍深: 接近2/3但不到
BLINK_CLOSE_MS_RANGE = (150.0, 195.0)  # 闭合速度(放慢更柔, ease-in-out 末端再减速)
BLINK_OPEN_MS_RANGE = (300.0, 380.0)   # 睁开速度

# 各态: 眨眼间隔(秒) + 双眨(簇)概率。说话多眨; 倾听抑制少眨; 思考偶尔双眨; idle 中等。
BLINK_STATE_CFG: dict[str, dict[str, Any]] = {
    "speaking": {"interval": (2.0, 3.5), "double_prob": 0.05},
    "listening": {"interval": (5.0, 8.0), "double_prob": 0.0},
    "thinking": {"interval": (2.5, 4.5), "double_prob": 0.22},
    "idle": {"interval": (3.5, 5.5), "double_prob": 0.08},
}


def eyelid_servo(c: float) -> tuple[float, float]:
    """闭合度 c -> (S9右,S10左)。c=0=neutral睁, c=1=全闭, c<0=往睁最大(抬眼,说话瞬间用)。左右对齐。"""
    cc = float(np.clip(c, -1.0, 1.0))
    if cc >= 0.0:
        return (
            EYELID_OPEN_S9 + (EYELID_CLOSED_S9 - EYELID_OPEN_S9) * cc,
            EYELID_OPEN_S10 + (EYELID_CLOSED_S10 - EYELID_OPEN_S10) * cc,
        )
    return (
        EYELID_OPEN_S9 + (EYELID_OPENMAX_S9 - EYELID_OPEN_S9) * (-cc),
        EYELID_OPEN_S10 + (EYELID_OPENMAX_S10 - EYELID_OPEN_S10) * (-cc),
    )


def _stamp_blink(out: np.ndarray, j9: int, j10: int, start: int, shape: np.ndarray, n: int) -> None:
    """眨眼期逐帧设 S9/S10。c=闭合度(0=neutral睁 -> 1=全闭), 左右同步。"""
    for k in range(len(shape)):
        if start + k >= n:
            break
        s9, s10 = eyelid_servo(float(shape[k]))
        out[start + k, j9] = s9
        out[start + k, j10] = s10


def apply_blinks(
    commands: np.ndarray,
    times: np.ndarray,
    seed: int = 20260629,
    states: list[str] | None = None,
    speech_activity: np.ndarray | None = None,
    enabled: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """在 S9/S10 叠加多态眨眼。每帧态由 states 或 speech_activity 决定，态控制频率与类型。
    类型: standard/half/slow/double(簇)。双眼皮同曲线(共轭)+同步门保证一起眨。"""
    out = commands.astype(np.float32).copy()
    n = len(out)
    fps = _infer_fps(times)
    report: dict[str, Any] = {"enabled": bool(enabled), "blinks": 0, "by_type": {}}
    if not enabled or n <= 0:
        return commands.astype(np.uint8), report
    rng = np.random.default_rng(int(seed))
    j9, j10 = CHANNEL_NAMES.index("S9"), CHANNEL_NAMES.index("S10")
    _open_s9, _open_s10 = eyelid_servo(0.0)  # 睁眼基线=眼皮 neutral(c=0)
    out[:, j9] = _open_s9
    out[:, j10] = _open_s10
    act = np.asarray(speech_activity, dtype=np.float32) if speech_activity is not None else np.zeros((n,), dtype=np.float32)
    if len(act) < n:
        act = np.pad(act, (0, n - len(act)), mode="edge")

    def state_at(i: int) -> str:
        if states:
            return str(states[min(i, len(states) - 1)])
        return "speaking" if float(act[min(i, n - 1)]) > SILENCE_ACT_THRESHOLD else "idle"

    def _rand_blink() -> tuple[np.ndarray, str]:
        r = rng.random()
        if r < BLINK_FULL_PROB:
            cpeak = float(rng.uniform(*BLINK_DEPTH_FULL)); kind = "full"
        elif r < BLINK_FULL_PROB + BLINK_HALF_PROB:
            cpeak = float(rng.uniform(*BLINK_DEPTH_HALF)); kind = "half"
        else:
            cpeak = float(rng.uniform(*BLINK_DEPTH_TWOTHIRD)); kind = "twothird"
        close_ms = float(rng.uniform(*BLINK_CLOSE_MS_RANGE))
        open_ms = float(rng.uniform(*BLINK_OPEN_MS_RANGE))
        hold = 1 if cpeak > 0.8 else 0  # 只有接近全闭才短暂停顿, 半眨不停
        return blink_shape(fps, close_ms, open_ms, hold, cpeak), kind

    fr = int(rng.uniform(0.8, 1.8) * fps)
    while fr < n - 3:
        cfg = BLINK_STATE_CFG.get(state_at(fr), BLINK_STATE_CFG["idle"])
        sh, kind = _rand_blink()
        _stamp_blink(out, j9, j10, fr, sh, n)
        end = fr + len(sh)
        if rng.random() < cfg.get("double_prob", 0.0):  # 偶尔双眨(簇)
            sh2, _ = _rand_blink()
            _stamp_blink(out, j9, j10, end + int(0.16 * fps), sh2, n)
            kind += "+double"
        report["blinks"] += 1
        report["by_type"][kind] = report["by_type"].get(kind, 0) + 1
        lo, hi = cfg["interval"]
        fr += int(rng.uniform(lo, hi) * fps)

    rounded = np.rint(out).astype(np.int16)
    for c in ("S9", "S10"):
        spec = SERVO_SPECS[c]
        j = CHANNEL_NAMES.index(c)
        rounded[:, j] = np.clip(rounded[:, j], spec.soft_min, spec.soft_max)
    # 双眼皮同步门：某帧若只有一只眼皮变了，回退前帧，保证两眼皮一起眨
    for i in range(1, n):
        c9 = rounded[i, j9] != rounded[i - 1, j9]
        c10 = rounded[i, j10] != rounded[i - 1, j10]
        if c9 and not c10:
            rounded[i, j9] = rounded[i - 1, j9]
        elif c10 and not c9:
            rounded[i, j10] = rounded[i - 1, j10]
    return rounded.astype(np.uint8), report


# ---- 眼皮策略：静默疲惫耷拉 + 音频抬眼，叠加眨眼 ----
EYELID_FATIGUE_SILENCE_SEC = 10.0  # 静默超过此秒数 -> 疲惫耷拉
EYELID_FATIGUE_C = 0.55            # 疲惫耷拉到 ~2/3闭 (越大越低/越闭)
EYELID_FATIGUE_MICRO_C = 0.10      # 疲惫眼皮微动幅度(缓慢下垂波动, 看得出)
EYELID_FATIGUE_MICRO_TAU = 2.6     # 微动时间常数(更慢, 困倦缓慢下垂波动, 非高频颤)
EYELID_REST_C = 0.12               # 音频间隙(<10s静默)眼皮略闭基线
EYELID_OPEN_GAIN = 0.28            # 音频强度 -> 抬眼(说话时眼皮略睁过neutral, 强度越大越睁)
EYELID_PHASIC_GAIN = 0.8           # 音频强度上升瞬间 -> 额外抬眼(仿说话起音瞬间)
EYELID_OPEN_MAX_C = 0.35           # 抬眼上限 c=-0.35(略睁过neutral, 不到怒视)
EYELID_BASE_TAU = 0.22             # 眼皮开合基线平滑


def apply_eyelids(
    commands: np.ndarray,
    times: np.ndarray,
    speech_activity: np.ndarray | None = None,
    seed: int = 20260629,
    blink: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """眼皮策略 = 开合基线 + 眨眼。
    静默>10s: 眼皮耷拉到~2/3闭(疲惫睡着)并缓慢微动; 音频来: 抬眼皮, 强度上升瞬间额外略抬;
    眨眼叠加(取更闭者)。双眼皮同步门保证一起动。"""
    out = commands.astype(np.float32).copy()
    n = len(out)
    fps = _infer_fps(times)
    j9, j10 = CHANNEL_NAMES.index("S9"), CHANNEL_NAMES.index("S10")
    report: dict[str, Any] = {"blinks": 0, "by_type": {}, "fatigue_frames": 0}
    if n <= 0:
        return commands.astype(np.uint8), report
    rng = np.random.default_rng(int(seed))
    act = np.asarray(speech_activity, dtype=np.float32) if speech_activity is not None else np.zeros((n,), dtype=np.float32)
    if len(act) < n:
        act = np.pad(act, (0, n - len(act)), mode="edge")
    act = np.clip(act, 0.0, 1.0)

    # 1) 眼皮开合基线 c_base: 静默疲惫耷拉+微动 / 音频抬眼(强度上升沿略抬)
    micro = _ou(n, fps, EYELID_FATIGUE_MICRO_C, EYELID_FATIGUE_MICRO_TAU, rng)
    c_base = np.zeros((n,), dtype=np.float32)
    cb = EYELID_REST_C
    silence = 0
    a_prev = 0.0
    alpha = 1.0 - math.exp(-1.0 / max(EYELID_BASE_TAU * fps, 1e-6))
    for i in range(n):
        a = float(act[i])
        silence = silence + 1 if a < SILENCE_ACT_THRESHOLD else 0
        if silence / fps > EYELID_FATIGUE_SILENCE_SEC:
            target = EYELID_FATIGUE_C + float(micro[i])  # 疲惫耷拉 + 微动
            report["fatigue_frames"] += 1
        else:
            # 音频期: 平时略闭, 强度高->持续略睁, 强度上升瞬间额外抬(允许略睁过 neutral, c<0)
            target = EYELID_REST_C * (1.0 - a) - EYELID_OPEN_GAIN * a - EYELID_PHASIC_GAIN * max(a - a_prev, 0.0)
        cb += (target - cb) * alpha
        c_base[i] = min(max(cb, -EYELID_OPEN_MAX_C), 1.0)
        a_prev = a

    # 2) 眨眼叠加在基线上: 从当前 c_base 闭到眨眼深度 depth(env 0->1->0), 取更闭。
    # 这样抬眼(c_base<0)时眨眼仍从抬眼位闭合, 不会被削平; 疲惫(c_base高)时浅眨不倒睁。
    c = c_base.copy()
    if blink:
        def _rand_blink(drowsy: bool) -> tuple[np.ndarray, float, str]:
            if drowsy:
                # 困倦: slow closure(慢闭慢睁) + 偶尔 prolonged closure(微睡眠长闭)
                if rng.random() < 0.30:
                    cm = float(rng.uniform(280, 380)); om = float(rng.uniform(470, 620))
                    hold = int(rng.uniform(0.7, 1.5) * fps); cpk = float(rng.uniform(0.9, 1.0)); k = "drowsy_long"
                else:
                    cm = float(rng.uniform(220, 320)); om = float(rng.uniform(400, 540))
                    hold = 1; cpk = float(rng.uniform(0.85, 1.0)); k = "drowsy"
            else:
                r = rng.random()
                if r < BLINK_FULL_PROB:
                    cpk = float(rng.uniform(*BLINK_DEPTH_FULL)); k = "full"
                elif r < BLINK_FULL_PROB + BLINK_HALF_PROB:
                    cpk = float(rng.uniform(*BLINK_DEPTH_HALF)); k = "half"
                else:
                    cpk = float(rng.uniform(*BLINK_DEPTH_TWOTHIRD)); k = "twothird"
                cm = float(rng.uniform(*BLINK_CLOSE_MS_RANGE)); om = float(rng.uniform(*BLINK_OPEN_MS_RANGE))
                hold = 1 if cpk > 0.8 else 0
            env = blink_shape(fps, cm, om, hold, 1.0)  # 0->1->0 包络
            return env, cpk, k
        fr = int(rng.uniform(0.8, 1.8) * fps)
        while fr < n - 3:
            drowsy = c_base[fr] > 0.4  # 耷拉(疲惫)态: 慢眨 + 偶尔长闭
            env, depth, k = _rand_blink(drowsy)
            for kk in range(len(env)):
                i = fr + kk
                if i < n:
                    blink_c = c_base[i] + max(0.0, depth - c_base[i]) * float(env[kk])
                    c[i] = max(c[i], blink_c)
            report["blinks"] += 1
            report["by_type"][k] = report["by_type"].get(k, 0) + 1
            a = float(act[min(fr, n - 1)])
            lo, hi = (5.0, 8.5) if drowsy else ((2.0, 3.5) if a > SILENCE_ACT_THRESHOLD else (3.5, 5.5))  # 困倦眨眼频率低
            fr += int(rng.uniform(lo, hi) * fps)

    # 3) 映射到 S9/S10
    for i in range(n):
        s9, s10 = eyelid_servo(float(c[i]))
        out[i, j9] = s9
        out[i, j10] = s10

    rounded = np.rint(out).astype(np.int16)
    for ch in ("S9", "S10"):
        spec = SERVO_SPECS[ch]
        jj = CHANNEL_NAMES.index(ch)
        rounded[:, jj] = np.clip(rounded[:, jj], spec.soft_min, spec.soft_max)
    for i in range(1, n):
        c9 = rounded[i, j9] != rounded[i - 1, j9]
        c10 = rounded[i, j10] != rounded[i - 1, j10]
        if c9 and not c10:
            rounded[i, j9] = rounded[i - 1, j9]
        elif c10 and not c9:
            rounded[i, j10] = rounded[i - 1, j10]
    report["c_base_range"] = [float(c_base.min()), float(c_base.max())]
    return rounded.astype(np.uint8), report


def _self_test() -> int:
    """生成假 timeline（前后静音、中间说话），跑视线，检查软限位/范围/边界。"""
    fps = 50.0
    n = 300
    times = np.arange(n, dtype=np.float32) / fps
    neutral = np.asarray([SERVO_SPECS[c].neutral for c in CHANNEL_NAMES], dtype=np.uint8)
    commands = np.tile(neutral, (n, 1))
    speech_activity = np.zeros((n,), dtype=np.float32)
    speech_activity[60:220] = 1.0  # 中间说话段；前后静音(后段>1.5s会触发思考看开)
    out, report = apply_eye_gaze(commands, times, speech_activity, seed=1)

    print("=== eye_gaze 自测 ===")
    print(f"frames={report['frames']} fps={report['fps']:.0f}")
    print(f"theta(上下)范围 {report['theta_deg']['min']:+.1f}..{report['theta_deg']['max']:+.1f}° "
          f"psi(左右)范围 {report['psi_deg']['min']:+.1f}..{report['psi_deg']['max']:+.1f}°")
    ok = True
    for c in EYE_CHANNELS:
        sr = report["servo_range"][c]
        within = sr["soft"][0] <= sr["min"] and sr["max"] <= sr["soft"][1]
        ok = ok and within
        print(f"  {c}: 实际[{sr['min']},{sr['max']}] 软限位{sr['soft']} {'✓' if within else '✗超限'}")
    # 静音段眼球应有移动（生命感），首尾应回中心
    moved = int(np.sum(np.any(np.diff(out[:, [CHANNEL_NAMES.index(c) for c in EYE_CHANNELS]].astype(int), axis=0) != 0, axis=1)))
    print(f"  眼球发生变化的帧数={moved}/{n-1}（应>0，说明眼球在动）")
    print(f"  首行S5-S8={[int(out[0, CHANNEL_NAMES.index(c)]) for c in EYE_CHANNELS]} (中心) "
          f"末行={[int(out[-1, CHANNEL_NAMES.index(c)]) for c in EYE_CHANNELS]}")
    print("结果:", "PASS ✓" if ok and moved > 0 else "FAIL ✗")
    return 0 if (ok and moved > 0) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="眼球 IK 视线自测/可视化。")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return _self_test()
    return _self_test()


if __name__ == "__main__":
    raise SystemExit(main())
