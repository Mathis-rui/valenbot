#!/usr/bin/env python3
"""说话状态 - 眼皮脚本（第一步：「睁/抬眼」策略；眨眼稍后做）。

眼皮位置实机标定（2026-06-30）：
- 平时位（说话态 neutral，略抬高 + 左右对齐）: S9=67, S10=100
- 睁最大（抬眼极限）:                          S9=74, S10=85
- 全闭（眨眼用，机器人物理只能半闭）:           S9=25, S10=137   ← 眨眼稍后

睁（抬眼）策略：音频能量大 -> 眼皮持续略睁(tonic)；能量上升瞬间(说话起音) -> 额外抬一下
再回落(phasic，主效果，仿人说话起音抬眼)。抬眼上限=睁最大。双眼皮同步门保证左右一起。
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset_capture.config import CHANNEL_NAMES, SERVO_SPECS

# ---- 眼皮位置标定(实机) ----
EYELID_REST_S9, EYELID_REST_S10 = 67.0, 100.0        # c=0 平时位(略抬高neutral, 左右对齐)
EYELID_OPENMAX_S9, EYELID_OPENMAX_S10 = 74.0, 85.0   # c=-1 睁最大(抬眼极限)
EYELID_CLOSED_S9, EYELID_CLOSED_S10 = 25.0, 137.0    # c=+1 全闭(眨眼用, 稍后)

SILENCE_ACT_THRESHOLD = 0.2

# ---- 睁(抬眼)策略参数（生理依据见文件头/对话）----
# 眉毛/眼睑抬随说话韵律: 句首/重音(起音)处抬, 抬起快、回落慢(保持感), 幅度随强调/能量;
# 能量持续大 -> 持续微睁(注意力联动)。时机比幅度更关键。
EYELID_TONIC_GAIN = 0.0         # (关) 不做"持续微睁": 持续说话时眼皮保持平时位, 只靠起音脉冲抬眼
EYELID_PHASIC_GAIN = 1.7        # 起音/重音(能量上升) -> 抬眼脉冲(唯一效果, 开口那一下明显抬一下)
EYELID_ENERGY_TAU = 0.28        # 能量包络(tonic基线 + 检测瞬时上升=起音)
EYELID_ATTACK_TAU = 0.13        # 抬眼上升(快, ~130ms, 眉毛/眼睑抬起速度)
EYELID_RELEASE_TAU = 0.20       # 抬眼回落(中速, 比抬慢=保持感, 总回落~500ms)
EYELID_OPEN_MAX_C = 1.0         # 抬眼上限(c=-1=睁最大)


def eyelid_servo(c: float) -> tuple[float, float]:
    """眼皮开合度 c -> (S9右, S10左)。
    c=0=平时位(67/100), c<0=往睁(抬眼, 极限-1=74/85), c>0=往闭(+1=全闭25/137, 眨眼用)。左右对齐。"""
    cc = float(np.clip(c, -1.0, 1.0))
    if cc < 0.0:
        return (
            EYELID_REST_S9 + (EYELID_OPENMAX_S9 - EYELID_REST_S9) * (-cc),
            EYELID_REST_S10 + (EYELID_OPENMAX_S10 - EYELID_REST_S10) * (-cc),
        )
    return (
        EYELID_REST_S9 + (EYELID_CLOSED_S9 - EYELID_REST_S9) * cc,
        EYELID_REST_S10 + (EYELID_CLOSED_S10 - EYELID_REST_S10) * cc,
    )


def _infer_fps(times: np.ndarray, default: float = 50.0) -> float:
    if len(times) < 2:
        return default
    dt = float(np.median(np.diff(np.asarray(times, dtype=np.float32))))
    return 1.0 / dt if dt > 1e-6 else default


def open_curve(speech_activity: np.ndarray, fps: float) -> np.ndarray:
    """音频能量 -> 眼皮睁度 c_open(<=0, 抬眼)。
    只用 phasic = 起音/重音(能量瞬时高于慢包络)抬眼脉冲; 持续说话回平时位(tonic 已关)。
    抬眼快(attack ~130ms)、回落慢(release ~500ms, 保持感), 仿开口起音那一下明显抬眼。"""
    a = np.clip(np.asarray(speech_activity, dtype=np.float32).reshape(-1), 0.0, 1.0)
    n = len(a)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    # 能量包络(慢): tonic 基线 + 检测瞬时上升(起音/重音)
    ew = math.exp(-1.0 / max(EYELID_ENERGY_TAU * fps, 1e-6))
    env = np.zeros((n,), dtype=np.float32)
    s = float(a[0])
    for i in range(n):
        s = ew * s + (1.0 - ew) * float(a[i])
        env[i] = s
    phasic = np.maximum(a - env, 0.0)  # 瞬时高于包络 = 起音/重音上升
    target = -(EYELID_TONIC_GAIN * env + EYELID_PHASIC_GAIN * phasic)  # 负 = 睁
    # 不对称平滑：更睁(抬眼)用快 attack；回升(回落)用慢 release(保持感)
    att = 1.0 - math.exp(-1.0 / max(EYELID_ATTACK_TAU * fps, 1e-6))
    rel = 1.0 - math.exp(-1.0 / max(EYELID_RELEASE_TAU * fps, 1e-6))
    c_open = np.zeros((n,), dtype=np.float32)
    c = 0.0
    for i in range(n):
        t = float(target[i])
        c += (t - c) * (att if t < c else rel)  # t<c=更睁=抬(快); 否则回落(慢)
        c_open[i] = max(c, -EYELID_OPEN_MAX_C)
    return c_open


# ---- 眨眼（说话态：只全眨 full + 半眨 half；半眨更快、下去(闭)比上去(睁)快）----
BLINK_INTERVAL = (2.0, 3.6)          # 说话眨眼间隔(秒)
BLINK_FULL_PROB = 0.4                # 全眨 40% / 半眨 60%
BLINK_FULL_DEPTH = (0.9, 1.0)        # 全眨: 闭到全闭附近
BLINK_FULL_CLOSE_MS = (150.0, 195.0)  # 全眨: 快闭
BLINK_FULL_OPEN_MS = (300.0, 360.0)   # 全眨: 慢睁
BLINK_HALF_DEPTH = (0.40, 0.52)      # 半眨: 闭到半闭(视觉~1/2-2/3)
BLINK_HALF_CLOSE_MS = (70.0, 100.0)   # 半眨: 下去(闭)更快
BLINK_HALF_OPEN_MS = (120.0, 175.0)   # 半眨: 上去(睁)比下去慢点, 但整体比全眨快


def blink_shape(fps: float, close_ms: float, open_ms: float, strength: float = 1.0) -> np.ndarray:
    """眨眼闭合度包络 0→1→0：钟形闭合(接近最闭减速轻柔) + 慢睁长尾。"""
    nc = max(2, round(close_ms / 1000.0 * fps))
    no = max(3, round(open_ms / 1000.0 * fps))
    tc = np.linspace(0.0, 1.0, nc)
    close = tc * tc * (3.0 - 2.0 * tc)
    openp = (1.0 - np.linspace(0.0, 1.0, no)) ** 1.8
    return (np.concatenate([close, openp]) * float(strength)).astype(np.float32)


def apply_eyelids(
    commands: np.ndarray,
    times: np.ndarray,
    speech_activity: np.ndarray | None = None,
    seed: int = 20260629,
    blink: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """说话态眼皮 = 平时位 + 音频睁(抬眼) + 眨眼(全眨/半眨)。双眼皮同步门。"""
    out = commands.astype(np.float32).copy()
    n = len(out)
    fps = _infer_fps(times)
    j9, j10 = CHANNEL_NAMES.index("S9"), CHANNEL_NAMES.index("S10")
    report: dict[str, Any] = {"frames": int(n)}
    if n <= 0:
        return commands.astype(np.uint8), report
    act = np.asarray(speech_activity, dtype=np.float32) if speech_activity is not None else np.zeros((n,), dtype=np.float32)
    if len(act) < n:
        act = np.pad(act, (0, n - len(act)), mode="edge")
    act = np.clip(act, 0.0, 1.0)

    c_open = open_curve(act, fps)  # <=0 抬眼
    c = c_open.copy()
    report["by_type"] = {}
    if blink:
        rng = np.random.default_rng(int(seed))
        fr = int(rng.uniform(0.8, 1.8) * fps)
        while fr < n - 3:
            if rng.random() < BLINK_FULL_PROB:
                depth = float(rng.uniform(*BLINK_FULL_DEPTH)); cm = float(rng.uniform(*BLINK_FULL_CLOSE_MS)); om = float(rng.uniform(*BLINK_FULL_OPEN_MS)); k = "full"
            else:
                depth = float(rng.uniform(*BLINK_HALF_DEPTH)); cm = float(rng.uniform(*BLINK_HALF_CLOSE_MS)); om = float(rng.uniform(*BLINK_HALF_OPEN_MS)); k = "half"
            env = blink_shape(fps, cm, om, 1.0)
            for kk in range(len(env)):  # 眨眼从当前(可能抬眼)位闭到 depth, 取更闭
                i = fr + kk
                if i < n:
                    blink_c = c_open[i] + max(0.0, depth - c_open[i]) * float(env[kk])
                    c[i] = max(c[i], blink_c)
            report["by_type"][k] = report["by_type"].get(k, 0) + 1
            fr += int(rng.uniform(*BLINK_INTERVAL) * fps)
    for i in range(n):
        s9, s10 = eyelid_servo(float(c[i]))
        out[i, j9] = s9
        out[i, j10] = s10

    rounded = np.rint(out).astype(np.int16)
    for ch in ("S9", "S10"):
        spec = SERVO_SPECS[ch]
        jj = CHANNEL_NAMES.index(ch)
        rounded[:, jj] = np.clip(rounded[:, jj], spec.soft_min, spec.soft_max)
    # 双眼皮同步门：某帧只有一只眼皮变了就回退前帧，保证两眼皮一起动
    for i in range(1, n):
        c9 = rounded[i, j9] != rounded[i - 1, j9]
        c10 = rounded[i, j10] != rounded[i - 1, j10]
        if c9 and not c10:
            rounded[i, j9] = rounded[i - 1, j9]
        elif c10 and not c9:
            rounded[i, j10] = rounded[i - 1, j10]
    report["c_open_range"] = [float(c.min()), float(c.max())]
    report["rest"] = [int(EYELID_REST_S9), int(EYELID_REST_S10)]
    report["openmax"] = [int(EYELID_OPENMAX_S9), int(EYELID_OPENMAX_S10)]
    return rounded.astype(np.uint8), report


def _self_test() -> int:
    """音频强弱交替, 检查平时位/抬眼/同步。"""
    fps = 50.0
    n = int(16 * fps)
    times = np.arange(n, dtype=np.float32) / fps
    neutral = np.asarray([SERVO_SPECS[c].neutral for c in CHANNEL_NAMES], dtype=np.uint8)
    commands = np.tile(neutral, (n, 1))
    act = np.zeros((n,), dtype=np.float32)
    for a, b in [(2.5, 5), (7.5, 10), (12.5, 15)]:
        act[int(a * fps):int(b * fps)] = 0.95
    out, rep = apply_eyelids(commands, times, act)
    j9 = CHANNEL_NAMES.index("S9"); j10 = CHANNEL_NAMES.index("S10")
    desync = sum(1 for i in range(1, n) if (out[i, j9] != out[i - 1, j9]) != (out[i, j10] != out[i - 1, j10]))
    print("=== eyelid 睁策略 自测 ===")
    print(f"平时位(能量0): S9={out[0, j9]} S10={out[0, j10]} (应 67/100)")
    for a, b, lab in [(0, 2, "弱(平时)"), (2.5, 5, "强(抬眼)")]:
        s9 = out[int(a * fps):int(b * fps), j9]
        print(f"  {lab}: S9={int(np.median(s9))} (平时67; 抬眼往74)")
    print(f"c_open范围={[round(x,2) for x in rep['c_open_range']]} (负=睁) 双眼皮单动={desync}")
    print("结果:", "PASS" if desync == 0 else "FAIL")
    return 0 if desync == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="说话态眼皮(睁策略)自测。")
    parser.add_argument("--self-test", action="store_true")
    parser.parse_args()
    return _self_test()


if __name__ == "__main__":
    raise SystemExit(main())
