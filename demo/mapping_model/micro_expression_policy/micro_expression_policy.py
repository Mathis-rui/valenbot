#!/usr/bin/env python3
"""Hand-written upper-face micro-expression overlay for demo timelines."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runtime_core.hardware_config import CHANNEL_NAMES, SERVO_SPECS, neutral_command
from mapping_model.lower_mapping.runtime import audio_energy, command_summary, write_commands_csv, write_json


EYEBALL_CHANNELS = ("S5", "S6", "S7", "S8")
EYELID_CHANNELS = ("S9", "S10")
BROW_CHANNELS = ("S1", "S2", "S3", "S4")


def _idx(channel: str) -> int:
    return CHANNEL_NAMES.index(channel)


def _neutral(channel: str) -> float:
    return float(SERVO_SPECS[channel].neutral)


def _toward(channel: str, direction: str, fraction: float) -> float:
    spec = SERVO_SPECS[channel]
    f = float(np.clip(fraction, 0.0, 1.0))
    if direction == "max":
        return float(spec.neutral) + f * max(float(spec.soft_max - spec.neutral), 0.0)
    if direction == "min":
        return float(spec.neutral) - f * max(float(spec.neutral - spec.soft_min), 0.0)
    raise ValueError(f"unknown direction: {direction}")


def _blend(current: np.ndarray, target: float, amount: np.ndarray) -> np.ndarray:
    return current + (float(target) - current) * amount.astype(np.float32)


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values.astype(np.float32)
    if window % 2 == 0:
        window += 1
    pad = window // 2
    kernel = np.ones((window,), dtype=np.float32) / float(window)
    padded = np.pad(values.astype(np.float32), (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _gate_to_timeline(gate_30fps: np.ndarray, times: np.ndarray, audio_offset_sec: float, fps: float = 50.0) -> np.ndarray:
    if len(times) <= 0:
        return np.zeros((0,), dtype=np.float32)
    if gate_30fps.size == 0:
        return np.ones((len(times),), dtype=np.float32)
    in_times = np.arange(len(gate_30fps), dtype=np.float32) / 30.0 + float(audio_offset_sec)
    out_times = np.asarray(times, dtype=np.float32)
    out = np.interp(out_times, in_times, gate_30fps.astype(np.float32), left=0.0, right=0.0)
    return _smooth(np.clip(out, 0.0, 1.0), 7)


def _blink_curve(length: int, close_strength: float) -> np.ndarray:
    if length <= 1:
        return np.asarray([close_strength], dtype=np.float32)
    x = np.linspace(0.0, 1.0, length, dtype=np.float32)
    curve = np.sin(np.pi * x)
    return np.clip(curve * float(close_strength), 0.0, 1.0).astype(np.float32)


def _blink_events(rows: int, fps: float, seed: int, enabled: bool) -> list[dict[str, Any]]:
    if not enabled or rows <= 0:
        return []
    rng = random.Random(int(seed))
    events: list[dict[str, Any]] = []
    frame = int(round(rng.uniform(0.8, 1.8) * fps))
    while frame < rows - 8:
        kind = rng.choice(["full", "half", "soft", "slow"])
        if kind == "full":
            length = rng.randint(6, 9)
            strength = rng.uniform(0.92, 1.0)
        elif kind == "half":
            length = rng.randint(5, 8)
            strength = rng.uniform(0.45, 0.65)
        elif kind == "slow":
            length = rng.randint(10, 14)
            strength = rng.uniform(0.75, 0.95)
        else:
            length = rng.randint(5, 7)
            strength = rng.uniform(0.28, 0.45)
        events.append({"start": int(frame), "length": int(length), "strength": float(strength), "kind": kind})
        frame += int(round(rng.uniform(2.0, 4.8) * fps))
    return events


def _apply_blink(out: np.ndarray, events: list[dict[str, Any]]) -> None:
    s9 = _idx("S9")
    s10 = _idx("S10")
    s9_closed = float(SERVO_SPECS["S9"].soft_min)
    s10_closed = float(SERVO_SPECS["S10"].soft_max)
    for event in events:
        start = int(event["start"])
        length = int(event["length"])
        end = min(len(out), start + length)
        if end <= start:
            continue
        curve = _blink_curve(end - start, float(event["strength"]))
        out[start:end, s9] = _blend(out[start:end, s9], s9_closed, curve)
        out[start:end, s10] = _blend(out[start:end, s10], s10_closed, curve)


def _emotion_profile(emotion: str) -> dict[str, float]:
    profiles: dict[str, dict[str, float]] = {
        "neutral": {"brow_raise": 0.0, "brow_inner": 0.0, "lid_open": 0.0, "lid_droop": 0.10},
        "friendly": {"brow_raise": 0.16, "brow_inner": 0.05, "lid_open": 0.18, "lid_droop": 0.08},
        "happy": {"brow_raise": 0.22, "brow_inner": 0.08, "lid_open": 0.16, "lid_droop": 0.05},
        "concern": {"brow_raise": 0.07, "brow_inner": 0.18, "lid_open": 0.03, "lid_droop": 0.18},
        "sad": {"brow_raise": 0.02, "brow_inner": 0.14, "lid_open": 0.00, "lid_droop": 0.22},
        "angry": {"brow_raise": 0.00, "brow_inner": 0.06, "lid_open": 0.00, "lid_droop": 0.16},
        "surprise": {"brow_raise": 0.38, "brow_inner": 0.22, "lid_open": 0.42, "lid_droop": 0.02},
    }
    return profiles.get(emotion, profiles["neutral"])


def apply_micro_expression(
    commands: np.ndarray,
    times: np.ndarray,
    speech_gate_30fps: np.ndarray,
    emotion: str = "neutral",
    emotion_strength: float = 0.35,
    blink: bool = True,
    blink_seed: int = 20260629,
    lock_eyeballs: bool = True,
    audio_offset_sec: float = 0.50,
    fps: float = 50.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Overlay safe upper-face micro-expression policy onto an S1-S21 command timeline."""

    out = commands.astype(np.float32).copy()
    neutral = np.asarray(neutral_command(), dtype=np.uint8).reshape(1, -1)
    non_neutral = np.any(commands.astype(np.uint8) != neutral, axis=1)
    if np.any(non_neutral):
        first_active = int(np.where(non_neutral)[0][0])
        last_active = int(np.where(non_neutral)[0][-1])
    else:
        first_active = 0
        last_active = len(out) - 1
    leading_edge = np.arange(len(out)) < first_active
    trailing_edge = np.arange(len(out)) > last_active

    gate = _gate_to_timeline(np.asarray(speech_gate_30fps, dtype=np.float32), np.asarray(times, dtype=np.float32), audio_offset_sec, fps=fps)
    drive = _smooth(gate, 11)
    strength = float(np.clip(emotion_strength, 0.0, 1.0))
    profile = _emotion_profile(emotion)

    if lock_eyeballs:
        for channel in EYEBALL_CHANNELS:
            out[:, _idx(channel)] = _neutral(channel)

    # Speaking opens eyelids slightly; silence lets eyelids droop slightly. This is independent
    # from blink, which is applied later and temporarily overrides the eyelid target.
    speech_amount = np.clip(0.25 + 0.75 * drive, 0.0, 1.0) * (0.35 + strength * 0.65)
    silent_amount = np.clip(1.0 - drive, 0.0, 1.0) * (0.30 + strength * 0.35)
    lid_open = float(profile["lid_open"])
    lid_droop = float(profile["lid_droop"])
    s9_target_open = _toward("S9", "max", 0.12 + lid_open)
    s10_target_open = _toward("S10", "min", 0.12 + lid_open)
    s9_target_droop = _toward("S9", "min", lid_droop)
    s10_target_droop = _toward("S10", "max", lid_droop)
    out[:, _idx("S9")] = _blend(out[:, _idx("S9")], s9_target_droop, silent_amount)
    out[:, _idx("S10")] = _blend(out[:, _idx("S10")], s10_target_droop, silent_amount)
    out[:, _idx("S9")] = _blend(out[:, _idx("S9")], s9_target_open, speech_amount * drive)
    out[:, _idx("S10")] = _blend(out[:, _idx("S10")], s10_target_open, speech_amount * drive)

    brow_raise = float(profile["brow_raise"]) * strength
    brow_inner = float(profile["brow_inner"]) * strength
    brow_amount = np.clip(0.20 + 0.80 * drive, 0.0, 1.0)
    out[:, _idx("S1")] = _blend(out[:, _idx("S1")], _toward("S1", "max", brow_raise), brow_amount)
    out[:, _idx("S2")] = _blend(out[:, _idx("S2")], _toward("S2", "min", brow_raise), brow_amount)
    out[:, _idx("S3")] = _blend(out[:, _idx("S3")], _toward("S3", "max", brow_inner), brow_amount)
    out[:, _idx("S4")] = _blend(out[:, _idx("S4")], _toward("S4", "min", brow_inner), brow_amount)

    events = _blink_events(len(out), fps, blink_seed, blink)
    _apply_blink(out, events)

    # Keep physical startup/shutdown neutral rows untouched. This preserves audio sync
    # and ensures final-neutral in the player is the true hardware neutral command.
    out[leading_edge | trailing_edge] = neutral.astype(np.float32)

    rounded = np.rint(out).astype(np.int16)
    for channel in CHANNEL_NAMES:
        spec = SERVO_SPECS[channel]
        idx = _idx(channel)
        rounded[:, idx] = np.clip(rounded[:, idx], spec.soft_min, spec.soft_max)

    final = rounded.astype(np.uint8)
    report = {
        "emotion": emotion,
        "emotion_strength": strength,
        "lock_eyeballs": bool(lock_eyeballs),
        "audio_offset_sec": float(audio_offset_sec),
        "protected_neutral_edges": {"leading_rows": int(np.sum(leading_edge)), "trailing_rows": int(np.sum(trailing_edge))},
        "blink": bool(blink),
        "blink_seed": int(blink_seed),
        "blink_events": events,
        "speech_gate": {
            "mean": float(np.mean(gate)) if gate.size else 0.0,
            "active_ratio": float(np.mean(gate > 0.05)) if gate.size else 0.0,
        },
        "commands": command_summary(final, list(BROW_CHANNELS + EYEBALL_CHANNELS + EYELID_CHANNELS)),
    }
    return final, report


def _read_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[list[int]] = []
    times: list[float] = []
    transitions: list[bool] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader):
            times.append(float(row.get("time_sec", row_id / 50.0)))
            transitions.append(str(row.get("is_transition", "0")).strip() in {"1", "true", "True"})
            rows.append([int(row[channel]) for channel in CHANNEL_NAMES])
    return np.asarray(rows, dtype=np.uint8), np.asarray(times, dtype=np.float32), np.asarray(transitions, dtype=bool)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apply upper-face micro-expression overlay to an S1-S21 CSV.")
    parser.add_argument("--commands-csv", required=True, type=Path)
    parser.add_argument("--audio-wav", required=True, type=Path)
    parser.add_argument("--out-csv", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--emotion", choices=["neutral", "friendly", "happy", "concern", "sad", "angry", "surprise"], default="neutral")
    parser.add_argument("--emotion-strength", type=float, default=0.35)
    parser.add_argument("--blink", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--blink-seed", type=int, default=20260629)
    parser.add_argument("--lock-eyeballs", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    commands, times, transitions = _read_csv(args.commands_csv)
    _energy, gate, _gate_report = audio_energy(args.audio_wav, frames=max(1, int(round(float(times[-1]) * 30.0))), fps=30.0)
    out, report = apply_micro_expression(
        commands,
        times,
        gate,
        emotion=args.emotion,
        emotion_strength=args.emotion_strength,
        blink=args.blink,
        blink_seed=args.blink_seed,
        lock_eyeballs=args.lock_eyeballs,
    )
    write_commands_csv(args.out_csv, out, times, transitions)
    if args.report:
        write_json(args.report, report)
    print(f"wrote {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
