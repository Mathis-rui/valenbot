#!/usr/bin/env python3
"""Lower-mouth v2 runtime: raw Morpheus BS -> physical MLP -> S1-S21 timeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from mapping_model.lower_mapping.adapter import _activation, project
from mapping_model.lower_mapping.blendshape_names import MORPHEUS_BS_NAMES
from mapping_model.lower_mapping.runtime import (
    _apply_standardizer,
    _device,
    add_padding,
    audio_energy,
    command_summary,
    commands_from_motor_delta,
    feasible_motor_clamp,
    insert_transitions,
    jaw_s19_compensation,
    load_morpheus,
    lower_lip_open_compensation,
    motor_delta_bounds,
    moving_average_2d,
    resample,
    stats,
    window_from_seconds,
    write_commands_csv,
    write_json,
)

from .models import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models/lower_inverse_v3/checkpoint.pt"
DEFAULT_ADAPTER_CONFIG = PROJECT_ROOT / "models/lower_inverse_v3/adapter_config.json"

SEMANTIC_HINT_SCALES = {
    "mouthStretchLeft": 0.10,
    "mouthStretchRight": 0.10,
    "mouthLowerDownLeft": 0.05,
    "mouthUpperUpLeft": 0.04,
    "mouthUpperUpRight": 0.04,
    "mouthFrownLeft": 0.025,
    "mouthFrownRight": 0.025,
}


def _feature_activation(raw: np.ndarray, adapter_config: dict[str, Any], name: str) -> np.ndarray:
    if name not in MORPHEUS_BS_NAMES:
        return np.zeros((raw.shape[0],), dtype=np.float32)
    item = adapter_config.get("features", {}).get(name)
    if not item:
        return np.zeros((raw.shape[0],), dtype=np.float32)
    pos = item.get("positive", {})
    idx = MORPHEUS_BS_NAMES.index(name)
    return _activation(
        raw[:, idx],
        float(pos.get("morpheus_deadzone", 0.01)),
        float(pos.get("morpheus_high", 1.0)),
        float(pos.get("gamma", 1.0)),
    )


def adapter_target_v2(
    raw: np.ndarray,
    adapter_config: dict[str, Any],
    bs_names: list[str],
    semantic_hint_gain: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    outputs, _weak = project(adapter_config, raw)
    target = np.zeros((raw.shape[0], len(bs_names)), dtype=np.float32)
    for idx, name in enumerate(bs_names):
        if name in outputs:
            target[:, idx] = outputs[name].astype(np.float32)

    hint_report: dict[str, Any] = {}
    for name, scale in SEMANTIC_HINT_SCALES.items():
        if name not in bs_names:
            continue
        bs_idx = bs_names.index(name)
        old_max = float(np.max(target[:, bs_idx])) if len(target) else 0.0
        hint = _feature_activation(raw, adapter_config, name) * float(scale) * float(semantic_hint_gain)
        target[:, bs_idx] = np.maximum(target[:, bs_idx], hint.astype(np.float32))
        hint_report[name] = {
            "scale": float(scale),
            "old_max": old_max,
            "new_max": float(np.max(target[:, bs_idx])) if len(target) else 0.0,
        }
    return target.astype(np.float32), hint_report


def load_checkpoint(path: Path, device: torch.device) -> tuple[dict[str, Any], torch.nn.Module]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    dropout = float(checkpoint.get("run_config", {}).get("dropout", 0.0))
    output_constraint = checkpoint.get("output_constraint") or checkpoint.get("run_config", {}).get("output_constraint")
    if not output_constraint:
        raise ValueError(f"v2 checkpoint has no output_constraint: {path}")
    model = build_model(
        str(checkpoint["arch"]),
        int(checkpoint["input_dim"]),
        int(checkpoint["output_dim"]),
        dropout=dropout,
        output_lower=output_constraint["lower"],
        output_upper=output_constraint["upper"],
    ).to(device)
    state = checkpoint.get("model_state") or checkpoint.get("model_state_dict")
    if state is None:
        raise ValueError(f"Checkpoint has no model_state: {path}")
    model.load_state_dict(state)
    model.eval()
    return checkpoint, model


def predict_motor_delta(
    target: np.ndarray,
    checkpoint: dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
) -> np.ndarray:
    x = _apply_standardizer(target, checkpoint["standardizer"])
    with torch.no_grad():
        pred = model(torch.from_numpy(x).to(device)).cpu().numpy().astype(np.float32)
    return np.clip(pred, -1.0, 1.0)


def _rate_limit_1d(values: np.ndarray, max_rise: float, max_fall: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(values) <= 1:
        return values.copy()
    out = values.copy()
    max_rise = max(float(max_rise), 0.0)
    max_fall = max(float(max_fall), 0.0)
    for idx in range(1, len(out)):
        diff = float(out[idx] - out[idx - 1])
        if diff > max_rise:
            out[idx] = out[idx - 1] + max_rise
        elif diff < -max_fall:
            out[idx] = out[idx - 1] - max_fall
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _shape_open_curve(
    values: np.ndarray,
    speech_gate: np.ndarray,
    gamma: float,
    activation_threshold: float,
    floor: float,
    knee: float,
    high_ratio: float,
    cap: float,
    max_rise: float,
    max_fall: float,
) -> np.ndarray:
    open_value = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    gate = np.clip(np.asarray(speech_gate, dtype=np.float32).reshape(-1), 0.0, 1.0)
    if len(gate) != len(open_value):
        gate = np.ones_like(open_value, dtype=np.float32)

    active = open_value >= float(activation_threshold)
    shaped = np.power(open_value, max(float(gamma), 1e-3)).astype(np.float32)
    floor_value = float(floor) * gate
    shaped = np.where(active, np.maximum(shaped, floor_value), open_value)

    knee = float(knee)
    high_ratio = np.clip(float(high_ratio), 0.0, 1.0)
    above = shaped > knee
    shaped = np.where(above, knee + (shaped - knee) * high_ratio, shaped)
    shaped = np.minimum(shaped, float(cap))
    return _rate_limit_1d(shaped, max_rise=max_rise, max_fall=max_fall)


def shape_mouth_open_dynamics(
    motor_delta: np.ndarray,
    motor_channels: list[str],
    speech_gate: np.ndarray,
    enabled: bool = True,
    gamma: float = 1.0,
    activation_threshold: float = 0.05,
    floor: float = 0.14,
    knee: float = 1.0,
    high_ratio: float = 1.0,
    cap: float = 1.0,
    max_rise: float = 1.0,
    max_fall: float = 1.0,
    lower_lip_sync: float = 0.72,
) -> tuple[np.ndarray, dict[str, Any]]:
    report: dict[str, Any] = {
        "enabled": bool(enabled),
        "gamma": float(gamma),
        "activation_threshold": float(activation_threshold),
        "floor": float(floor),
        "knee": float(knee),
        "high_ratio": float(high_ratio),
        "cap": float(cap),
        "max_rise": float(max_rise),
        "max_fall": float(max_fall),
        "lower_lip_sync": float(lower_lip_sync),
    }
    if not enabled:
        report["reason"] = "disabled"
        return motor_delta, report
    required = {"S17", "S18", "S19"}
    if not required.issubset(set(motor_channels)):
        report["reason"] = f"missing channels: {sorted(required - set(motor_channels))}"
        return motor_delta, report

    out = motor_delta.astype(np.float32).copy()
    s17 = motor_channels.index("S17")
    s18 = motor_channels.index("S18")
    s19 = motor_channels.index("S19")

    s19_open_before = np.clip(-out[:, s19], 0.0, 1.0)
    s19_open_after = _shape_open_curve(
        s19_open_before,
        speech_gate,
        gamma=gamma,
        activation_threshold=activation_threshold,
        floor=floor,
        knee=knee,
        high_ratio=high_ratio,
        cap=cap,
        max_rise=max_rise,
        max_fall=max_fall,
    )
    out[:, s19] = -s19_open_after

    lip_floor = s19_open_after * float(lower_lip_sync)
    for channel_idx in (s17, s18):
        before = np.clip(out[:, channel_idx], 0.0, 1.0)
        shaped = _shape_open_curve(
            before,
            speech_gate,
            gamma=max(float(gamma), 0.86),
            activation_threshold=activation_threshold,
            floor=0.0,
            knee=knee,
            high_ratio=min(0.75, float(high_ratio) + 0.20),
            cap=cap,
            max_rise=max_rise,
            max_fall=max_fall,
        )
        out[:, channel_idx] = np.clip(np.maximum(shaped, lip_floor), 0.0, cap)

    report.update(
        {
            "reason": "applied",
            "mode": "raise_small_open_only_s17_s18_s19",
            "s19_open_before": stats(s19_open_before),
            "s19_open_after": stats(s19_open_after),
            "s17_before": stats(motor_delta[:, s17]),
            "s17_after": stats(out[:, s17]),
            "s18_before": stats(motor_delta[:, s18]),
            "s18_after": stats(out[:, s18]),
            "changed_abs": stats(np.abs(out - motor_delta)),
        }
    )
    return out.astype(np.float32), report


def shape_mouth_corner_dynamics(
    motor_delta: np.ndarray,
    motor_channels: list[str],
    raw_bs: np.ndarray,
    adapter_config: dict[str, Any],
    speech_gate: np.ndarray,
    enabled: bool = False,
    stretch_gain: float = 0.20,
    gamma: float = 0.90,
    activation_threshold: float = 0.08,
) -> tuple[np.ndarray, dict[str, Any]]:
    report: dict[str, Any] = {
        "enabled": bool(enabled),
        "stretch_gain": float(stretch_gain),
        "gamma": float(gamma),
        "activation_threshold": float(activation_threshold),
    }
    if not enabled:
        report["reason"] = "disabled"
        return motor_delta, report

    required = {"S14", "S16"}
    if not required.issubset(set(motor_channels)):
        report["reason"] = f"missing channels: {sorted(required - set(motor_channels))}"
        return motor_delta, report

    gate = np.clip(np.asarray(speech_gate, dtype=np.float32).reshape(-1), 0.0, 1.0)
    if len(gate) != len(motor_delta):
        gate = np.ones((len(motor_delta),), dtype=np.float32)

    def weighted_activation(name: str, weight: float) -> np.ndarray:
        return _feature_activation(raw_bs, adapter_config, name) * float(weight)

    left_drive = np.maximum.reduce(
        [
            weighted_activation("mouthStretchLeft", 1.0),
            weighted_activation("mouthDimpleLeft", 0.65),
            weighted_activation("mouthSmileLeft", 0.35),
        ]
    )
    right_drive = np.maximum.reduce(
        [
            weighted_activation("mouthStretchRight", 1.0),
            weighted_activation("mouthDimpleRight", 0.65),
            weighted_activation("mouthSmileRight", 0.35),
        ]
    )
    # Speech is mostly symmetric; blend in a shared drive so side naming mismatches do not erase the motion.
    shared = 0.5 * (left_drive + right_drive)
    left_drive = np.maximum(left_drive, shared * 0.75)
    right_drive = np.maximum(right_drive, shared * 0.75)

    left_drive_raw = np.clip(left_drive, 0.0, 1.0).astype(np.float32)
    right_drive_raw = np.clip(right_drive, 0.0, 1.0).astype(np.float32)

    gamma = max(float(gamma), 1e-3)
    threshold = np.clip(float(activation_threshold), 0.0, 0.98)
    denom = max(1.0 - threshold, 1e-6)
    left_drive = np.power(np.clip((left_drive_raw - threshold) / denom, 0.0, 1.0), gamma).astype(np.float32) * gate
    right_drive = np.power(np.clip((right_drive_raw - threshold) / denom, 0.0, 1.0), gamma).astype(np.float32) * gate

    out = motor_delta.astype(np.float32).copy()
    s14 = motor_channels.index("S14")
    s16 = motor_channels.index("S16")
    before_s14 = out[:, s14].copy()
    before_s16 = out[:, s16].copy()

    gain = max(float(stretch_gain), 0.0)
    out[:, s14] = np.clip(out[:, s14] + left_drive * gain, -1.0, 1.0)
    out[:, s16] = np.clip(out[:, s16] - right_drive * gain, -1.0, 1.0)

    report.update(
        {
            "reason": "applied",
            "mode": "threshold_excess_mouth_stretch_dimple_smile_to_s14_positive_s16_negative",
            "left_drive_raw": stats(left_drive_raw),
            "right_drive_raw": stats(right_drive_raw),
            "left_drive": stats(left_drive),
            "right_drive": stats(right_drive),
            "s14_before": stats(before_s14),
            "s14_after": stats(out[:, s14]),
            "s16_before": stats(before_s16),
            "s16_after": stats(out[:, s16]),
            "changed_abs": stats(np.abs(out - motor_delta)),
        }
    )
    return out.astype(np.float32), report


def generate_lower_timeline(
    raw_bs: np.ndarray,
    audio_wav: Path,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    adapter_config_path: Path = DEFAULT_ADAPTER_CONFIG,
    device_name: str = "auto",
    input_fps: float = 30.0,
    output_fps: float = 50.0,
    target_gain: float = 0.70,
    energy_threshold_ratio: float = 0.03,
    energy_abs_threshold: float = 1e-4,
    motor_output_scale: float = 1.0,
    motor_smooth_sec: float = 0.08,
    post_smooth_sec: float = 0.04,
    max_step_delta: int = 6,
    jaw_s19_enabled: bool = False,
    jaw_s19_gain: float = 2.0,
    lower_lip_enabled: bool = False,
    s17_open_gain: float = 1.05,
    s18_open_gain: float = 1.15,
    semantic_hint_gain: float = 1.0,
    mouth_open_shaping: bool = True,
    mouth_open_gamma: float = 0.85,
    mouth_open_floor: float = 0.40,
    mouth_open_threshold: float = 0.05,
    mouth_open_knee: float = 0.78,
    mouth_open_high_ratio: float = 0.82,
    mouth_open_cap: float = 0.92,
    mouth_open_max_rise: float = 1.0,
    mouth_open_max_fall: float = 1.0,
    lower_lip_sync: float = 0.88,
    mouth_corner_shaping: bool = True,
    mouth_corner_stretch_gain: float = 0.72,
    mouth_corner_gamma: float = 0.58,
    mouth_corner_threshold: float = 0.12,
    prepend_neutral_sec: float = 0.50,
    append_neutral_sec: float = 0.45,
) -> dict[str, Any]:
    device = _device(device_name)
    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    checkpoint, model = load_checkpoint(checkpoint_path, device)
    bs_names = [str(x) for x in checkpoint["bs_names"]]
    motor_channels = [str(x) for x in checkpoint["motor_channels"]]

    target, hint_report = adapter_target_v2(raw_bs, adapter_config, bs_names, semantic_hint_gain)
    energy, gate, gate_report = audio_energy(audio_wav, raw_bs.shape[0], input_fps, energy_threshold_ratio, energy_abs_threshold)
    target = (target * gate.reshape(-1, 1) * float(target_gain)).astype(np.float32)

    motor_raw = predict_motor_delta(target, checkpoint, model, device)
    motor_raw = np.clip(motor_raw * float(motor_output_scale), -1.0, 1.0).astype(np.float32)
    motor_comp, jaw_delta, jaw_report = jaw_s19_compensation(
        motor_raw,
        target,
        adapter_config,
        bs_names,
        motor_channels,
        target_gain,
        jaw_s19_gain,
        jaw_s19_enabled,
    )
    motor_comp, lip_report = lower_lip_open_compensation(motor_comp, motor_channels, lower_lip_enabled, s17_open_gain, s18_open_gain)
    motor_shaped, mouth_shape_report = shape_mouth_open_dynamics(
        motor_comp,
        motor_channels,
        gate,
        enabled=mouth_open_shaping,
        gamma=mouth_open_gamma,
        activation_threshold=mouth_open_threshold,
        floor=mouth_open_floor,
        knee=mouth_open_knee,
        high_ratio=mouth_open_high_ratio,
        cap=mouth_open_cap,
        max_rise=mouth_open_max_rise,
        max_fall=mouth_open_max_fall,
        lower_lip_sync=lower_lip_sync,
    )
    motor_corner, mouth_corner_report = shape_mouth_corner_dynamics(
        motor_shaped,
        motor_channels,
        raw_bs,
        adapter_config,
        gate,
        enabled=mouth_corner_shaping,
        stretch_gain=mouth_corner_stretch_gain,
        gamma=mouth_corner_gamma,
        activation_threshold=mouth_corner_threshold,
    )
    motor_clamped, clamp_report_30 = feasible_motor_clamp(motor_corner, motor_channels, True)
    motor_30 = moving_average_2d(motor_clamped, window_from_seconds(motor_smooth_sec, input_fps))
    motor_out, output_times = resample(motor_30, input_fps, output_fps)
    motor_out = moving_average_2d(motor_out, window_from_seconds(post_smooth_sec, output_fps))
    motor_out = np.clip(motor_out, -1.0, 1.0)
    motor_out, clamp_report_out = feasible_motor_clamp(motor_out, motor_channels, True)

    commands = commands_from_motor_delta(motor_out, motor_channels)
    padded, padded_times = add_padding(commands, output_times, output_fps, prepend_neutral_sec, append_neutral_sec)
    timeline, timeline_times, transitions = insert_transitions(padded, padded_times, max_step_delta)

    return {
        "commands": timeline,
        "times": timeline_times,
        "transitions": transitions,
        "raw_bs": raw_bs.astype(np.float32),
        "target": target.astype(np.float32),
        "audio_energy": energy.astype(np.float32),
        "speech_gate_30fps": gate.astype(np.float32),
        "motor_delta_30fps_raw_mlp": motor_raw.astype(np.float32),
        "jaw_s19_delta_30fps": jaw_delta.astype(np.float32),
        "motor_delta_output_fps": motor_out.astype(np.float32),
        "motor_channels": motor_channels,
        "bs_names": bs_names,
        "summary": {
            "runtime_model_version": "lower_mouth_v2_mouth_primitives_physical",
            "checkpoint": str(checkpoint_path),
            "adapter_config": str(adapter_config_path),
            "device": str(device),
            "input_frames": int(raw_bs.shape[0]),
            "input_fps": float(input_fps),
            "output_fps": float(output_fps),
            "target_gain": float(target_gain),
            "semantic_hint_gain": float(semantic_hint_gain),
            "semantic_hint_report": hint_report,
            "motor_output_scale": float(motor_output_scale),
            "motor_smooth_sec": float(motor_smooth_sec),
            "post_smooth_sec": float(post_smooth_sec),
            "max_step_delta": int(max_step_delta),
            "audio_offset_sec": float(prepend_neutral_sec),
            "audio_gate": gate_report,
            "target_stats": {name: stats(target[:, idx]) for idx, name in enumerate(bs_names)},
            "motor_raw_stats": {name: stats(motor_raw[:, idx]) for idx, name in enumerate(motor_channels)},
            "jaw_s19_compensation": jaw_report,
            "lower_lip_compensation": lip_report,
            "mouth_open_shaping": mouth_shape_report,
            "mouth_corner_shaping": mouth_corner_report,
            "clamp_30fps": clamp_report_30,
            "clamp_output_fps": clamp_report_out,
            "command_summary": command_summary(timeline, motor_channels),
            "motor_delta_bounds": motor_delta_bounds(motor_channels)[2],
        },
    }


__all__ = [
    "DEFAULT_ADAPTER_CONFIG",
    "DEFAULT_CHECKPOINT",
    "adapter_target_v2",
    "generate_lower_timeline",
    "load_morpheus",
    "write_commands_csv",
    "write_json",
]
