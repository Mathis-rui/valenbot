#!/usr/bin/env python3
"""Lower-face runtime: raw Morpheus BS -> lower inverse MLP -> S1-S21 timeline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runtime_core.hardware_config import CHANNEL_NAMES, SERVO_SPECS, neutral_command
from .adapter import project
from .blendshape_names import MORPHEUS_BS_NAMES
from .model import build_model


DEFAULT_CHECKPOINT: Path | None = None
DEFAULT_ADAPTER_CONFIG: Path | None = None
DEFAULT_OUT_ROOT = PROJECT_ROOT / "mapping_model/lower_mapping/reports/runtime"


def _device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def _as_str_list(values: np.ndarray) -> list[str]:
    return [str(x) for x in np.asarray(values).reshape(-1).tolist()]


def _select_npz_morpheus(npz: np.lib.npyio.NpzFile, path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    explicit_keys = [
        "morpheus_bs_raw",
        "morpheus_bs",
        "morpheus_blendshape",
        "morpheus_blendshapes",
        "raw_bs",
        "bs_raw",
        "blendshape_52",
        "blendshapes_52",
        "prediction",
    ]
    for key in explicit_keys:
        if key in npz.files:
            arr = np.asarray(npz[key])
            if arr.ndim == 2 and arr.shape[1] == len(MORPHEUS_BS_NAMES):
                return arr, {"file_type": "npz", "npz_key": key}
            raise ValueError(f"{path}:{key} must be shaped (T, {len(MORPHEUS_BS_NAMES)}), got {arr.shape}")

    if "blendshape" in npz.files and "blendshape_names" in npz.files:
        names = _as_str_list(npz["blendshape_names"])
        arr = np.asarray(npz["blendshape"])
        if names == MORPHEUS_BS_NAMES and arr.ndim == 2 and arr.shape[1] == len(MORPHEUS_BS_NAMES):
            return arr, {"file_type": "npz", "npz_key": "blendshape", "name_check": "morpheus_order"}

    candidates: list[str] = []
    for key in npz.files:
        arr = np.asarray(npz[key])
        if arr.ndim == 2 and arr.shape[1] == len(MORPHEUS_BS_NAMES):
            candidates.append(key)
    if len(candidates) == 1:
        key = candidates[0]
        return np.asarray(npz[key]), {"file_type": "npz", "npz_key": key, "name_check": "single_52d_candidate"}
    if candidates:
        raise ValueError(f"{path} has multiple 52D arrays and no explicit Morpheus key: {candidates}")
    raise ValueError(f"{path} has no Morpheus 52D array. Available keys: {npz.files}")


def load_morpheus(path: Path, nan_policy: str = "interpolate") -> tuple[np.ndarray, dict[str, Any]]:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        raw = loaded
        source_report = {"file_type": "npy"}
    else:
        try:
            raw, source_report = _select_npz_morpheus(loaded, path)
        finally:
            loaded.close()

    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != len(MORPHEUS_BS_NAMES):
        raise ValueError(f"{path} must be shaped (T, {len(MORPHEUS_BS_NAMES)}), got {raw.shape}")

    bad = ~np.isfinite(raw)
    count = int(np.sum(bad))
    report: dict[str, Any] = {**source_report, "nonfinite_count": count, "nan_policy": nan_policy}
    if count == 0:
        return raw, report
    if nan_policy == "error":
        raise ValueError(f"{path} contains {count} non-finite values")

    cleaned = raw.copy()
    x = np.arange(raw.shape[0], dtype=np.float32)
    for col in range(raw.shape[1]):
        values = cleaned[:, col]
        finite = np.isfinite(values)
        if not np.any(finite):
            cleaned[:, col] = 0.0
        elif not np.all(finite):
            cleaned[:, col] = np.interp(x, x[finite], values[finite]).astype(np.float32)
    report["first_nonfinite_frame"] = int(np.where(np.any(bad, axis=1))[0][0])
    return cleaned, report


def audio_energy(
    audio_path: Path,
    frames: int,
    fps: float,
    threshold_ratio: float = 0.03,
    abs_threshold: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    if sf is None or not audio_path.exists():
        energy = np.ones((frames,), dtype=np.float32)
        gate = np.ones((frames,), dtype=np.float32)
        return energy, gate, {"threshold": 0.0, "p95": 1.0, "gate_mean": 1.0, "gate_zero_ratio": 0.0}

    audio, sr = sf.read(audio_path, always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    energy = np.zeros((frames,), dtype=np.float32)
    for i in range(frames):
        start = int(round(i * sr / fps))
        end = int(round((i + 1) * sr / fps))
        chunk = audio[start:end]
        energy[i] = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0

    p95 = float(np.percentile(energy, 95)) if energy.size else 0.0
    threshold = max(float(abs_threshold), float(threshold_ratio) * p95)
    if threshold <= 0:
        gate = np.ones_like(energy)
    else:
        gate = np.clip((energy - threshold) / max(threshold * 2.0, 1e-8), 0.0, 1.0).astype(np.float32)
    return energy, gate, {
        "threshold": float(threshold),
        "p95": float(p95),
        "gate_mean": float(np.mean(gate)),
        "gate_zero_ratio": float(np.mean(gate <= 1e-4)),
    }


def moving_average_2d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values.astype(np.float32)
    if window % 2 == 0:
        window += 1
    pad = window // 2
    kernel = np.ones((window,), dtype=np.float32) / float(window)
    out = np.zeros_like(values, dtype=np.float32)
    for col in range(values.shape[1]):
        padded = np.pad(values[:, col].astype(np.float32), (pad, pad), mode="edge")
        out[:, col] = np.convolve(padded, kernel, mode="valid")
    return out


def window_from_seconds(seconds: float, fps: float) -> int:
    if seconds <= 0:
        return 1
    return max(1, int(round(seconds * fps)))


def load_checkpoint(path: Path, device: torch.device) -> tuple[dict[str, Any], torch.nn.Module]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    dropout = float(checkpoint.get("run_config", {}).get("dropout", 0.0))
    model = build_model(
        str(checkpoint["arch"]),
        int(checkpoint["input_dim"]),
        int(checkpoint["output_dim"]),
        dropout=dropout,
    ).to(device)
    state = checkpoint.get("model_state") or checkpoint.get("model_state_dict")
    if state is None:
        raise ValueError(f"Checkpoint has no model_state: {path}")
    model.load_state_dict(state)
    model.eval()
    return checkpoint, model


def _apply_standardizer(x: np.ndarray, standardizer: dict[str, Sequence[float]]) -> np.ndarray:
    mean = np.asarray(standardizer["mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(standardizer["std"], dtype=np.float32).reshape(1, -1)
    return ((x - mean) / std).astype(np.float32)


def adapter_target(raw: np.ndarray, adapter_config: dict[str, Any], bs_names: list[str]) -> np.ndarray:
    outputs, _weak = project(adapter_config, raw)
    target = np.zeros((raw.shape[0], len(bs_names)), dtype=np.float32)
    for idx, name in enumerate(bs_names):
        if name in outputs:
            target[:, idx] = outputs[name].astype(np.float32)
    return target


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


def motor_delta_bounds(motor_channels: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    lower: list[float] = []
    upper: list[float] = []
    bounds: dict[str, Any] = {}
    for channel in motor_channels:
        spec = SERVO_SPECS[channel]
        negative_span = max(float(spec.neutral - spec.soft_min), 0.0)
        positive_span = max(float(spec.soft_max - spec.neutral), 0.0)
        lo = -1.0 if negative_span > 0.0 else 0.0
        hi = 1.0 if positive_span > 0.0 else 0.0
        lower.append(lo)
        upper.append(hi)
        bounds[channel] = {
            "soft_min": int(spec.soft_min),
            "neutral": int(spec.neutral),
            "soft_max": int(spec.soft_max),
            "delta_lower": lo,
            "delta_upper": hi,
        }
    return np.asarray(lower, dtype=np.float32), np.asarray(upper, dtype=np.float32), bounds


def feasible_motor_clamp(
    motor_delta: np.ndarray,
    motor_channels: list[str],
    enabled: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    lower, upper, bounds = motor_delta_bounds(motor_channels)
    lower_2d = lower.reshape(1, -1)
    upper_2d = upper.reshape(1, -1)
    before = np.asarray(motor_delta, dtype=np.float32)
    invalid_low = before < lower_2d - 1e-6
    invalid_high = before > upper_2d + 1e-6
    after = np.minimum(np.maximum(before, lower_2d), upper_2d).astype(np.float32) if enabled else before.copy()
    changed = np.abs(after - before)
    return after, {
        "enabled": bool(enabled),
        "mode": "clamp_to_physical_feasible_delta_bounds_no_sign_invert",
        "bounds": bounds,
        "invalid_ratio_before": float(np.mean(invalid_low | invalid_high)) if before.size else 0.0,
        "invalid_count_before": int(np.sum(invalid_low | invalid_high)),
        "changed_abs": stats(changed),
    }


def jaw_s19_compensation(
    motor_delta: np.ndarray,
    target: np.ndarray,
    adapter_config: dict[str, Any],
    bs_names: list[str],
    motor_channels: list[str],
    target_gain: float,
    gain: float,
    enabled: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    report: dict[str, Any] = {"enabled": bool(enabled)}
    desired = np.zeros((motor_delta.shape[0],), dtype=np.float32)
    if not enabled:
        report["reason"] = "disabled"
        return motor_delta, desired, report
    if "jawOpen" not in bs_names or "S19" not in motor_channels:
        report["reason"] = "missing_jawOpen_or_S19"
        return motor_delta, desired, report

    jaw_cfg = adapter_config.get("features", {}).get("jawOpen", {})
    robot_target_delta = (
        jaw_cfg.get("positive", {}).get("robot_target_delta")
        or jaw_cfg.get("stats", {}).get("robot_top3_mean")
        or 0.0
    )
    jaw_ref_after_gain = float(robot_target_delta) * max(float(target_gain), 1e-6)
    if jaw_ref_after_gain <= 1e-8:
        report["reason"] = "missing_jawOpen_robot_target_delta"
        return motor_delta, desired, report

    jaw_idx = bs_names.index("jawOpen")
    s19_idx = motor_channels.index("S19")
    before = motor_delta[:, s19_idx].astype(np.float32).copy()
    jaw_target = np.maximum(target[:, jaw_idx].astype(np.float32), 0.0)
    jaw_norm = np.clip(jaw_target / jaw_ref_after_gain, 0.0, 1.0)
    desired = -np.clip(float(gain), 0.0, 2.0) * jaw_norm
    desired = np.clip(desired, -1.0, 0.0).astype(np.float32)

    out = motor_delta.copy()
    out[:, s19_idx] = np.clip(before + desired, -1.0, 1.0)
    report.update(
        {
            "reason": "applied",
            "mode": "add_negative_jawOpen_delta_to_s19",
            "gain": float(gain),
            "jaw_ref_after_gain": float(jaw_ref_after_gain),
            "jaw_target": stats(jaw_target),
            "jaw_norm": stats(jaw_norm),
            "s19_before": stats(before),
            "s19_desired": stats(desired),
            "s19_after": stats(out[:, s19_idx]),
        }
    )
    return out, desired, report


def lower_lip_open_compensation(
    motor_delta: np.ndarray,
    motor_channels: list[str],
    enabled: bool = True,
    s17_gain: float = 1.05,
    s18_gain: float = 1.15,
) -> tuple[np.ndarray, dict[str, Any]]:
    report: dict[str, Any] = {"enabled": bool(enabled), "s17_gain": float(s17_gain), "s18_gain": float(s18_gain)}
    if not enabled:
        report["reason"] = "disabled"
        return motor_delta, report
    required = {"S17", "S18", "S19"}
    if not required.issubset(set(motor_channels)):
        report["reason"] = f"missing channels: {sorted(required - set(motor_channels))}"
        return motor_delta, report

    out = motor_delta.copy()
    s17 = motor_channels.index("S17")
    s18 = motor_channels.index("S18")
    s19 = motor_channels.index("S19")
    open_norm = np.clip(-out[:, s19], 0.0, 1.0).astype(np.float32)
    out[:, s17] = np.maximum(out[:, s17], np.clip(open_norm * float(s17_gain), 0.0, 1.0))
    out[:, s18] = np.maximum(out[:, s18], np.clip(open_norm * float(s18_gain), 0.0, 1.0))
    report.update({"reason": "applied", "mode": "positive_s17_s18_from_negative_s19_open_norm", "open_norm": stats(open_norm)})
    return out, report


def resample(values: np.ndarray, input_fps: float, output_fps: float) -> tuple[np.ndarray, np.ndarray]:
    if output_fps <= 0:
        raise ValueError("output_fps must be positive")
    if output_fps > 50.0 + 1e-6:
        raise ValueError("output_fps is capped at 50 for this runtime policy")
    if len(values) == 0:
        return values.copy(), np.zeros((0,), dtype=np.float32)
    input_times = np.arange(len(values), dtype=np.float32) / float(input_fps)
    duration = len(values) / float(input_fps)
    n_out = max(1, int(np.ceil(duration * output_fps)))
    output_times = np.arange(n_out, dtype=np.float32) / float(output_fps)
    output_times = np.minimum(output_times, input_times[-1])
    out = np.zeros((n_out, values.shape[1]), dtype=np.float32)
    for col in range(values.shape[1]):
        out[:, col] = np.interp(output_times, input_times, values[:, col]).astype(np.float32)
    return out, output_times


def commands_from_motor_delta(motor_delta: np.ndarray, motor_channels: list[str]) -> np.ndarray:
    commands = np.repeat(np.asarray(neutral_command(), dtype=np.float32).reshape(1, -1), len(motor_delta), axis=0)
    for idx, channel in enumerate(motor_channels):
        spec = SERVO_SPECS[channel]
        delta = motor_delta[:, idx].astype(np.float32)
        positive = np.maximum(delta, 0.0) * max(float(spec.soft_max - spec.neutral), 0.0)
        negative = np.minimum(delta, 0.0) * max(float(spec.neutral - spec.soft_min), 0.0)
        value = float(spec.neutral) + positive + negative
        commands[:, CHANNEL_NAMES.index(channel)] = np.clip(np.rint(value), spec.soft_min, spec.soft_max)
    return commands.astype(np.uint8)


def add_padding(
    commands: np.ndarray,
    times: np.ndarray,
    output_fps: float,
    prepend_sec: float,
    append_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    neutral = np.asarray(neutral_command(), dtype=np.uint8).reshape(1, -1)
    pre_n = max(0, int(round(prepend_sec * output_fps)))
    post_n = max(0, int(round(append_sec * output_fps)))
    parts: list[np.ndarray] = []
    time_parts: list[np.ndarray] = []
    if pre_n:
        parts.append(np.repeat(neutral, pre_n, axis=0))
        time_parts.append(np.arange(pre_n, dtype=np.float32) / float(output_fps))
    shifted = times.astype(np.float32) + pre_n / float(output_fps)
    parts.append(commands)
    time_parts.append(shifted)
    if post_n:
        start = float(shifted[-1]) if len(shifted) else pre_n / float(output_fps)
        parts.append(np.repeat(neutral, post_n, axis=0))
        time_parts.append(start + np.arange(1, post_n + 1, dtype=np.float32) / float(output_fps))
    return np.concatenate(parts, axis=0), np.concatenate(time_parts, axis=0)


def insert_transitions(
    commands: np.ndarray,
    times: np.ndarray,
    max_step_delta: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_step_delta <= 0 or len(commands) <= 1:
        return commands, times, np.zeros((len(commands),), dtype=bool)
    rows = [commands[0]]
    row_times = [float(times[0])]
    flags = [False]
    for prev, target, prev_time, target_time in zip(commands[:-1], commands[1:], times[:-1], times[1:]):
        diff = target.astype(np.int16) - prev.astype(np.int16)
        max_abs = int(np.max(np.abs(diff)))
        steps = max(1, int(np.ceil(max_abs / max_step_delta)))
        for step in range(1, steps + 1):
            frac = step / float(steps)
            rows.append(np.rint(prev.astype(np.float32) + diff.astype(np.float32) * frac).astype(np.uint8))
            row_times.append(float(prev_time + (target_time - prev_time) * frac))
            flags.append(step != steps)
    return np.stack(rows, axis=0), np.asarray(row_times, dtype=np.float32), np.asarray(flags, dtype=bool)


def write_commands_csv(path: Path, commands: np.ndarray, times: np.ndarray, transitions: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", "frame", "time_sec", "is_transition", *CHANNEL_NAMES])
        for idx, command in enumerate(commands):
            writer.writerow([idx, idx, f"{float(times[idx]):.6f}", int(bool(transitions[idx])), *[int(v) for v in command]])


def command_summary(commands: np.ndarray, channels: list[str] | None = None) -> dict[str, Any]:
    channels = channels or list(CHANNEL_NAMES)
    out: dict[str, Any] = {}
    for channel in channels:
        idx = CHANNEL_NAMES.index(channel)
        values = commands[:, idx].astype(np.float32)
        spec = SERVO_SPECS[channel]
        out[channel] = {**stats(values), "neutral": int(spec.neutral), "soft_min": int(spec.soft_min), "soft_max": int(spec.soft_max)}
    steps = np.abs(np.diff(commands.astype(np.int16), axis=0)) if len(commands) > 1 else np.zeros((0, 21))
    return {
        "channels": out,
        "max_step": int(np.max(steps)) if steps.size else 0,
        "step_p95": float(np.percentile(np.max(steps, axis=1), 95)) if steps.size else 0.0,
    }


def generate_lower_timeline(
    raw_bs: np.ndarray,
    audio_wav: Path,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT,
    adapter_config_path: Path | None = DEFAULT_ADAPTER_CONFIG,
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
    jaw_s19_enabled: bool = True,
    jaw_s19_gain: float = 2.0,
    lower_lip_enabled: bool = True,
    s17_open_gain: float = 1.05,
    s18_open_gain: float = 1.15,
    prepend_neutral_sec: float = 0.50,
    append_neutral_sec: float = 0.45,
) -> dict[str, Any]:
    if checkpoint_path is None or adapter_config_path is None:
        raise ValueError(
            "legacy lower_mapping runtime has no bundled default model. "
            "Use demo/demo.py for the current lower_inverse_v3 chain, or pass archived v1/strong paths explicitly."
        )
    device = _device(device_name)
    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    checkpoint, model = load_checkpoint(checkpoint_path, device)
    bs_names = [str(x) for x in checkpoint["bs_names"]]
    motor_channels = [str(x) for x in checkpoint["motor_channels"]]

    target = adapter_target(raw_bs, adapter_config, bs_names)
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
    motor_clamped, clamp_report_30 = feasible_motor_clamp(motor_comp, motor_channels, True)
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
            "checkpoint": str(checkpoint_path),
            "adapter_config": str(adapter_config_path),
            "device": str(device),
            "input_frames": int(raw_bs.shape[0]),
            "input_fps": float(input_fps),
            "output_fps": float(output_fps),
            "target_gain": float(target_gain),
            "motor_output_scale": float(motor_output_scale),
            "motor_smooth_sec": float(motor_smooth_sec),
            "post_smooth_sec": float(post_smooth_sec),
            "max_step_delta": int(max_step_delta),
            "prepend_neutral_sec": float(prepend_neutral_sec),
            "append_neutral_sec": float(append_neutral_sec),
            "audio_offset_sec": float(prepend_neutral_sec),
            "gate_report": gate_report,
            "jaw_s19_compensation": jaw_report,
            "lower_lip_open_compensation": lip_report,
            "feasible_motor_clamp_30fps": clamp_report_30,
            "feasible_motor_clamp_output_fps": clamp_report_out,
            "adapter_target_abs": stats(np.abs(target)),
            "motor_delta_abs_30fps_raw_mlp": stats(np.abs(motor_raw)),
            "motor_delta_abs_output_fps": stats(np.abs(motor_out)),
            "motor_channels": motor_channels,
            "bs_names": bs_names,
            "commands": command_summary(timeline),
            "timeline": {
                "rows": int(len(timeline)),
                "transition_rows": int(np.sum(transitions)),
                "end_sec": float(timeline_times[-1]) if len(timeline_times) else 0.0,
            },
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate lower-face command timeline from Morpheus BS.")
    parser.add_argument("--blendshape-npy", required=True, type=Path)
    parser.add_argument("--audio-wav", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--name", default="")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--adapter-config", type=Path, default=DEFAULT_ADAPTER_CONFIG)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--input-fps", type=float, default=30.0)
    parser.add_argument("--output-fps", type=float, default=50.0)
    parser.add_argument("--target-gain", type=float, default=0.70)
    parser.add_argument("--jaw-s19-gain", type=float, default=2.0)
    parser.add_argument("--no-jaw-s19-compensation", action="store_true")
    parser.add_argument("--no-lower-lip-compensation", action="store_true")
    parser.add_argument("--nan-policy", choices=["error", "interpolate"], default="interpolate")
    return parser


def main() -> int:
    args = _parser().parse_args()
    out_dir = args.out_dir / (args.name or args.blendshape_npy.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, raw_report = load_morpheus(args.blendshape_npy, args.nan_policy)
    result = generate_lower_timeline(
        raw_bs=raw,
        audio_wav=args.audio_wav,
        checkpoint_path=args.checkpoint,
        adapter_config_path=args.adapter_config,
        device_name=args.device,
        input_fps=args.input_fps,
        output_fps=args.output_fps,
        target_gain=args.target_gain,
        jaw_s19_enabled=not args.no_jaw_s19_compensation,
        jaw_s19_gain=args.jaw_s19_gain,
        lower_lip_enabled=not args.no_lower_lip_compensation,
    )
    csv_path = out_dir / "commands_lower_mapping.csv"
    write_commands_csv(csv_path, result["commands"], result["times"], result["transitions"])
    np.savez_compressed(
        out_dir / "prediction_bundle.npz",
        morpheus_bs_raw=result["raw_bs"],
        adapter_target_bs=result["target"],
        audio_energy=result["audio_energy"],
        speech_gate_30fps=result["speech_gate_30fps"],
        motor_delta_30fps_raw_mlp=result["motor_delta_30fps_raw_mlp"],
        jaw_s19_delta_30fps=result["jaw_s19_delta_30fps"],
        motor_delta_output_fps=result["motor_delta_output_fps"],
        commands_timeline=result["commands"],
        timeline_times=result["times"],
        is_transition=result["transitions"],
        bs_names=np.asarray(result["bs_names"]),
        motor_channels=np.asarray(result["motor_channels"]),
        morpheus_bs_names=np.asarray(MORPHEUS_BS_NAMES),
    )
    summary = result["summary"]
    summary.update({"blendshape_npy": str(args.blendshape_npy), "audio_wav": str(args.audio_wav), "raw_report": raw_report, "csv": str(csv_path)})
    write_json(out_dir / "runtime_summary.json", summary)
    print(f"wrote {csv_path}")
    print(f"rows={len(result['commands'])} transitions={int(np.sum(result['transitions']))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
