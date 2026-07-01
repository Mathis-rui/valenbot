#!/usr/bin/env python3
"""Diagnose lower-mouth runtime behavior from a demo bundle or raw Morpheus BS."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset_capture.config import CHANNEL_NAMES, SERVO_SPECS
from mapping_model.lower_mapping.blendshape_names import MORPHEUS_BS_NAMES
from mapping_model.lower_mapping.runtime import (
    DEFAULT_ADAPTER_CONFIG,
    DEFAULT_CHECKPOINT,
    adapter_target,
    audio_energy,
    command_summary,
    feasible_motor_clamp,
    jaw_s19_compensation,
    load_checkpoint,
    load_morpheus,
    lower_lip_open_compensation,
    motor_delta_bounds,
    moving_average_2d,
    predict_motor_delta,
    stats,
    window_from_seconds,
    _device,
)


MOUTH_BS = [
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthPressLeft",
    "mouthPressRight",
]


def _load_csv_commands(path: Path) -> np.ndarray:
    rows: list[list[int]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append([int(row[name]) for name in CHANNEL_NAMES])
    if not rows:
        return np.zeros((0, len(CHANNEL_NAMES)), dtype=np.uint8)
    return np.asarray(rows, dtype=np.uint8)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.size != b.size or a.size < 2:
        return 0.0
    if float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _array_stats_by_name(values: np.ndarray, names: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, name in enumerate(names):
        out[name] = stats(values[:, idx])
    return out


def _mouth_bs_stats(raw_bs: np.ndarray, target: np.ndarray, bs_names: list[str]) -> dict[str, Any]:
    raw_by_name = {name: raw_bs[:, MORPHEUS_BS_NAMES.index(name)] for name in MOUTH_BS if name in MORPHEUS_BS_NAMES}
    target_by_name = {name: target[:, bs_names.index(name)] for name in MOUTH_BS if name in bs_names}
    return {
        "raw_morpheus": {name: stats(values) for name, values in raw_by_name.items()},
        "adapter_target": {name: stats(values) for name, values in target_by_name.items()},
    }


def run_diagnosis(args: argparse.Namespace) -> dict[str, Any]:
    raw_bs, raw_report = load_morpheus(args.blendshape_npy.expanduser().resolve())
    adapter_config = json.loads(args.adapter_config.expanduser().resolve().read_text(encoding="utf-8"))
    device = _device(args.device)
    checkpoint, model = load_checkpoint(args.checkpoint.expanduser().resolve(), device)
    bs_names = [str(x) for x in checkpoint["bs_names"]]
    motor_channels = [str(x) for x in checkpoint["motor_channels"]]

    target_raw = adapter_target(raw_bs, adapter_config, bs_names)
    if args.audio_wav:
        _energy, gate, gate_report = audio_energy(
            args.audio_wav.expanduser().resolve(),
            raw_bs.shape[0],
            30.0,
            args.energy_threshold_ratio,
            args.energy_abs_threshold,
        )
    else:
        gate = np.ones((raw_bs.shape[0],), dtype=np.float32)
        gate_report = {"source": "no_audio_wav_gate_all_one"}
    target = (target_raw * gate.reshape(-1, 1) * float(args.target_gain)).astype(np.float32)

    motor_raw = predict_motor_delta(target, checkpoint, model, device)
    motor_raw = np.clip(motor_raw * float(args.motor_output_scale), -1.0, 1.0).astype(np.float32)
    motor_jaw, jaw_delta, jaw_report = jaw_s19_compensation(
        motor_raw,
        target,
        adapter_config,
        bs_names,
        motor_channels,
        args.target_gain,
        args.jaw_s19_gain,
        not args.no_jaw_s19_compensation,
    )
    motor_lip, lip_report = lower_lip_open_compensation(
        motor_jaw,
        motor_channels,
        not args.no_lower_lip_compensation,
        args.s17_open_gain,
        args.s18_open_gain,
    )
    motor_clamped, clamp_report = feasible_motor_clamp(motor_lip, motor_channels, True)
    motor_smoothed = moving_average_2d(motor_clamped, window_from_seconds(args.motor_smooth_sec, 30.0))

    lower, upper, bounds = motor_delta_bounds(motor_channels)
    final_commands = _load_csv_commands(args.commands_csv.expanduser().resolve()) if args.commands_csv else np.zeros((0, 21), dtype=np.uint8)
    lower_channels = [name for name in ["S11", "S12", "S13", "S14", "S15", "S16", "S17", "S18", "S19"] if name in CHANNEL_NAMES]

    jaw_idx = bs_names.index("jawOpen") if "jawOpen" in bs_names else None
    s19_idx = motor_channels.index("S19") if "S19" in motor_channels else None
    correlation: dict[str, float] = {}
    if jaw_idx is not None and s19_idx is not None:
        jaw_target = target[:, jaw_idx]
        correlation["jawOpen_target_vs_raw_mlp_S19"] = _safe_corr(jaw_target, motor_raw[:, s19_idx])
        correlation["jawOpen_target_vs_after_jaw_comp_S19"] = _safe_corr(jaw_target, motor_jaw[:, s19_idx])
        correlation["jawOpen_target_vs_after_lip_comp_S19"] = _safe_corr(jaw_target, motor_lip[:, s19_idx])
        correlation["jawOpen_target_vs_smoothed_S19"] = _safe_corr(jaw_target, motor_smoothed[:, s19_idx])
    for channel in ["S17", "S18"]:
        if jaw_idx is not None and channel in motor_channels:
            idx = motor_channels.index(channel)
            correlation[f"jawOpen_target_vs_smoothed_{channel}"] = _safe_corr(target[:, jaw_idx], motor_smoothed[:, idx])

    report = {
        "source": {
            "blendshape_npy": str(args.blendshape_npy),
            "audio_wav": str(args.audio_wav) if args.audio_wav else None,
            "commands_csv": str(args.commands_csv) if args.commands_csv else None,
            "raw_report": raw_report,
        },
        "settings": {
            "target_gain": float(args.target_gain),
            "motor_output_scale": float(args.motor_output_scale),
            "motor_smooth_sec": float(args.motor_smooth_sec),
            "jaw_s19_compensation": not args.no_jaw_s19_compensation,
            "jaw_s19_gain": float(args.jaw_s19_gain),
            "lower_lip_compensation": not args.no_lower_lip_compensation,
            "s17_open_gain": float(args.s17_open_gain),
            "s18_open_gain": float(args.s18_open_gain),
        },
        "gate_report": gate_report,
        "motor_channels": motor_channels,
        "motor_delta_bounds": bounds,
        "mouth_blendshape": _mouth_bs_stats(raw_bs, target, bs_names),
        "motor_delta": {
            "raw_mlp": _array_stats_by_name(motor_raw, motor_channels),
            "after_jaw_compensation": _array_stats_by_name(motor_jaw, motor_channels),
            "after_lip_compensation": _array_stats_by_name(motor_lip, motor_channels),
            "after_feasible_clamp": _array_stats_by_name(motor_clamped, motor_channels),
            "after_smoothing_30fps": _array_stats_by_name(motor_smoothed, motor_channels),
        },
        "jaw_s19_compensation_report": jaw_report,
        "lower_lip_compensation_report": lip_report,
        "feasible_clamp_report": clamp_report,
        "correlation": correlation,
        "final_commands": command_summary(final_commands, lower_channels) if final_commands.size else None,
        "diagnosis": [],
    }

    if s19_idx is not None:
        raw_s19 = motor_raw[:, s19_idx]
        smoothed_s19 = motor_smoothed[:, s19_idx]
        if float(np.percentile(np.abs(raw_s19), 95)) < 0.15:
            report["diagnosis"].append("raw MLP S19 is weak; jaw opening currently depends on runtime jawOpen compensation.")
        if float(np.percentile(-smoothed_s19, 95)) > 0.85:
            report["diagnosis"].append("S19 reaches near jaw-open limit in many high-jaw frames; further mouth clarity likely needs S17/S18/S13-S16 coordination, not only more S19.")
    for channel in ["S17", "S18"]:
        if channel in motor_channels:
            idx = motor_channels.index(channel)
            if float(np.percentile(motor_raw[:, idx], 95)) < 0.2:
                report["diagnosis"].append(f"raw MLP {channel} is weak before lower-lip compensation.")
    invalid_ratio = clamp_report.get("invalid_ratio_before", 0.0)
    if float(invalid_ratio) > 0.05:
        report["diagnosis"].append(f"raw/compensated motor still has invalid-side outputs before clamp: {float(invalid_ratio):.3f}.")
    return report


def write_report(report: dict[str, Any], out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def print_brief(report: dict[str, Any]) -> None:
    print("Mouth runtime diagnosis")
    print("======================")
    print("settings:", json.dumps(report["settings"], ensure_ascii=False))
    print("gate:", json.dumps(report["gate_report"], ensure_ascii=False))
    print("\nKey motor delta p95/max:")
    for channel in ["S13", "S14", "S15", "S16", "S17", "S18", "S19"]:
        if channel not in report["motor_delta"]["raw_mlp"]:
            continue
        raw = report["motor_delta"]["raw_mlp"][channel]
        smooth = report["motor_delta"]["after_smoothing_30fps"][channel]
        print(
            f"{channel:>3} raw[min/p50/p95/max]={raw['min']:.3f}/{raw['p50']:.3f}/{raw['p95']:.3f}/{raw['max']:.3f} "
            f"smooth[min/p50/p95/max]={smooth['min']:.3f}/{smooth['p50']:.3f}/{smooth['p95']:.3f}/{smooth['max']:.3f}"
        )
    print("\nCorrelations:")
    for key, value in report["correlation"].items():
        print(f"  {key}: {value:.3f}")
    print("\nDiagnosis:")
    for item in report["diagnosis"]:
        print(f"  - {item}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diagnose mouth/lower runtime behavior.")
    parser.add_argument("--blendshape-npy", required=True, type=Path)
    parser.add_argument("--audio-wav", type=Path, default=None)
    parser.add_argument("--commands-csv", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--adapter-config", type=Path, default=DEFAULT_ADAPTER_CONFIG)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "cuda:0", "mps"])
    parser.add_argument("--target-gain", type=float, default=0.70)
    parser.add_argument("--motor-output-scale", type=float, default=1.0)
    parser.add_argument("--motor-smooth-sec", type=float, default=0.08)
    parser.add_argument("--energy-threshold-ratio", type=float, default=0.03)
    parser.add_argument("--energy-abs-threshold", type=float, default=1e-4)
    parser.add_argument("--jaw-s19-gain", type=float, default=2.0)
    parser.add_argument("--no-jaw-s19-compensation", action="store_true")
    parser.add_argument("--no-lower-lip-compensation", action="store_true")
    parser.add_argument("--s17-open-gain", type=float, default=1.05)
    parser.add_argument("--s18-open-gain", type=float, default=1.15)
    parser.add_argument("--out-json", type=Path, default=Path("mapping_model/lower_mapping/reports/mouth_runtime_diagnosis.json"))
    return parser


def main() -> int:
    args = _parser().parse_args()
    report = run_diagnosis(args)
    write_report(report, args.out_json)
    print_brief(report)
    print(f"\nwrote: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
