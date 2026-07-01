#!/usr/bin/env python3
"""End-to-end demo v2: audio -> Morpheus BS -> lower-mouth v2 -> micro-expression -> serial timeline."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from mapping_model.lower_mapping.blendshape_names import MORPHEUS_BS_NAMES
from mapping_model.lower_mapping.serial_player import play_timeline, validate_commands
from mapping_model.lower_mouth_v2.runtime import (
    DEFAULT_ADAPTER_CONFIG,
    DEFAULT_CHECKPOINT,
    generate_lower_timeline,
    load_morpheus,
    write_commands_csv,
    write_json,
)
from microexpr.eyelid import apply_eyelids
from runtime_core.morpheus_infer import generate_morpheus_raw_bs


DEMO_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_ROOT.parent
DEFAULT_AUDIO = PROJECT_ROOT / "demo/sample_audio/news2.wav"
DEFAULT_MORPHEUS_MODEL = PROJECT_ROOT / "demo/models/morpheus/model.pth"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "demo/outputs"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run robot face demo with lower-mouth v2 physical inverse model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--audio-wav", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--blendshape-npy", type=Path, default=None, help="Optional precomputed raw Morpheus [T,52] npy.")
    parser.add_argument("--name", default="")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--morpheus-model", type=Path, default=DEFAULT_MORPHEUS_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--adapter-config", type=Path, default=DEFAULT_ADAPTER_CONFIG)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "cuda:0", "mps"], default="cpu")
    parser.add_argument("--target-gain", type=float, default=0.70)
    parser.add_argument("--semantic-hint-gain", type=float, default=1.0)
    parser.add_argument("--motor-output-scale", type=float, default=1.0)
    parser.add_argument("--mouth-open-shaping", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mouth-open-gamma", type=float, default=0.85)
    parser.add_argument("--mouth-open-floor", type=float, default=0.40)
    parser.add_argument("--mouth-open-threshold", type=float, default=0.05)
    parser.add_argument("--mouth-open-knee", type=float, default=0.78)
    parser.add_argument("--mouth-open-high-ratio", type=float, default=0.82)
    parser.add_argument("--mouth-open-cap", type=float, default=0.92)
    parser.add_argument("--mouth-open-max-rise", type=float, default=1.0)
    parser.add_argument("--mouth-open-max-fall", type=float, default=1.0)
    parser.add_argument("--lower-lip-sync", type=float, default=0.88)
    parser.add_argument("--mouth-corner-shaping", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mouth-corner-stretch-gain", type=float, default=0.72)
    parser.add_argument("--mouth-corner-gamma", type=float, default=0.58)
    parser.add_argument("--mouth-corner-threshold", type=float, default=0.12)
    parser.add_argument("--jaw-s19-compensation", action="store_true", help="Debug only; v2 normally does not need runtime jaw compensation.")
    parser.add_argument("--jaw-s19-gain", type=float, default=2.0)
    parser.add_argument("--lower-lip-compensation", action="store_true", help="Debug only; v2 normally does not need runtime lower-lip compensation.")
    parser.add_argument("--micro-expression", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--emotion", choices=["neutral", "friendly", "happy", "concern", "sad", "angry", "surprise"], default="friendly")
    parser.add_argument("--emotion-strength", type=float, default=0.35)
    parser.add_argument("--blink", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--blink-seed", type=int, default=20260629)
    parser.add_argument("--lock-eyeballs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--generate-only", action="store_true", help="Only write files; do not play/send.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--play-audio", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preview-rows", type=int, default=3)
    return parser


def main() -> int:
    args = _parser().parse_args()
    audio_wav = args.audio_wav.expanduser().resolve()
    if not audio_wav.exists():
        raise FileNotFoundError(audio_wav)
    run_name = args.name or f"{audio_wav.stem}_lower_v2"
    out_dir = (args.out_root / run_name).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    copied_audio = out_dir / audio_wav.name
    if copied_audio.resolve() != audio_wav:
        shutil.copy2(audio_wav, copied_audio)

    if args.blendshape_npy:
        raw_bs, raw_report = load_morpheus(args.blendshape_npy.expanduser().resolve(), nan_policy="interpolate")
        raw_report["source"] = "precomputed_raw_morpheus_bs"
    else:
        raw_bs, raw_report = generate_morpheus_raw_bs(
            audio_wav=audio_wav,
            model_path=args.morpheus_model.expanduser().resolve(),
            device=args.device,
        )
    raw_bs_path = out_dir / "morpheus_bs_raw.npy"
    np.save(raw_bs_path, raw_bs.astype(np.float32))

    lower = generate_lower_timeline(
        raw_bs=raw_bs,
        audio_wav=audio_wav,
        checkpoint_path=args.checkpoint.expanduser().resolve(),
        adapter_config_path=args.adapter_config.expanduser().resolve(),
        device_name=args.device,
        target_gain=args.target_gain,
        semantic_hint_gain=args.semantic_hint_gain,
        motor_output_scale=args.motor_output_scale,
        mouth_open_shaping=args.mouth_open_shaping,
        mouth_open_gamma=args.mouth_open_gamma,
        mouth_open_floor=args.mouth_open_floor,
        mouth_open_threshold=args.mouth_open_threshold,
        mouth_open_knee=args.mouth_open_knee,
        mouth_open_high_ratio=args.mouth_open_high_ratio,
        mouth_open_cap=args.mouth_open_cap,
        mouth_open_max_rise=args.mouth_open_max_rise,
        mouth_open_max_fall=args.mouth_open_max_fall,
        lower_lip_sync=args.lower_lip_sync,
        mouth_corner_shaping=args.mouth_corner_shaping,
        mouth_corner_stretch_gain=args.mouth_corner_stretch_gain,
        mouth_corner_gamma=args.mouth_corner_gamma,
        mouth_corner_threshold=args.mouth_corner_threshold,
        jaw_s19_enabled=args.jaw_s19_compensation,
        jaw_s19_gain=args.jaw_s19_gain,
        lower_lip_enabled=args.lower_lip_compensation,
    )
    lower_csv = out_dir / "commands_lower_mapping_v2.csv"
    write_commands_csv(lower_csv, lower["commands"], lower["times"], lower["transitions"])

    final_commands = lower["commands"]
    micro_report: dict[str, Any] = {"enabled": False}
    if args.micro_expression:
        # 说话态上半脸: 眼皮(音频能量抬眼 + 全眨/半眨眨眼, 平时位67/100); 眼球/眉毛暂保持 neutral
        gate30 = np.asarray(lower["speech_gate_30fps"], dtype=np.float32)
        _offset = float(lower["summary"]["audio_offset_sec"])
        _in_t = np.arange(len(gate30)) / 30.0 + _offset
        speech_activity = np.interp(lower["times"], _in_t, gate30, left=0.0, right=0.0).astype(np.float32)
        final_commands, micro_report = apply_eyelids(
            lower["commands"],
            lower["times"],
            speech_activity=speech_activity,
            seed=int(getattr(args, "blink_seed", 20260629)),
            blink=bool(getattr(args, "blink", True)),
        )
        micro_report["enabled"] = True

    final_csv = out_dir / "commands_demo.csv"
    write_commands_csv(final_csv, final_commands, lower["times"], lower["transitions"])
    validation = validate_commands(final_commands.astype(int).tolist())
    if validation["clipped_rows"] or validation["frozen_changed"]:
        raise RuntimeError(f"Unsafe final command timeline: {validation}")

    np.savez_compressed(
        out_dir / "demo_bundle.npz",
        morpheus_bs_raw=raw_bs.astype(np.float32),
        adapter_target_bs=lower["target"].astype(np.float32),
        speech_gate_30fps=lower["speech_gate_30fps"].astype(np.float32),
        commands_lower_mapping=lower["commands"].astype(np.uint8),
        commands_demo=final_commands.astype(np.uint8),
        timeline_times=lower["times"].astype(np.float32),
        is_transition=lower["transitions"].astype(bool),
        morpheus_bs_names=np.asarray(MORPHEUS_BS_NAMES),
        lower_bs_names=np.asarray(lower["bs_names"]),
        lower_motor_channels=np.asarray(lower["motor_channels"]),
    )

    summary = {
        "status": "ok",
        "demo_version": "lower_mouth_v2_mouth_primitives_physical",
        "audio_wav": str(audio_wav),
        "copied_audio": str(copied_audio),
        "morpheus_raw_bs": str(raw_bs_path),
        "lower_csv": str(lower_csv),
        "final_csv": str(final_csv),
        "checkpoint": str(args.checkpoint),
        "adapter_config": str(args.adapter_config),
        "morpheus": raw_report,
        "lower_mapping": lower["summary"],
        "micro_expression": micro_report,
        "validation": validation,
    }
    write_json(out_dir / "summary.json", summary)

    print(f"wrote: {raw_bs_path}")
    print(f"wrote: {lower_csv}")
    print(f"wrote: {final_csv}")
    print(f"summary: {out_dir / 'summary.json'}")
    print(f"rows={validation['rows']} clipped={validation['clipped_rows']} frozen={validation['frozen_changed']}")

    if not args.generate_only:
        no_audio = not args.play_audio
        if sys.platform != "win32" and not args.serial:
            no_audio = True
        play_timeline(
            audio_wav=copied_audio,
            commands_csv=final_csv,
            dry_run=args.dry_run or not args.serial,
            serial=args.serial,
            port=args.port,
            preview_rows=args.preview_rows,
            audio_offset=f"{float(lower['summary']['audio_offset_sec']):.6f}",
            final_neutral=True,
            no_audio=no_audio,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
