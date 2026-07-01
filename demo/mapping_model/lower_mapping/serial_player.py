#!/usr/bin/env python3
"""Play a wav file while sending a precomputed S1-S21 command timeline."""

from __future__ import annotations

import argparse
import csv
import sys
import time
import wave
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runtime_core.hardware_config import CHANNEL_NAMES, DEFAULT_BAUD, DEFAULT_MODE, SERVO_SPECS
from runtime_core.serial_protocol import DryRunServoController, SerialServoController, clamp_command, frame_hex


def read_commands(path: Path, limit: int = 0) -> tuple[list[float], list[list[int]], list[bool]]:
    times: list[float] = []
    commands: list[list[int]] = []
    transitions: list[bool] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [name for name in CHANNEL_NAMES if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"CSV missing channel columns: {missing}")
        for row_id, row in enumerate(reader):
            if limit > 0 and row_id >= limit:
                break
            times.append(float(row.get("time_sec", row_id / 30.0)))
            commands.append([int(row[name]) for name in CHANNEL_NAMES])
            transitions.append(str(row.get("is_transition", "0")).strip() in {"1", "true", "True"})
    if not commands:
        raise ValueError(f"No commands found in {path}")
    return times, commands, transitions


def validate_commands(commands: list[list[int]]) -> dict:
    clipped_rows = 0
    clipped_channels: dict[str, int] = {name: 0 for name in CHANNEL_NAMES}
    frozen_changed: dict[str, int] = {}
    for row in commands:
        _, safety = clamp_command(row, SERVO_SPECS)
        if safety.clipped:
            clipped_rows += 1
            for channel in safety.clipped_channels:
                clipped_channels[channel] += 1
        for idx, channel in enumerate(CHANNEL_NAMES):
            spec = SERVO_SPECS[channel]
            if spec.frozen and int(row[idx]) != int(spec.neutral):
                frozen_changed[channel] = frozen_changed.get(channel, 0) + 1
    return {
        "rows": len(commands),
        "clipped_rows": clipped_rows,
        "clipped_channels": {k: v for k, v in clipped_channels.items() if v},
        "frozen_changed": frozen_changed,
    }


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return float(wav.getnframes()) / max(1.0, float(wav.getframerate()))


def auto_audio_offset(times: list[float], commands: list[list[int]]) -> tuple[float, int]:
    neutral = commands[0]
    for idx, row in enumerate(commands):
        if row != neutral:
            return times[idx], idx
    return times[0], 0


def _play_wav_async(path: Path) -> None:
    if sys.platform != "win32":
        raise RuntimeError("Audio playback uses winsound and must run on Windows.")
    import winsound

    winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)


def _stop_wav() -> None:
    if sys.platform == "win32":
        import winsound

        winsound.PlaySound(None, winsound.SND_PURGE)


def play_timeline(
    audio_wav: Path,
    commands_csv: Path,
    dry_run: bool = True,
    serial: bool = False,
    port: str | None = None,
    baud: int = DEFAULT_BAUD,
    mode: int = DEFAULT_MODE,
    limit: int = 0,
    preview_rows: int = 8,
    audio_offset: str = "auto",
    speed_scale: float = 1.0,
    settle_before: float = 0.2,
    settle_after: float = 0.2,
    final_neutral: bool = True,
    no_audio: bool = False,
) -> dict:
    if speed_scale <= 0:
        raise ValueError("speed_scale must be positive")
    if not audio_wav.exists():
        raise FileNotFoundError(audio_wav)
    if serial and not port:
        raise ValueError("serial send requires port")

    times, commands, transitions = read_commands(commands_csv, limit)
    validation = validate_commands(commands)
    print(f"audio_wav: {audio_wav}")
    print(f"audio_duration_sec: {wav_duration(audio_wav):.3f}")
    print(f"commands_csv: {commands_csv}")
    print(f"rows: {validation['rows']}")
    print(f"transition rows: {sum(1 for x in transitions if x)}")
    print(f"clipped rows if clamped: {validation['clipped_rows']}")
    print(f"clipped channels: {validation['clipped_channels']}")
    print(f"frozen channel changes: {validation['frozen_changed']}")
    if validation["clipped_rows"] or validation["frozen_changed"]:
        raise RuntimeError("Command CSV failed safety validation")

    if audio_offset == "auto":
        offset, audio_row = auto_audio_offset(times, commands)
    else:
        offset = float(audio_offset)
        audio_row = min(range(len(times)), key=lambda idx: abs(times[idx] - offset))
    print(f"audio_offset_sec: {offset:.3f}")
    print(f"audio_start_row: {audio_row + 1}/{len(commands)}")

    use_dry_run = dry_run or not serial
    controller = DryRunServoController(mode) if use_dry_run else SerialServoController(str(port), baud, mode)
    preview = min(preview_rows, len(commands))
    audio_started = False
    start = time.monotonic()
    try:
        if settle_before > 0:
            time.sleep(settle_before)
            start = time.monotonic()
        for idx, (row_time, command) in enumerate(zip(times, commands)):
            target = float(row_time) * speed_scale
            while True:
                remaining = start + target - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(remaining, 0.005))
            if not audio_started and float(row_time) >= offset:
                if not no_audio:
                    _play_wav_async(audio_wav)
                audio_started = True
                print(f"audio started at row {idx + 1}, t={row_time:.3f}")
            frame = controller.send(command)
            if idx < preview or idx == len(commands) - 1 or idx == audio_row:
                prefix = "dry-run" if use_dry_run else "sent"
                print(f"{prefix} [{idx + 1}/{len(commands)}] t={row_time:.3f} {frame_hex(frame)}")
        if final_neutral:
            frame = controller.send(commands[0])
            print(f"final neutral: {frame_hex(frame)}")
        if settle_after > 0:
            time.sleep(settle_after)
    finally:
        controller.close()
        if no_audio or use_dry_run:
            _stop_wav()
    return {**validation, "audio_offset_sec": float(offset), "audio_start_row": int(audio_row + 1)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play wav audio and send a motor command timeline.")
    parser.add_argument("--audio-wav", required=True, type=Path)
    parser.add_argument("--commands-csv", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--port", type=str, default=None)
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--mode", type=int, default=DEFAULT_MODE)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--preview-rows", type=int, default=8)
    parser.add_argument("--audio-offset", default="auto")
    parser.add_argument("--speed-scale", type=float, default=1.0)
    parser.add_argument("--settle-before", type=float, default=0.2)
    parser.add_argument("--settle-after", type=float, default=0.2)
    parser.add_argument("--final-neutral", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-audio", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    play_timeline(
        audio_wav=args.audio_wav,
        commands_csv=args.commands_csv,
        dry_run=args.dry_run,
        serial=args.serial,
        port=args.port,
        baud=args.baud,
        mode=args.mode,
        limit=args.limit,
        preview_rows=args.preview_rows,
        audio_offset=args.audio_offset,
        speed_scale=args.speed_scale,
        settle_before=args.settle_before,
        settle_after=args.settle_after,
        final_neutral=args.final_neutral,
        no_audio=args.no_audio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
