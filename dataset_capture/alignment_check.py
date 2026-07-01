#!/usr/bin/env python3
"""重放采集样本并生成“原始图 vs fresh 图”对齐抽检。"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

cv2: Any = None
np: Any = None

try:
    from .config import (
        CHANNEL_NAMES,
        DEFAULT_BAUD,
        DEFAULT_BURST_FRAMES,
        DEFAULT_BURST_INTERVAL,
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_FLUSH_FRAMES,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_MODE,
        DEFAULT_STABILIZE_WAIT,
        DIAGNOSTICS_ROOT,
        OUTPUT_ROOT,
    )
    from .hardware import SerialServoController, build_frame, frame_hex
except ImportError:  # 兼容 python dataset_capture/alignment_check.py 直接运行
    from config import (
        CHANNEL_NAMES,
        DEFAULT_BAUD,
        DEFAULT_BURST_FRAMES,
        DEFAULT_BURST_INTERVAL,
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_FLUSH_FRAMES,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_MODE,
        DEFAULT_STABILIZE_WAIT,
        DIAGNOSTICS_ROOT,
        OUTPUT_ROOT,
    )
    from hardware import SerialServoController, build_frame, frame_hex


def _load_runtime_dependencies() -> Any:
    global cv2, np
    try:
        import cv2 as cv2_module
        import numpy as np_module
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境缺少 opencv-python 或 numpy，无法做对齐抽检。") from exc

    try:
        if __package__:
            from .camera import CameraCapture
        else:
            from camera import CameraCapture
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境缺少 opencv-python，无法打开相机做对齐抽检。") from exc

    cv2 = cv2_module
    np = np_module
    return CameraCapture


def _read_commands(run_dir: Path) -> dict[int, list[int]]:
    commands_path = run_dir / "commands.csv"
    if not commands_path.exists():
        raise FileNotFoundError(f"找不到 commands.csv: {commands_path}")

    commands: dict[int, list[int]] = {}
    with commands_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sample_index = int(row["sample_index"])
            commands[sample_index] = [int(row[name]) for name in CHANNEL_NAMES]
    return commands


def _available_sample_indices(run_dir: Path, commands: dict[int, list[int]]) -> list[int]:
    sample_dir = run_dir / "samples"
    indices = []
    for sample_index in sorted(commands):
        if (sample_dir / f"sample_{sample_index:05d}.png").exists():
            indices.append(sample_index)
    return indices


def _parse_indices(raw: str, available: list[int], count: int, seed: int) -> list[int]:
    if raw.strip():
        indices = [int(part.strip()) for part in raw.split(",") if part.strip()]
        missing = [idx for idx in indices if idx not in available]
        if missing:
            raise ValueError(f"这些 sample 没有保存原图，无法对齐抽检: {missing}")
        return indices

    if count <= 0:
        raise ValueError("--count 必须大于 0")
    if count > len(available):
        raise ValueError(f"可抽检样本只有 {len(available)} 个，不能抽 {count} 个")
    rng = random.Random(seed)
    return sorted(rng.sample(available, count))


def _resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    scale = width / image.shape[1]
    height = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _label(image: np.ndarray, text: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(output, (0, 0), (output.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        output,
        text,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def _pair_image(original: np.ndarray, fresh: np.ndarray, sample_index: int, width: int) -> np.ndarray:
    original = _resize_to_width(original, width)
    fresh = _resize_to_width(fresh, width)
    height = min(original.shape[0], fresh.shape[0])
    original = original[:height, :]
    fresh = fresh[:height, :]
    left = _label(original, f"sample {sample_index:05d} original")
    right = _label(fresh, f"sample {sample_index:05d} replay fresh")
    return np.hstack([left, right])


def _contact_sheet(rows: list[np.ndarray]) -> np.ndarray:
    if not rows:
        raise RuntimeError("没有对齐抽检图片可保存")
    width = max(row.shape[1] for row in rows)
    padded = []
    for row in rows:
        if row.shape[1] < width:
            pad = np.zeros((row.shape[0], width - row.shape[1], 3), dtype=row.dtype)
            row = np.hstack([row, pad])
        padded.append(row)
    return np.vstack(padded)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从已采集 run 中抽样，重发同一条 S1-S21 指令，拍 fresh 图并生成对齐对比图。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run", required=True, help="run 名称或 run 目录路径")
    parser.add_argument("--port", required=True, help="串口端口，例如 COM4")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--mode", type=int, default=DEFAULT_MODE)
    parser.add_argument("--count", type=int, default=10, help="随机抽检数量")
    parser.add_argument("--indices", default="", help="指定 sample_index，逗号分隔；指定后忽略 --count")
    parser.add_argument("--seed", type=int, default=20260618, help="随机抽样种子")
    parser.add_argument("--output-name", default="", help="输出目录名；默认自动生成")
    parser.add_argument("--camera-id", type=int, default=DEFAULT_CAMERA_ID)
    parser.add_argument("--camera-backend", choices=["auto", "dshow", "msmf"], default=DEFAULT_CAMERA_BACKEND)
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument("--camera-warmup-seconds", type=float, default=2.0)
    parser.add_argument("--stabilize-wait", type=float, default=DEFAULT_STABILIZE_WAIT)
    parser.add_argument("--camera-flush-frames", type=int, default=DEFAULT_CAMERA_FLUSH_FRAMES)
    parser.add_argument("--burst-frames", type=int, default=DEFAULT_BURST_FRAMES)
    parser.add_argument("--burst-interval", type=float, default=DEFAULT_BURST_INTERVAL)
    parser.add_argument("--pair-width", type=int, default=640, help="左右单张图缩放宽度")
    return parser


def _resolve_run_dir(raw_run: str) -> Path:
    run = Path(raw_run)
    if run.exists():
        return run.resolve()
    candidate = OUTPUT_ROOT / raw_run
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(f"找不到 run: {raw_run}")


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()
    CameraCapture = _load_runtime_dependencies()

    run_dir = _resolve_run_dir(args.run)
    commands = _read_commands(run_dir)
    available = _available_sample_indices(run_dir, commands)
    if not available:
        raise RuntimeError(f"{run_dir / 'samples'} 中没有 sample_*.png，无法做图片对齐抽检")
    selected = _parse_indices(args.indices, available, args.count, args.seed)

    output_name = args.output_name or f"alignment_{run_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir = DIAGNOSTICS_ROOT / output_name
    original_dir = output_dir / "original"
    fresh_dir = output_dir / "fresh"
    pair_dir = output_dir / "pairs"
    for path in (original_dir, fresh_dir, pair_dir):
        path.mkdir(parents=True, exist_ok=True)

    camera = CameraCapture(
        args.camera_id,
        args.camera_width,
        args.camera_height,
        args.camera_fps,
        backend=args.camera_backend,
        warmup_frames=max(1, int(args.camera_warmup_seconds * max(1, args.camera_fps))),
    )
    controller = SerialServoController(args.port, args.baud, args.mode)

    pairs = []
    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "output_dir": str(output_dir.resolve()),
        "sample_indices": selected,
        "camera_actual_profile": camera.actual_profile,
        "replays": [],
    }

    try:
        for sample_index in selected:
            values = commands[sample_index]
            original_path = run_dir / "samples" / f"sample_{sample_index:05d}.png"
            original = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
            if original is None:
                raise RuntimeError(f"无法读取原始样本图: {original_path}")

            frame = controller.send(values)
            time.sleep(args.stabilize_wait)
            flushed = camera.flush_frames(args.camera_flush_frames, 0.0)
            frames = camera.capture_burst(args.burst_frames, args.burst_interval)
            if not frames:
                raise RuntimeError(f"sample {sample_index:05d} 重放后相机无帧")

            fresh = frames[0]
            original_copy_path = original_dir / f"sample_{sample_index:05d}_original.png"
            fresh_path = fresh_dir / f"sample_{sample_index:05d}_fresh.png"
            pair_path = pair_dir / f"sample_{sample_index:05d}_pair.png"
            cv2.imwrite(str(original_copy_path), original)
            cv2.imwrite(str(fresh_path), fresh)
            pair = _pair_image(original, fresh, sample_index, args.pair_width)
            cv2.imwrite(str(pair_path), pair)
            pairs.append(pair)

            replay = {
                "sample_index": sample_index,
                "values": values,
                "frame_hex": frame_hex(build_frame(values, args.mode)),
                "flushed_frames": flushed,
                "original_path": str(original_copy_path.resolve()),
                "fresh_path": str(fresh_path.resolve()),
                "pair_path": str(pair_path.resolve()),
            }
            summary["replays"].append(replay)
            print(f"sample {sample_index:05d} replayed: {frame_hex(frame)}")

        sheet = _contact_sheet(pairs)
        sheet_path = output_dir / "alignment_contact_sheet.png"
        cv2.imwrite(str(sheet_path), sheet)
        summary["contact_sheet"] = str(sheet_path.resolve())
        _write_json(output_dir / "summary.json", summary)
        print(f"对齐抽检完成: {sheet_path}")
        return 0
    finally:
        controller.close()
        camera.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(1)
