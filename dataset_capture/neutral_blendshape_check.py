#!/usr/bin/env python3
"""采集 hardware_neutral 下的 MediaPipe blendshape 偏置。"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

try:
    from .camera import CameraCapture
    from .config import (
        DEFAULT_BAUD,
        DEFAULT_BURST_INTERVAL,
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_FLUSH_FRAMES,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_MEDIAPIPE_CONFIDENCE,
        DEFAULT_MODE,
        DEFAULT_STABILIZE_WAIT,
        DIAGNOSTICS_ROOT,
        MODEL_PATH,
        pose_command,
    )
    from .extractor import FaceExtractor, aggregate_results
    from .hardware import SerialServoController
except ImportError:
    from camera import CameraCapture
    from config import (
        DEFAULT_BAUD,
        DEFAULT_BURST_INTERVAL,
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_FLUSH_FRAMES,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_MEDIAPIPE_CONFIDENCE,
        DEFAULT_MODE,
        DEFAULT_STABILIZE_WAIT,
        DIAGNOSTICS_ROOT,
        MODEL_PATH,
        pose_command,
    )
    from extractor import FaceExtractor, aggregate_results
    from hardware import SerialServoController


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="发送 hardware_neutral，采集几帧并汇总 MediaPipe blendshape 偏置。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", required=True, help="串口端口，例如 COM5")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    parser.add_argument("--mode", type=int, default=DEFAULT_MODE)
    parser.add_argument("--camera-id", type=int, default=DEFAULT_CAMERA_ID)
    parser.add_argument("--camera-backend", choices=["auto", "dshow", "msmf"], default=DEFAULT_CAMERA_BACKEND)
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=DEFAULT_CAMERA_FPS)
    parser.add_argument("--confidence", type=float, default=DEFAULT_MEDIAPIPE_CONFIDENCE)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--burst-interval", type=float, default=DEFAULT_BURST_INTERVAL)
    parser.add_argument("--stabilize-wait", type=float, default=DEFAULT_STABILIZE_WAIT)
    parser.add_argument("--camera-flush-frames", type=int, default=DEFAULT_CAMERA_FLUSH_FRAMES)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument(
        "--output",
        type=Path,
        default=DIAGNOSTICS_ROOT / "neutral_blendshape_check",
        help="输出根目录",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    run_dir = args.output / datetime.now().strftime("%Y%m%d_%H%M%S")
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    controller = SerialServoController(args.port, args.baud, args.mode)
    camera = None
    extractor = None
    try:
        values = pose_command("hardware_neutral")
        controller.send(values)
        time.sleep(args.stabilize_wait)

        camera = CameraCapture(
            args.camera_id,
            args.camera_width,
            args.camera_height,
            args.camera_fps,
            backend=args.camera_backend,
            warmup_frames=max(1, int(2 * max(1, args.camera_fps))),
        )
        extractor = FaceExtractor(MODEL_PATH, confidence=args.confidence)
        camera.flush_frames(args.camera_flush_frames, 0.0)
        frames = camera.capture_burst(args.frames, args.burst_interval)

        results = []
        frame_paths = []
        for index, frame in enumerate(frames):
            path = frames_dir / f"neutral_{index:03d}.png"
            cv2.imwrite(str(path), frame)
            frame_paths.append(str(path))
            result = extractor.extract(frame)
            if result is not None:
                results.append(result)

        if not results or extractor.blend_names is None:
            raise RuntimeError("hardware_neutral 下没有检测到有效人脸")

        blend_mean, _landmarks_mean, burst_stability = aggregate_results(results, extractor.blend_names)
        top = sorted(blend_mean.items(), key=lambda item: item[1], reverse=True)[: args.top_k]
        summary = {
            "status": "ok",
            "pose": "hardware_neutral",
            "run_dir": str(run_dir),
            "camera_actual_profile": camera.actual_profile,
            "frames_requested": args.frames,
            "frames_saved": len(frame_paths),
            "valid_frames": len(results),
            "detection_rate": len(results) / args.frames if args.frames else 0.0,
            "frame_paths": frame_paths,
            "blendshape_mean": blend_mean,
            "top_blendshape_mean": [{"name": name, "value": value} for name, value in top],
            "burst_stability": burst_stability,
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"输出目录: {run_dir}")
        print(f"有效帧: {len(results)}/{args.frames}")
        print("top blendshape:")
        for name, value in top:
            print(f"  {name}: {value:.6f}")
        return 0
    finally:
        controller.close()
        if extractor is not None:
            extractor.close()
        if camera is not None:
            camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
