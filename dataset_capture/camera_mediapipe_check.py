#!/usr/bin/env python3
"""不动电机的相机 + MediaPipe 预检。

用途:
    只确认相机画面、MediaPipe FaceLandmarker、blendshape/landmarks 输出是否正常。
    本脚本不会打开串口，也不会发送任何舵机指令。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

try:
    from .camera import CameraCapture, frame_stats, is_probably_black_frame
    from .config import (
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_NONBLACK_TIMEOUT_SECONDS,
        DEFAULT_CAMERA_WARMUP_SECONDS,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_MEDIAPIPE_CONFIDENCE,
        DIAGNOSTICS_ROOT,
        MODEL_PATH,
    )
    from .extractor import FaceExtractor
except ImportError:  # 兼容 python dataset_capture/camera_mediapipe_check.py 直接运行
    from camera import CameraCapture, frame_stats, is_probably_black_frame
    from config import (
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_NONBLACK_TIMEOUT_SECONDS,
        DEFAULT_CAMERA_WARMUP_SECONDS,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_MEDIAPIPE_CONFIDENCE,
        DIAGNOSTICS_ROOT,
        MODEL_PATH,
    )
    from extractor import FaceExtractor


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="只做相机和 MediaPipe 预检，不控制电机。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera-id", type=int, default=DEFAULT_CAMERA_ID, help="OpenCV camera id")
    parser.add_argument(
        "--camera-backend",
        choices=["auto", "dshow", "msmf"],
        default=DEFAULT_CAMERA_BACKEND,
        help="OpenCV 相机后端",
    )
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH, help="请求相机宽度")
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT, help="请求相机高度")
    parser.add_argument("--camera-fps", type=int, default=DEFAULT_CAMERA_FPS, help="请求相机 FPS")
    parser.add_argument("--camera-warmup-seconds", type=float, default=DEFAULT_CAMERA_WARMUP_SECONDS, help="打开相机后预热秒数")
    parser.add_argument("--camera-nonblack-timeout", type=float, default=DEFAULT_CAMERA_NONBLACK_TIMEOUT_SECONDS, help="等待非黑帧秒数")
    parser.add_argument("--black-mean-threshold", type=float, default=2.0, help="黑帧 mean 阈值")
    parser.add_argument("--black-max-threshold", type=int, default=8, help="黑帧 max 阈值")
    parser.add_argument("--frames", type=int, default=12, help="预检读取帧数")
    parser.add_argument("--interval", type=float, default=0.08, help="帧间隔秒数")
    parser.add_argument("--confidence", type=float, default=DEFAULT_MEDIAPIPE_CONFIDENCE, help="MediaPipe 人脸检测置信度")
    parser.add_argument(
        "--output",
        type=Path,
        default=DIAGNOSTICS_ROOT / "camera_mediapipe_check",
        help="输出目录",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    run_dir = args.output / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    camera = None
    extractor = None
    valid_results = []
    saved_frames: list[str] = []
    frame_rows: list[dict[str, object]] = []
    black_frames = 0
    try:
        camera = CameraCapture(
            args.camera_id,
            args.camera_width,
            args.camera_height,
            args.camera_fps,
            backend=args.camera_backend,
            warmup_frames=max(1, int(args.camera_warmup_seconds * max(1, args.camera_fps))),
        )
        extractor = FaceExtractor(MODEL_PATH, confidence=args.confidence)

        startup_frame, startup_stats, startup_attempts, startup_black = camera.wait_for_non_black(
            args.camera_nonblack_timeout,
            mean_threshold=args.black_mean_threshold,
            max_threshold=args.black_max_threshold,
        )
        if startup_frame is not None:
            startup_path = run_dir / "startup_check.png"
            cv2.imwrite(str(startup_path), startup_frame)
            print(
                f"启动相机检查: black={startup_black} attempts={startup_attempts} "
                f"mean={startup_stats.get('mean', 0):.2f} max={startup_stats.get('max', 0)} saved={startup_path}"
            )

        for i in range(args.frames):
            frame = camera.snapshot()
            if frame is None:
                print(f"[{i + 1}/{args.frames}] 相机读帧失败")
                time.sleep(args.interval)
                continue

            path = run_dir / f"frame_{i:03d}.png"
            cv2.imwrite(str(path), frame)
            saved_frames.append(str(path))
            stats = frame_stats(frame)
            is_black = is_probably_black_frame(
                frame,
                mean_threshold=args.black_mean_threshold,
                max_threshold=args.black_max_threshold,
            )
            if is_black:
                black_frames += 1
            frame_rows.append(
                {
                    "index": i,
                    "path": str(path),
                    "black": is_black,
                    **stats,
                }
            )

            if is_black:
                print(f"[{i + 1}/{args.frames}] 黑帧 mean={stats['mean']:.2f} max={stats['max']}，跳过 MediaPipe")
                time.sleep(args.interval)
                continue

            result = extractor.extract(frame)
            if result is None:
                print(f"[{i + 1}/{args.frames}] 未检测到人脸")
            else:
                valid_results.append(result)
                active = sorted(
                    result["blendshape"].items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:5]
                active_text = ", ".join(f"{name}={score:.3f}" for name, score in active)
                print(f"[{i + 1}/{args.frames}] OK top: {active_text}")

            time.sleep(args.interval)

        detection_rate = len(valid_results) / args.frames if args.frames else 0.0
        summary = {
            "camera_profile": camera.actual_profile if camera is not None else None,
            "model_path": str(MODEL_PATH),
            "frames_requested": args.frames,
            "frames_saved": len(saved_frames),
            "valid_frames": len(valid_results),
            "black_frames": black_frames,
            "detection_rate": detection_rate,
            "saved_frames": saved_frames,
            "frame_stats": frame_rows,
            "startup_black": startup_black if "startup_black" in locals() else None,
            "startup_stats": startup_stats if "startup_stats" in locals() else None,
            "blendshape_count": len(extractor.blend_names or []) if extractor else 0,
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print()
        print(f"输出目录: {run_dir}")
        print(f"检测成功: {len(valid_results)}/{args.frames} ({detection_rate:.1%})")
        print(f"黑帧数量: {black_frames}/{len(saved_frames)}")
        print(f"blendshape 数量: {summary['blendshape_count']}")
        return 0 if valid_results else 1
    finally:
        if extractor is not None:
            extractor.close()
        if camera is not None:
            camera.close()


if __name__ == "__main__":
    raise SystemExit(main())
