#!/usr/bin/env python3
"""Windows/本机摄像头 ID 探测工具。

OpenCV 的 camera_id 不一定等于 Windows 设置里的默认摄像头。这个脚本会尝试
多个 ID 和后端，并把能打开的画面保存下来，方便肉眼确认哪个是 Logi。
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import cv2

try:
    from .camera import backend_to_api, frame_stats, is_probably_black_frame
    from .config import DIAGNOSTICS_ROOT
except ImportError:  # 兼容 python dataset_capture/camera_probe.py 直接运行
    from camera import backend_to_api, frame_stats, is_probably_black_frame
    from config import DIAGNOSTICS_ROOT


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="探测 OpenCV 摄像头 ID，并保存每个可用 ID 的截图。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--max-id", type=int, default=8, help="尝试 0 到 max-id-1")
    parser.add_argument("--backend", choices=["auto", "dshow", "msmf"], default="dshow", help="Windows 推荐 dshow")
    parser.add_argument("--width", type=int, default=1280, help="请求宽度")
    parser.add_argument("--height", type=int, default=720, help="请求高度")
    parser.add_argument("--fps", type=int, default=30, help="请求 FPS")
    parser.add_argument("--warmup-frames", type=int, default=30, help="每个相机读取多少帧后保存最后一帧")
    parser.add_argument("--black-mean-threshold", type=float, default=2.0, help="黑帧 mean 阈值")
    parser.add_argument("--black-max-threshold", type=int, default=8, help="黑帧 max 阈值")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="额外尝试的 OpenCV source 字符串，例如 video=MX Brio 705 for Business",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DIAGNOSTICS_ROOT / "camera_probe",
        help="截图输出目录",
    )
    return parser


def _safe_name(value: object) -> str:
    text = str(value)
    text = re.sub(r"[^0-9A-Za-z._-]+", "_", text).strip("_")
    return text[:80] or "source"


def _open_capture(source: int | str, backend: str) -> cv2.VideoCapture:
    return cv2.VideoCapture(source, backend_to_api(backend))


def _probe_one(args: argparse.Namespace, output_dir: Path, source: int | str) -> bool:
    cap = _open_capture(source, args.backend)
    label = f"[{source}]"
    if not cap.isOpened():
        print(f"{label} 无法打开")
        cap.release()
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    frame = None
    for _ in range(max(1, args.warmup_frames)):
        ok, candidate = cap.read()
        if ok:
            frame = candidate
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
    backend_name = cap.getBackendName()
    cap.release()

    if frame is None:
        print(f"{label} 已打开但读帧失败 backend={backend_name}")
        return False

    stats = frame_stats(frame)
    black = is_probably_black_frame(
        frame,
        mean_threshold=args.black_mean_threshold,
        max_threshold=args.black_max_threshold,
    )
    path = output_dir / f"camera_{_safe_name(source)}_{args.backend}.png"
    cv2.imwrite(str(path), frame)
    print(
        f"{label} OK backend={backend_name} actual={actual_width}x{actual_height}@{actual_fps:.1f} "
        f"black={black} mean={stats['mean']:.2f} max={stats['max']} saved={path}"
    )
    return True


def main() -> int:
    args = _parser().parse_args()
    output_dir = args.output / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"输出目录: {output_dir}")
    print("如果某张图是 Logi 画面，就把对应 ID 用在 --camera-id。")
    print()

    found = 0
    for camera_id in range(args.max_id):
        if _probe_one(args, output_dir, camera_id):
            found += 1

    for source in args.source:
        if _probe_one(args, output_dir, source):
            found += 1

    if found == 0:
        print("没有找到可读帧。请确认相机未被 Logi 软件/其他程序独占。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
