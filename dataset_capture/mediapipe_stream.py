#!/usr/bin/env python3
"""MediaPipe 实时 HTTP 预览流。

只打开相机和 MediaPipe，不打开串口，不发送任何舵机指令。
浏览器访问 http://127.0.0.1:8765/ 即可查看叠加 landmarks 与 top blendshape 的画面。
"""

from __future__ import annotations

import argparse
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

try:
    from .camera import CameraCapture
    from .config import (
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_MEDIAPIPE_CONFIDENCE,
        MODEL_PATH,
    )
    from .extractor import FaceExtractor
except ImportError:  # 兼容 python dataset_capture/mediapipe_stream.py 直接运行
    from camera import CameraCapture
    from config import (
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_MEDIAPIPE_CONFIDENCE,
        MODEL_PATH,
    )
    from extractor import FaceExtractor


class StreamState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.status = "starting"
        self.frame_count = 0
        self.detected_count = 0
        self.running = True

    def update(self, jpeg: bytes, detected: bool) -> None:
        with self.lock:
            self.jpeg = jpeg
            self.frame_count += 1
            if detected:
                self.detected_count += 1
            rate = self.detected_count / self.frame_count if self.frame_count else 0.0
            self.status = f"frames={self.frame_count}, detected={self.detected_count}, rate={rate:.1%}"

    def snapshot(self) -> tuple[bytes | None, str]:
        with self.lock:
            return self.jpeg, self.status


def _draw_overlay(frame: np.ndarray, result: dict | None, status: str) -> tuple[np.ndarray, bool]:
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    detected = result is not None

    if result is not None:
        landmarks = result["landmarks"]
        for x, y, _z in landmarks:
            px = int(float(x) * w)
            py = int(float(y) * h)
            cv2.circle(annotated, (px, py), 1, (0, 255, 0), -1)

        active = sorted(
            result["blendshape"].items(),
            key=lambda item: item[1],
            reverse=True,
        )[:8]
        y0 = 28
        for name, score in active:
            cv2.putText(
                annotated,
                f"{name}: {score:.3f}",
                (12, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            y0 += 24
    else:
        cv2.putText(
            annotated,
            "NO FACE",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        status,
        (12, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated, detected


def _capture_loop(args: argparse.Namespace, state: StreamState) -> None:
    camera = None
    extractor = None
    try:
        camera = CameraCapture(
            args.camera_id,
            args.camera_width,
            args.camera_height,
            args.camera_fps,
            backend=args.camera_backend,
        )
        extractor = FaceExtractor(MODEL_PATH, confidence=args.confidence)
        interval = 1.0 / max(1.0, args.stream_fps)

        while state.running:
            started = time.time()
            frame = camera.snapshot()
            if frame is None:
                time.sleep(interval)
                continue

            result = extractor.extract(frame)
            jpeg_frame, detected = _draw_overlay(frame, result, state.status)
            if args.max_width and jpeg_frame.shape[1] > args.max_width:
                scale = args.max_width / jpeg_frame.shape[1]
                jpeg_frame = cv2.resize(
                    jpeg_frame,
                    (args.max_width, int(jpeg_frame.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            ok, encoded = cv2.imencode(".jpg", jpeg_frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
            if ok:
                state.update(encoded.tobytes(), detected)

            elapsed = time.time() - started
            time.sleep(max(0.0, interval - elapsed))
    except Exception as exc:
        with state.lock:
            state.status = f"ERROR: {exc}"
        raise
    finally:
        if extractor is not None:
            extractor.close()
        if camera is not None:
            camera.close()


class StreamHandler(BaseHTTPRequestHandler):
    state: StreamState

    def log_message(self, _format: str, *args) -> None:
        return None

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            self._send_index()
            return
        if self.path == "/status":
            _jpeg, status = self.state.snapshot()
            body = status.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/stream.mjpg":
            self._send_stream()
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def _send_index(self) -> None:
        body = b"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>MediaPipe Stream</title>
  <style>
    body { margin: 0; background: #111; color: #eee; font-family: Arial, sans-serif; }
    .bar { padding: 10px 14px; background: #222; }
    img { display: block; max-width: 100vw; max-height: calc(100vh - 44px); margin: 0 auto; }
  </style>
</head>
<body>
  <div class="bar">MediaPipe live preview - no motor control</div>
  <img src="/stream.mjpg" />
</body>
</html>
"""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        while self.state.running:
            jpeg, _status = self.state.snapshot()
            if jpeg is None:
                time.sleep(0.05)
                continue
            try:
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                break


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="浏览器实时查看 MediaPipe landmarks/blendshape，不控制电机。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP 监听地址")
    parser.add_argument("--port", type=int, default=8765, help="HTTP 端口")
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
    parser.add_argument("--confidence", type=float, default=DEFAULT_MEDIAPIPE_CONFIDENCE, help="MediaPipe 检测置信度")
    parser.add_argument("--stream-fps", type=float, default=8.0, help="HTTP 输出帧率")
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG 质量 1-100")
    parser.add_argument("--max-width", type=int, default=1280, help="网页输出最大宽度，0 表示不缩放")
    return parser


def main() -> int:
    args = _parser().parse_args()
    state = StreamState()
    StreamHandler.state = state

    worker = threading.Thread(target=_capture_loop, args=(args, state), daemon=True)
    worker.start()

    server = ThreadingHTTPServer((args.host, args.port), StreamHandler)
    print("MediaPipe 实时预览已启动，不会控制电机。")
    print(f"打开: http://{args.host}:{args.port}/")
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.running = False
        server.shutdown()
        server.server_close()
        worker.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
