"""Logi 相机读取与短 burst 采样。"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np


BACKEND_ALIASES = {
    "auto": 0,
    "any": 0,
    "dshow": cv2.CAP_DSHOW,
    "directshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
}


def backend_to_api(backend: str) -> int:
    key = backend.strip().lower()
    if key not in BACKEND_ALIASES:
        raise ValueError(f"未知 camera backend: {backend}，可选 auto/dshow/msmf")
    return BACKEND_ALIASES[key]


def frame_stats(frame: np.ndarray) -> dict[str, float | int]:
    """返回一帧的基础亮度统计，用于诊断黑帧/遮挡。"""
    return {
        "mean": float(np.mean(frame)),
        "std": float(np.std(frame)),
        "min": int(np.min(frame)),
        "max": int(np.max(frame)),
    }


def is_probably_black_frame(
    frame: np.ndarray,
    mean_threshold: float = 2.0,
    max_threshold: int = 8,
) -> bool:
    """判断一帧是否接近全黑。

    Logi/Windows 偶尔会返回分辨率正确但像素全 0 的帧。这个判断只用于启动
    诊断和保护采集流程，不替代 MediaPipe 人脸检测。
    """
    stats = frame_stats(frame)
    return stats["mean"] <= mean_threshold and stats["max"] <= max_threshold


class CameraCapture:
    """OpenCV 相机封装。

    Logi 的曝光/白平衡/对焦建议在 Logi 软件里手动锁定；这里仅设置并记录
    width/height/fps，实际是否生效取决于系统驱动。
    """

    def __init__(
        self,
        camera_id: int,
        width: int,
        height: int,
        fps: int,
        backend: str = "auto",
        warmup_frames: int = 60,
        warmup_interval: float = 0.03,
    ):
        self.camera_id = camera_id
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps
        self.requested_backend = backend
        self._cap = cv2.VideoCapture(camera_id, backend_to_api(backend))
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开相机 camera_id={camera_id}, backend={backend}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        for _ in range(max(0, warmup_frames)):
            self._cap.read()
            if warmup_interval > 0:
                time.sleep(warmup_interval)

    @property
    def actual_profile(self) -> dict[str, float | int | str]:
        return {
            "camera_id": self.camera_id,
            "requested_width": self.requested_width,
            "requested_height": self.requested_height,
            "requested_fps": self.requested_fps,
            "requested_backend": self.requested_backend,
            "actual_width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "actual_height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "actual_fps": float(self._cap.get(cv2.CAP_PROP_FPS)),
            "backend": self._cap.getBackendName(),
        }

    def snapshot(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        return frame if ok else None

    def wait_for_non_black(
        self,
        timeout_s: float,
        interval_s: float = 0.1,
        mean_threshold: float = 2.0,
        max_threshold: int = 8,
    ) -> tuple[np.ndarray | None, dict[str, float | int], int, bool]:
        """等待相机返回非黑帧。

        返回: (最后一帧, 最后一帧统计, 尝试次数, 是否仍然为黑帧)。
        """
        deadline = time.time() + max(0.0, timeout_s)
        attempts = 0
        last_frame = None
        last_stats: dict[str, float | int] = {}

        while True:
            attempts += 1
            frame = self.snapshot()
            if frame is not None:
                stats = frame_stats(frame)
                last_frame = frame
                last_stats = stats
                if not is_probably_black_frame(frame, mean_threshold, max_threshold):
                    return frame, stats, attempts, False

            if time.time() >= deadline:
                break
            if interval_s > 0:
                time.sleep(interval_s)

        return last_frame, last_stats, attempts, True

    def capture_burst(self, count: int, interval_s: float) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for i in range(count):
            frame = self.snapshot()
            if frame is not None:
                frames.append(frame)
            if i < count - 1 and interval_s > 0:
                time.sleep(interval_s)
        return frames

    def flush_frames(self, count: int, interval_s: float = 0.0) -> int:
        """丢弃相机缓冲帧，避免电机新姿态后读到旧画面。"""
        flushed = 0
        for i in range(max(0, count)):
            ok, _frame = self._cap.read()
            if ok:
                flushed += 1
            if i < count - 1 and interval_s > 0:
                time.sleep(interval_s)
        return flushed

    def save_preview(self, output_dir: Path, count: int = 3) -> list[str]:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        for i, frame in enumerate(self.capture_burst(count, 0.12)):
            path = output_dir / f"preview_{i:02d}.png"
            cv2.imwrite(str(path), frame)
            paths.append(str(path))
        return paths

    def close(self) -> None:
        self._cap.release()
