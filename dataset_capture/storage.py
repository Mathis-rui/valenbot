"""数据落盘工具。"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

try:
    from .config import CHANNEL_NAMES
    from .hardware import build_frame, frame_hex, normalize_command
except ImportError:  # 兼容 python dataset_capture/collect.py 直接运行
    from config import CHANNEL_NAMES
    from hardware import build_frame, frame_hex, normalize_command


def _import_cv2():
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境没有安装 opencv-python，无法保存采集图像。") from exc
    return cv2


def _import_numpy():
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境没有安装 numpy，无法保存 dataset.npz。") from exc
    return np


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    try:
        np = _import_numpy()
    except RuntimeError:
        np = None
    if np is not None:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
    raise TypeError(f"{type(value)!r} is not JSON serializable")


def make_run_dir(output_root: Path, name: str | None) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    base = name or f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = output_root / base
    if not run_dir.exists():
        run_dir.mkdir(parents=True)
        return run_dir

    for idx in range(1, 1000):
        candidate = output_root / f"{base}_{idx:03d}"
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
    raise RuntimeError(f"无法创建 run 目录，名称重复过多: {base}")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def write_command_plan(
    path: Path,
    commands: list[dict[str, Any]],
    mode: int,
    specs: dict,
) -> None:
    header = (
        [
            "sample_index",
            "body_sample_index",
            "region",
            "sampling_mode",
            "moving_channels",
            "anchor_group",
            "anchor_repeat_index",
            "frame_hex",
            "clipped_channels",
            "risky_channels",
        ]
        + CHANNEL_NAMES
        + [f"{name}_norm" for name in CHANNEL_NAMES]
    )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for command in commands:
            values = command["values"]
            writer.writerow(
                [
                    command["sample_index"],
                    command.get("body_sample_index", ""),
                    command["region"],
                    command.get("sampling_mode", "random"),
                    "|".join(command.get("moving_channels", [])),
                    command.get("anchor_group", ""),
                    command.get("anchor_repeat_index", ""),
                    frame_hex(build_frame(values, mode)),
                    "|".join(command["clipped_channels"]),
                    "|".join(command["risky_channels"]),
                    *values,
                    *normalize_command(values, specs),
                ]
            )


class DatasetWriter:
    """采集结果缓冲并统一保存。"""

    def __init__(self, run_dir: Path, specs: dict):
        self.run_dir = run_dir
        self.preview_dir = run_dir / "preview"
        self.samples_dir = run_dir / "samples"
        self.failure_frames_dir = run_dir / "failure_frames"
        self.specs = specs
        self._motor: list[list[int]] = []
        self._motor_norm: list[list[float]] = []
        self._blendshape: list[dict[str, float]] = []
        self._landmarks: list[np.ndarray] = []
        self._rows: list[dict[str, Any]] = []
        self._failures: list[dict[str, Any]] = []
        self._blend_names: list[str] | None = None

    def save_sample_frame(self, frame: np.ndarray, sample_index: int) -> str:
        cv2 = _import_cv2()
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        path = self.samples_dir / f"sample_{sample_index:05d}.png"
        cv2.imwrite(str(path), frame)
        return str(path)

    def save_failure_frame(self, frame: np.ndarray, sample_index: int) -> str:
        cv2 = _import_cv2()
        self.failure_frames_dir.mkdir(parents=True, exist_ok=True)
        path = self.failure_frames_dir / f"failure_{sample_index:05d}.png"
        cv2.imwrite(str(path), frame)
        return str(path)

    def add_sample(
        self,
        sample_index: int,
        region: str,
        values: list[int],
        blendshape: dict[str, float],
        landmarks: np.ndarray,
        burst_frames: int,
        valid_frames: int,
        clipped_channels: Iterable[str],
        risky_channels: Iterable[str],
        burst_stability: dict[str, float] | None = None,
        frame_path: str = "",
        sampling_mode: str = "random",
        moving_channels: Iterable[str] = (),
        body_sample_index: int | None = None,
        anchor_group: str = "",
        anchor_repeat_index: int | None = None,
    ) -> None:
        np = _import_numpy()
        if self._blend_names is None:
            self._blend_names = list(blendshape.keys())

        detection_rate = valid_frames / burst_frames if burst_frames > 0 else 0.0
        stability = burst_stability or {}
        self._motor.append(list(values))
        self._motor_norm.append(normalize_command(values, self.specs))
        self._blendshape.append(dict(blendshape))
        self._landmarks.append(landmarks.astype(np.float32))
        self._rows.append(
            {
                "sample_index": sample_index,
                "body_sample_index": "" if body_sample_index is None else body_sample_index,
                "region": region,
                "sampling_mode": sampling_mode,
                "moving_channels": "|".join(moving_channels),
                "anchor_group": anchor_group,
                "anchor_repeat_index": "" if anchor_repeat_index is None else anchor_repeat_index,
                "burst_frames": burst_frames,
                "valid_frames": valid_frames,
                "detection_rate": detection_rate,
                "burst_blend_std_mean": float(stability.get("burst_blend_std_mean", 0.0)),
                "burst_blend_std_max": float(stability.get("burst_blend_std_max", 0.0)),
                "burst_landmark_mean_l2_std": float(
                    stability.get("burst_landmark_mean_l2_std", 0.0)
                ),
                "burst_landmark_max_l2_std": float(
                    stability.get("burst_landmark_max_l2_std", 0.0)
                ),
                "clipped_channels": "|".join(clipped_channels),
                "risky_channels": "|".join(risky_channels),
                "frame_path": frame_path,
            }
        )

    def add_failure(
        self,
        sample_index: int,
        region: str,
        values: list[int],
        reason: str,
        detail: str = "",
        frame_path: str = "",
        sampling_mode: str = "random",
        moving_channels: Iterable[str] = (),
        body_sample_index: int | None = None,
        anchor_group: str = "",
        anchor_repeat_index: int | None = None,
    ) -> None:
        row = {
            "sample_index": sample_index,
            "body_sample_index": "" if body_sample_index is None else body_sample_index,
            "region": region,
            "sampling_mode": sampling_mode,
            "moving_channels": "|".join(moving_channels),
            "anchor_group": anchor_group,
            "anchor_repeat_index": "" if anchor_repeat_index is None else anchor_repeat_index,
            "reason": reason,
            "detail": detail,
            "frame_path": frame_path,
        }
        row.update({name: value for name, value in zip(CHANNEL_NAMES, values)})
        self._failures.append(row)

    def save(self) -> None:
        self._save_dataset()
        self._save_failures()

    def _save_dataset(self) -> None:
        if not self._motor:
            return

        np = _import_numpy()
        blend_names = self._blend_names or []
        motor_arr = np.array(self._motor, dtype=np.uint8)
        motor_norm_arr = np.array(self._motor_norm, dtype=np.float32)
        blend_arr = np.array(
            [[row.get(name, 0.0) for name in blend_names] for row in self._blendshape],
            dtype=np.float32,
        )
        landmark_arr = np.array(self._landmarks, dtype=np.float32)

        np.savez_compressed(
            self.run_dir / "dataset.npz",
            motor=motor_arr,
            motor_normalized=motor_norm_arr,
            blendshape=blend_arr,
            landmarks=landmark_arr,
            channel_names=np.array(CHANNEL_NAMES),
            blendshape_names=np.array(blend_names),
            sample_index=np.array([row["sample_index"] for row in self._rows], dtype=np.int32),
            detection_rate=np.array([row["detection_rate"] for row in self._rows], dtype=np.float32),
            burst_blend_std_mean=np.array(
                [row["burst_blend_std_mean"] for row in self._rows], dtype=np.float32
            ),
            burst_blend_std_max=np.array(
                [row["burst_blend_std_max"] for row in self._rows], dtype=np.float32
            ),
            burst_landmark_mean_l2_std=np.array(
                [row["burst_landmark_mean_l2_std"] for row in self._rows], dtype=np.float32
            ),
            burst_landmark_max_l2_std=np.array(
                [row["burst_landmark_max_l2_std"] for row in self._rows], dtype=np.float32
            ),
            region=np.array([row["region"] for row in self._rows]),
            sampling_mode=np.array([row["sampling_mode"] for row in self._rows]),
            moving_channels=np.array([row["moving_channels"] for row in self._rows]),
            anchor_group=np.array([row["anchor_group"] for row in self._rows]),
            anchor_repeat_index=np.array([row["anchor_repeat_index"] for row in self._rows]),
            body_sample_index=np.array([row["body_sample_index"] for row in self._rows]),
        )

        csv_header = (
            [
                "sample_index",
                "body_sample_index",
                "region",
                "sampling_mode",
                "moving_channels",
                "anchor_group",
                "anchor_repeat_index",
                "burst_frames",
                "valid_frames",
                "detection_rate",
                "burst_blend_std_mean",
                "burst_blend_std_max",
                "burst_landmark_mean_l2_std",
                "burst_landmark_max_l2_std",
                "clipped_channels",
                "risky_channels",
                "frame_path",
            ]
            + CHANNEL_NAMES
            + [f"{name}_norm" for name in CHANNEL_NAMES]
            + blend_names
        )
        with (self.run_dir / "dataset.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(csv_header)
            for row, motor, motor_norm, blend in zip(
                self._rows, self._motor, self._motor_norm, self._blendshape
            ):
                writer.writerow(
                    [
                        row["sample_index"],
                        row["body_sample_index"],
                        row["region"],
                        row["sampling_mode"],
                        row["moving_channels"],
                        row["anchor_group"],
                        row["anchor_repeat_index"],
                        row["burst_frames"],
                        row["valid_frames"],
                        row["detection_rate"],
                        row["burst_blend_std_mean"],
                        row["burst_blend_std_max"],
                        row["burst_landmark_mean_l2_std"],
                        row["burst_landmark_max_l2_std"],
                        row["clipped_channels"],
                        row["risky_channels"],
                        row["frame_path"],
                        *motor,
                        *motor_norm,
                        *[blend.get(name, 0.0) for name in blend_names],
                    ]
                )

    def _save_failures(self) -> None:
        path = self.run_dir / "failures.csv"
        fieldnames = [
            "sample_index",
            "body_sample_index",
            "region",
            "sampling_mode",
            "moving_channels",
            "anchor_group",
            "anchor_repeat_index",
            "reason",
            "detail",
            "frame_path",
            *CHANNEL_NAMES,
        ]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self._failures:
                writer.writerow(row)
