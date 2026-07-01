"""MediaPipe FaceLandmarker 提取 blendshape 与 landmarks。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _import_official_mediapipe() -> tuple[Any, Any, Any]:
    """导入 pip/conda 的 mediapipe，避免被项目里的 mediapipe/ 文件夹遮蔽。"""
    removed: list[str] = []
    for entry in list(sys.path):
        try:
            resolved = Path(entry or ".").resolve()
        except OSError:
            continue
        if resolved == PROJECT_ROOT:
            sys.path.remove(entry)
            removed.append(entry)

    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    finally:
        for entry in reversed(removed):
            sys.path.insert(0, entry)

    module_file = Path(getattr(mp, "__file__", "")).resolve()
    if PROJECT_ROOT in module_file.parents:
        raise RuntimeError(
            "导入到的是项目目录下的 mediapipe/，不是官方 mediapipe 包。"
            "请使用 `python dataset_capture/collect.py` 运行。"
        )
    return mp, mp_python, vision


class FaceExtractor:
    """封装 MediaPipe FaceLandmarker。"""

    def __init__(self, model_path: Path, confidence: float = 0.9):
        if not model_path.exists():
            raise FileNotFoundError(f"找不到 MediaPipe 模型文件: {model_path}")

        mp, mp_python, vision = _import_official_mediapipe()
        base_options = mp_python.BaseOptions(
            model_asset_path=str(model_path),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._mp = mp
        self._detector = vision.FaceLandmarker.create_from_options(options)
        self.blend_names: list[str] | None = None

    def extract(self, frame_bgr: np.ndarray) -> dict[str, Any] | None:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._detector.detect(mp_image)
        if not result.face_landmarks or not result.face_blendshapes:
            return None

        landmarks = result.face_landmarks[0]
        blendshapes = result.face_blendshapes[0]
        lm_array = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
        bs_dict = {cat.category_name: float(cat.score) for cat in blendshapes}
        if self.blend_names is None:
            self.blend_names = list(bs_dict.keys())
        return {"blendshape": bs_dict, "landmarks": lm_array}

    def close(self) -> None:
        self._detector.close()


def aggregate_results(
    results: list[dict[str, Any]],
    blend_names: list[str],
) -> tuple[dict[str, float], np.ndarray, dict[str, float]]:
    """对一个姿态的有效 burst 结果取均值，并计算帧内稳定性。"""
    if not results:
        raise ValueError("aggregate_results 需要至少一个有效检测结果")

    blend_vectors = np.array(
        [[result["blendshape"].get(name, 0.0) for name in blend_names] for result in results],
        dtype=np.float32,
    )
    landmark_stack = np.stack([result["landmarks"] for result in results], axis=0).astype(np.float32)
    blend_mean = blend_vectors.mean(axis=0)
    landmarks_mean = landmark_stack.mean(axis=0)
    blend_std = blend_vectors.std(axis=0)
    landmark_delta = landmark_stack - landmarks_mean[None, :, :]
    landmark_l2 = np.linalg.norm(landmark_delta, axis=2)
    stability = {
        "burst_blend_std_mean": float(blend_std.mean()),
        "burst_blend_std_max": float(blend_std.max()),
        "burst_landmark_mean_l2_std": float(landmark_l2.mean()),
        "burst_landmark_max_l2_std": float(landmark_l2.max()),
    }
    return dict(zip(blend_names, blend_mean.tolist())), landmarks_mean, stability
