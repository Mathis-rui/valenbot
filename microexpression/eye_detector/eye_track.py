#!/usr/bin/env python3
"""眼内双目人脸追踪 —— 边做边建。

第 1 步：图像预处理（双目切分 + 旋转校正）。
第 2 步：MediaPipe(新版 tasks API) 人脸检测（人脸在画面哪、相对中心偏多少）。
模型：blaze_face_short_range.tflite（近距离人脸检测，~2m 内）。
"""

from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

_MODEL_PATH = str(Path(__file__).resolve().parent / "blaze_face_short_range.tflite")
_detector = None


# ---------------- 第 1 步：双目切分 + 旋转校正 ----------------
def split_and_rotate(dual_img):
    """双目原始图 (1600x600, 左右并排, 逆时针转了90°) -> (左眼图, 右眼图) 正常方向 600x800。"""
    w = dual_img.shape[1]
    half = w // 2
    left = cv2.rotate(dual_img[:, :half], cv2.ROTATE_90_CLOCKWISE)
    right = cv2.rotate(dual_img[:, half:], cv2.ROTATE_90_CLOCKWISE)
    return left, right


# ---------------- 第 2 步：MediaPipe 人脸检测（tasks API）----------------
def _get_detector(conf=0.5):
    """创建一次人脸检测器并缓存（重复创建会反复加载模型，慢）。"""
    global _detector
    if _detector is None:
        opts = mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=_MODEL_PATH),
            min_detection_confidence=conf,
        )
        _detector = mp_vision.FaceDetector.create_from_options(opts)
    return _detector


def detect_faces(img, conf=0.5, detect_width=384):
    """检测人脸。先把图缩小到 detect_width 宽再检测（提速好几倍；人脸归一化位置不受缩放影响，
       box 再按比例放大回原图）。返回列表，每张脸含 box/center/offset/score。
    """
    h, w = img.shape[:2]
    scale = detect_width / w if w > detect_width else 1.0
    proc = cv2.resize(img, (int(w * scale), int(h * scale))) if scale != 1.0 else img
    rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = _get_detector(conf).detect(mp_img)
    faces = []
    for d in res.detections:
        bb = d.bounding_box  # 缩小图上的像素
        x, y = int(bb.origin_x / scale), int(bb.origin_y / scale)  # 放大回原图
        bw, bh = int(bb.width / scale), int(bb.height / scale)
        cx, cy = x + bw // 2, y + bh // 2
        score = float(d.categories[0].score) if d.categories else 0.0
        faces.append({
            "box": (x, y, bw, bh),
            "center": (cx, cy),
            "offset": ((cx - w / 2) / w, (cy - h / 2) / h),
            "score": score,
        })
    return faces


def draw_faces(img, faces):
    """把人脸框、中心点、画面中心十字画上去，方便看效果。"""
    h, w = img.shape[:2]
    vis = img.copy()
    cv2.drawMarker(vis, (w // 2, h // 2), (255, 0, 0), cv2.MARKER_CROSS, 30, 2)  # 画面中心(蓝)
    for f in faces:
        x, y, bw, bh = f["box"]
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)             # 人脸框(绿)
        cv2.circle(vis, f["center"], 5, (0, 0, 255), -1)                         # 人脸中心(红)
        cv2.putText(vis, f"{f['score']:.2f}", (x, max(y - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return vis


if __name__ == "__main__":
    root = Path(__file__).resolve().parent

    # 第1步：眼内双目转正
    dual = cv2.imread(str(root / "cam1_eyecam.jpg"))
    left, right = split_and_rotate(dual)
    cv2.imwrite(str(root / "eye_left_corrected.jpg"), left)
    cv2.imwrite(str(root / "eye_right_corrected.jpg"), right)
    print(f"[第1步] 双目转正: 左右眼各 {left.shape[1]}x{left.shape[0]}")

    # 第2步：在转正的眼内画面(左/右眼)上检测人脸 —— 实战就是用这个
    for name, img in [("眼内左眼", left), ("眼内右眼", right)]:
        faces = detect_faces(img)
        print(f"[第2步] {name}: 检测到 {len(faces)} 张脸")
        for i, f in enumerate(faces):
            ox, oy = f["offset"]
            print(f"   脸{i+1}: 框={f['box']} 中心={f['center']} 偏移=(左右{ox:+.2f}, 上下{oy:+.2f}) 置信={f['score']:.2f}")
    cv2.imwrite(str(root / "face_detect_eye.jpg"), draw_faces(left, detect_faces(left)))
    print("已存可视化: face_detect_eye.jpg (眼内左眼)")
