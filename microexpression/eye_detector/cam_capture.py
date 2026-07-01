#!/usr/bin/env python3
"""Grab one frame from Logi(id0) and dual eye-cam(id1) for hardware inspection. Read-only."""
import cv2

specs = [(0, "logi", 1920, 1080), (1, "eyecam", 1600, 600)]
for i, name, w, h in specs:
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"id {i} ({name}): cannot open")
        cap.release()
        continue
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    for _ in range(12):  # warmup
        cap.read()
    ret, frame = cap.read()
    if ret:
        out = f"cam{i}_{name}.jpg"
        cv2.imwrite(out, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"saved {out} shape={frame.shape}")
    else:
        print(f"id {i} ({name}): read failed")
    cap.release()
