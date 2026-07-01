#!/usr/bin/env python3
"""实时人脸追踪（双线程版）。

眼内摄像头硬件只有 ~10fps，所以拆成两个线程：
  后台线程：读摄像头 → 转正 → 检测人脸 → 视觉伺服算"眼球目标角度"（约 10fps，受摄像头限制）
  主  线程：把眼球平滑地滑向最新目标 + 发串口（高频，约 50fps）→ 眼球动作流畅不卡
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from eye_track import split_and_rotate, detect_faces
from face_tracker import FaceTracker
from eye_gaze import gaze_to_servo, load_calib
from dataset_capture.config import CHANNEL_NAMES, neutral_command


def build_command(theta, psi, calib):
    servo = gaze_to_servo(theta, psi, calib)
    cmd = neutral_command()
    for ch, v in servo.items():
        cmd[CHANNEL_NAMES.index(ch)] = int(round(v))
    return cmd


def open_serial(port, baud=115200):
    import serial
    return serial.Serial(port, baud, timeout=0.2)


def send_frame(ser, cmd, mode=0):
    ser.write(bytes([0xAA, mode, *[int(c) & 0xFF for c in cmd], 0x55]))


def pick_offset(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: f["box"][2] * f["box"][3])["offset"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-id", type=int, default=1)
    ap.add_argument("--cam-width", type=int, default=800)    # 请求800x300→实际640x240, 25fps(vs1600x600的10fps)
    ap.add_argument("--cam-height", type=int, default=300)
    ap.add_argument("--eye", choices=["left", "right"], default="left")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--no-serial", dest="serial", action="store_false")
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--gain", type=float, default=40.0)       # 视觉伺服增益(度/秒每单位offset, 帧率无关)
    ap.add_argument("--ctrl-fps", type=float, default=60.0)   # 主线程眼球控制+串口输出频率
    ap.add_argument("--det-fps", type=float, default=60.0)    # 检测线程限速(不用更高, 省CPU)
    ap.add_argument("--ctrl-smooth", type=float, default=0.30)  # 眼球滑向目标的平滑(主线程每帧)
    ap.add_argument("--sign-lr", type=float, default=1.0)
    ap.add_argument("--sign-ud", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    calib = load_calib()
    # 后台线程做视觉伺服累积，输出"目标角度"；smooth=1 让它直接给目标（平滑交给主线程）
    tracker = FaceTracker(gain=args.gain, sign_lr=args.sign_lr, sign_ud=args.sign_ud,
                          max_angle=calib.max_angle_deg, smooth=1.0)

    if args.test:
        dual = cv2.imread(str(HERE / "cam1_eyecam.jpg"))
        left, right = split_and_rotate(dual)
        eye_img = left if args.eye == "left" else right
        offset = pick_offset(detect_faces(eye_img))
        theta, psi = tracker.update(offset)
        cmd = build_command(theta, psi, calib)
        print(f"[干跑] 脸 offset={offset} -> 眼球 上下{theta:+.2f} 左右{psi:+.2f} "
              f"S5-S8={[cmd[CHANNEL_NAMES.index(c)] for c in ('S5','S6','S7','S8')]}")
        return

    cap = cv2.VideoCapture(args.camera_id, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ser = open_serial(args.port) if args.serial else None

    state = {"target": (0.0, 0.0), "offset": None, "det_frames": 0}
    stop = {"v": False}

    # ---- 后台线程：读摄像头 + 检测 + 视觉伺服（受摄像头限制 ~10fps）----
    def capture_loop():
        last = time.monotonic()
        det_interval = 1.0 / max(args.det_fps, 1.0)
        while not stop["v"]:
            loop_t = time.monotonic()
            ok, dual = cap.read()
            if not ok:
                continue
            now2 = time.monotonic()
            dt = now2 - last                        # 距上一帧的秒数(按时间步进用)
            last = now2
            left, right = split_and_rotate(dual)
            eye_img = left if args.eye == "left" else right
            offset = pick_offset(detect_faces(eye_img))
            theta, psi = tracker.update(offset, dt)  # 视觉伺服累积出目标角度(帧率无关)
            state["target"] = (theta, psi)
            state["offset"] = offset
            state["det_frames"] += 1
            extra = det_interval - (time.monotonic() - loop_t)  # 限速到 det_fps, 省CPU
            if extra > 0:
                time.sleep(extra)

    th = threading.Thread(target=capture_loop, daemon=True)
    th.start()
    print(f"双线程实时追踪: 摄像头 id{args.camera_id} {args.eye}眼, "
          f"控制 {args.ctrl_fps:.0f}fps, 串口={'COM '+args.port if ser else '关'}")

    # ---- 主线程：高频平滑眼球到目标 + 串口 ----
    psi_out = theta_out = 0.0
    dt = 1.0 / args.ctrl_fps
    start = time.monotonic()
    last_log = 0.0
    try:
        while True:
            now = time.monotonic()
            if args.duration > 0 and now - start > args.duration:
                break
            tt, tp = state["target"]
            theta_out += (tt - theta_out) * args.ctrl_smooth   # 平滑滑向最新目标
            psi_out += (tp - psi_out) * args.ctrl_smooth
            if ser:
                send_frame(ser, build_command(theta_out, psi_out, calib))
            if now - last_log >= 0.5:
                det_fps = state["det_frames"] / (now - start) if now > start else 0.0
                off = state["offset"]
                off_s = f"左右{off[0]:+.2f} 上下{off[1]:+.2f}" if off else "无脸"
                print(f"  t={now-start:4.1f}s 检测fps={det_fps:4.1f} 脸[{off_s}] -> 眼球 左右{psi_out:+.1f} 上下{theta_out:+.1f}", flush=True)
                last_log = now
            time.sleep(dt)
    finally:
        stop["v"] = True
        th.join(timeout=1.0)
        cap.release()
        if ser:
            send_frame(ser, neutral_command())
            ser.close()


if __name__ == "__main__":
    main()
