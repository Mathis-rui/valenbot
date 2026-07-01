#!/usr/bin/env python3
"""发送或预览命名姿态。

默认 dry-run，只打印 21 通道值和协议帧。真实发送需要显式加
--serial --port ... --allow-uncalibrated。
"""

from __future__ import annotations

import argparse
import sys
import time

try:
    from .config import (
        CHANNEL_NAMES,
        DEFAULT_BAUD,
        DEFAULT_MODE,
        POSES,
        SERVO_SPECS,
        pose_command,
        poses_as_dict,
    )
    from .hardware import DryRunServoController, SerialServoController, build_frame, frame_hex
except ImportError:  # 兼容 python dataset_capture/send_pose.py 直接运行
    from config import (
        CHANNEL_NAMES,
        DEFAULT_BAUD,
        DEFAULT_MODE,
        POSES,
        SERVO_SPECS,
        pose_command,
        poses_as_dict,
    )
    from hardware import DryRunServoController, SerialServoController, build_frame, frame_hex


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="发送或预览命名姿态。默认 dry-run，不连接串口。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--list", action="store_true", help="列出所有命名姿态")
    parser.add_argument("--pose", choices=sorted(POSES), default="hardware_neutral", help="要发送的姿态")
    parser.add_argument("--dry-run", action="store_true", help="只打印协议帧，不发送串口")
    parser.add_argument("--serial", action="store_true", help="真实串口发送")
    parser.add_argument("--port", type=str, default=None, help="串口端口，例如 COM4")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="串口波特率")
    parser.add_argument("--mode", type=int, default=DEFAULT_MODE, help="协议 mode")
    parser.add_argument("--repeat", type=int, default=1, help="重复发送次数")
    parser.add_argument("--interval", type=float, default=0.2, help="重复发送间隔秒数")
    parser.add_argument("--allow-uncalibrated", action="store_true", help="确认允许在未标定状态真实发送")
    return parser


def _print_pose_list() -> None:
    for name, pose in poses_as_dict().items():
        status = "已标定" if pose["calibrated"] else "未标定/占位"
        print(f"{name}: {status}")
        print(f"  {pose['description']}")
        if pose["notes"]:
            print(f"  备注: {pose['notes']}")
        if pose["values"]:
            print(f"  覆盖值: {pose['values']}")
        else:
            print("  覆盖值: 无，全部使用 hardware_neutral")


def _validate_args(args: argparse.Namespace) -> bool:
    dry_run = args.dry_run or not args.serial
    if args.repeat <= 0:
        raise ValueError("--repeat 必须大于 0")
    if args.serial:
        if not args.port:
            raise ValueError("使用 --serial 时必须提供 --port")
        if not args.allow_uncalibrated:
            raise ValueError("当前限位尚未完整标定。真实发送请追加 --allow-uncalibrated。")
    return dry_run


def main() -> int:
    args = _parser().parse_args()
    if args.list:
        _print_pose_list()
        return 0

    try:
        dry_run = _validate_args(args)
        values = pose_command(args.pose)
        pose = POSES[args.pose]
        if args.serial and not pose.calibrated:
            print(
                f"警告: {args.pose} 仍是未标定/占位姿态。"
                "当前会按已知安全值发送，但语义可能还不是最终动作。"
            )

        controller = (
            DryRunServoController(args.mode)
            if dry_run
            else SerialServoController(args.port, args.baud, args.mode)
        )
        try:
            frame = build_frame(values, args.mode)
            print(f"pose: {args.pose}")
            print(f"description: {pose.description}")
            print(f"calibrated: {pose.calibrated}")
            print(f"frame: {frame_hex(frame)}")
            print("values:")
            for name, value in zip(CHANNEL_NAMES, values):
                suffix = " frozen" if SERVO_SPECS[name].frozen else ""
                print(f"  {name}: {value}{suffix}")

            for i in range(args.repeat):
                sent = controller.send(values)
                prefix = "dry-run" if dry_run else "sent"
                print(f"{prefix} [{i + 1}/{args.repeat}]: {frame_hex(sent)}")
                if i < args.repeat - 1 and args.interval > 0:
                    time.sleep(args.interval)
        finally:
            controller.close()
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
