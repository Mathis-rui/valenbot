"""硬件协议与舵机控制后端。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

try:
    from .config import CHANNEL_NAMES, PROTOCOL_HEADER, PROTOCOL_TAIL, ServoSpec
except ImportError:  # 兼容 python dataset_capture/collect.py 直接运行
    from config import CHANNEL_NAMES, PROTOCOL_HEADER, PROTOCOL_TAIL, ServoSpec


@dataclass(frozen=True)
class CommandSafety:
    """一条舵机指令的限位与风险信息。"""

    clipped_channels: list[str]
    risky_channels: list[str]

    @property
    def clipped(self) -> bool:
        return bool(self.clipped_channels)


def clamp_command(values: Iterable[int], specs: dict[str, ServoSpec]) -> tuple[list[int], CommandSafety]:
    """按软限位裁剪 S1-S21 指令。"""
    raw = [int(round(v)) for v in values]
    if len(raw) != len(CHANNEL_NAMES):
        raise ValueError(f"舵机指令应为 {len(CHANNEL_NAMES)} 维，实际得到 {len(raw)} 维")

    clipped_values: list[int] = []
    clipped_channels: list[str] = []
    risky_channels: list[str] = []
    for name, value in zip(CHANNEL_NAMES, raw):
        spec = specs[name]
        clipped = spec.clamp(value)
        clipped_values.append(clipped)
        if clipped != value:
            clipped_channels.append(name)
        if spec.risky:
            risky_channels.append(name)
    return clipped_values, CommandSafety(clipped_channels, risky_channels)


def normalize_command(values: Iterable[int], specs: dict[str, ServoSpec]) -> list[float]:
    """按硬件 uint8 范围归一化到 0-1。"""
    values_list = [int(round(v)) for v in values]
    return [specs[name].normalize(value) for name, value in zip(CHANNEL_NAMES, values_list)]


def build_frame(values: Iterable[int], mode: int = 0) -> bytes:
    """生成上位机协议帧: AA + mode + 21 servo bytes + 55。"""
    servo_values = [int(round(v)) for v in values]
    if len(servo_values) != len(CHANNEL_NAMES):
        raise ValueError(f"协议帧需要 {len(CHANNEL_NAMES)} 个舵机值")
    for value in servo_values:
        if value < 0 or value > 255:
            raise ValueError(f"舵机协议值必须在 0-255，实际得到 {value}")
    if mode < 0 or mode > 255:
        raise ValueError(f"mode 必须在 0-255，实际得到 {mode}")
    return bytes([PROTOCOL_HEADER, int(mode), *servo_values, PROTOCOL_TAIL])


def frame_hex(frame: bytes) -> str:
    """把协议帧转成人眼可读的十六进制字符串。"""
    return " ".join(f"{b:02X}" for b in frame)


class DryRunServoController:
    """不发送硬件，只记录最后一条命令。"""

    def __init__(self, mode: int = 0):
        self.mode = mode
        self.last_values: list[int] | None = None

    def send(self, values: Iterable[int]) -> bytes:
        self.last_values = [int(round(v)) for v in values]
        return build_frame(self.last_values, self.mode)

    def close(self) -> None:
        return None


class SerialServoController:
    """串口发送后端。pyserial 只在真实发送时才需要。"""

    def __init__(self, port: str, baud: int = 115200, mode: int = 0, timeout: float = 1.0):
        try:
            import serial
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "当前环境没有安装 pyserial。请先安装 pyserial，或使用 --dry-run。"
            ) from exc

        self.mode = mode
        self._serial = serial.Serial(port=port, baudrate=baud, timeout=timeout)
        if not self._serial.is_open:
            self._serial.open()

    def send(self, values: Iterable[int]) -> bytes:
        frame = build_frame(values, self.mode)
        self._serial.write(frame)
        self._serial.flush()
        return frame

    def close(self) -> None:
        self._serial.close()
