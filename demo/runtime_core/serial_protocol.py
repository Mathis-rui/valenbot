"""Runtime-only serial protocol helpers for the demo package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .hardware_config import CHANNEL_NAMES, PROTOCOL_HEADER, PROTOCOL_TAIL, ServoSpec


@dataclass(frozen=True)
class CommandSafety:
    clipped_channels: list[str]
    risky_channels: list[str]

    @property
    def clipped(self) -> bool:
        return bool(self.clipped_channels)


def clamp_command(values: Iterable[int], specs: dict[str, ServoSpec]) -> tuple[list[int], CommandSafety]:
    raw = [int(round(v)) for v in values]
    if len(raw) != len(CHANNEL_NAMES):
        raise ValueError(f"Servo command must have {len(CHANNEL_NAMES)} values, got {len(raw)}")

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


def build_frame(values: Iterable[int], mode: int = 0) -> bytes:
    servo_values = [int(round(v)) for v in values]
    if len(servo_values) != len(CHANNEL_NAMES):
        raise ValueError(f"Protocol frame requires {len(CHANNEL_NAMES)} servo values")
    for value in servo_values:
        if value < 0 or value > 255:
            raise ValueError(f"Servo protocol value must be in 0-255, got {value}")
    if mode < 0 or mode > 255:
        raise ValueError(f"mode must be in 0-255, got {mode}")
    return bytes([PROTOCOL_HEADER, int(mode), *servo_values, PROTOCOL_TAIL])


def frame_hex(frame: bytes) -> str:
    return " ".join(f"{b:02X}" for b in frame)


class DryRunServoController:
    def __init__(self, mode: int = 0):
        self.mode = mode
        self.last_values: list[int] | None = None

    def send(self, values: Iterable[int]) -> bytes:
        self.last_values = [int(round(v)) for v in values]
        return build_frame(self.last_values, self.mode)

    def close(self) -> None:
        return None


class SerialServoController:
    def __init__(self, port: str, baud: int = 115200, mode: int = 0, timeout: float = 1.0):
        try:
            import serial
        except ModuleNotFoundError as exc:
            raise RuntimeError("pyserial is not installed. Install pyserial or use --dry-run.") from exc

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

