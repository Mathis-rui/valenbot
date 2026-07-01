"""Runtime-only servo limits for S1-S21.

This file intentionally contains no data-capture logic.
"""

from __future__ import annotations

from dataclasses import dataclass


PROTOCOL_HEADER = 0xAA
PROTOCOL_TAIL = 0x55
DEFAULT_MODE = 0
DEFAULT_BAUD = 115200
CHANNEL_NAMES = [f"S{i}" for i in range(1, 22)]
FROZEN_CHANNELS = {"S20", "S21"}


@dataclass(frozen=True)
class ServoSpec:
    name: str
    neutral: int
    soft_min: int
    soft_max: int
    calibrated: bool = True
    notes: str = ""
    increase_effect: str = ""
    decrease_effect: str = ""
    soft_min_effect: str = ""
    soft_max_effect: str = ""
    direction_status: str = "known"
    risky: bool = False
    frozen: bool = False

    def clamp(self, value: int) -> int:
        if self.frozen:
            return int(self.neutral)
        value = int(round(value))
        return min(max(value, int(self.soft_min)), int(self.soft_max))


_LIMITS = {
    "S1": (90, 90, 150, True, "left brow outer"),
    "S2": (50, 90, 90, True, "right brow outer"),
    "S3": (90, 90, 135, True, "left brow inner"),
    "S4": (60, 90, 90, True, "right brow inner"),
    "S5": (90, 105, 116, True, "left eyeball"),
    "S6": (70, 80, 108, True, "left eyeball"),
    "S7": (69, 85, 102, False, "right eyeball"),
    "S8": (85, 85, 105, False, "right eyeball"),
    "S9": (25, 65, 74, True, "right eyelid"),
    "S10": (85, 102, 145, True, "left eyelid"),
    "S11": (65, 92, 92, True, "left cheek"),
    "S12": (83, 83, 115, True, "right cheek"),
    "S13": (65, 90, 113, True, "left mouth corner 1"),
    "S14": (86, 94, 106, True, "left mouth corner 2"),
    "S15": (75, 109, 111, True, "right mouth corner 1"),
    "S16": (87, 110, 110, True, "right mouth corner 2"),
    "S17": (70, 70, 108, True, "left lower lip"),
    "S18": (62, 62, 95, True, "right lower lip"),
    "S19": (170, 205, 205, False, "jaw open"),
    "S20": (122, 137, 147, True, "neck, frozen in demo"),
    "S21": (178, 178, 178, False, "unused, frozen in demo"),
}


_DIRECTION_EFFECTS = {
    "S1": {
        "increase": "left outer brow raises",
        "decrease": "toward neutral; no usable range below neutral",
        "soft_min": "neutral",
        "soft_max": "left outer brow raised",
    },
    "S2": {
        "increase": "toward neutral; no usable range above neutral",
        "decrease": "right outer brow raises",
        "soft_min": "right outer brow raised",
        "soft_max": "neutral",
    },
    "S3": {
        "increase": "left inner brow raises",
        "decrease": "toward neutral; no usable range below neutral",
        "soft_min": "neutral",
        "soft_max": "left inner brow raised",
    },
    "S4": {
        "increase": "toward neutral; no usable range above neutral",
        "decrease": "right inner brow raises",
        "soft_min": "right inner brow raised",
        "soft_max": "neutral",
    },
    "S5": {
        "increase": "left eyeball coupled axis; needs visual confirmation",
        "decrease": "left eyeball coupled axis; needs visual confirmation",
        "soft_min": "left eyeball coupled endpoint",
        "soft_max": "left eyeball coupled endpoint",
        "status": "needs_visual_confirm",
    },
    "S6": {
        "increase": "left eyeball coupled axis; needs visual confirmation",
        "decrease": "left eyeball coupled axis; needs visual confirmation",
        "soft_min": "left eyeball coupled endpoint",
        "soft_max": "left eyeball coupled endpoint",
        "status": "needs_visual_confirm",
    },
    "S7": {
        "increase": "right eyeball coupled axis; currently locked/uncalibrated",
        "decrease": "right eyeball coupled axis; currently locked/uncalibrated",
        "soft_min": "right eyeball coupled endpoint",
        "soft_max": "right eyeball coupled endpoint",
        "status": "locked_uncalibrated",
    },
    "S8": {
        "increase": "right eyeball coupled axis; currently locked/uncalibrated",
        "decrease": "right eyeball coupled axis; currently locked/uncalibrated",
        "soft_min": "right eyeball coupled endpoint",
        "soft_max": "right eyeball coupled endpoint",
        "status": "locked_uncalibrated",
    },
    "S9": {
        "increase": "right eyelid opens",
        "decrease": "right eyelid closes",
        "soft_min": "right eyelid closed",
        "soft_max": "right eyelid open",
    },
    "S10": {
        "increase": "left eyelid closes",
        "decrease": "left eyelid opens",
        "soft_min": "left eyelid open",
        "soft_max": "left eyelid closed",
    },
    "S11": {
        "increase": "toward neutral/release left cheek; no usable range above neutral",
        "decrease": "left cheek/dimple raises",
        "soft_min": "left cheek/dimple raised",
        "soft_max": "neutral",
    },
    "S12": {
        "increase": "right cheek/dimple raises",
        "decrease": "toward neutral/release right cheek; no usable range below neutral",
        "soft_min": "neutral",
        "soft_max": "right cheek/dimple raised",
    },
    "S13": {
        "increase": "left mouth-corner control1 opposite/release; needs visual confirmation",
        "decrease": "left mouth corner raises",
        "soft_min": "left mouth corner raised",
        "soft_max": "left mouth-corner control1 opposite endpoint",
        "status": "partial_visual_confirm",
    },
    "S14": {
        "increase": "left mouth corner pulls backward",
        "decrease": "left mouth-corner control2 opposite/release",
        "soft_min": "left mouth-corner control2 opposite endpoint",
        "soft_max": "left mouth corner pulled backward",
    },
    "S15": {
        "increase": "right mouth corner raises",
        "decrease": "right mouth-corner control1 opposite/release",
        "soft_min": "right mouth-corner control1 opposite endpoint",
        "soft_max": "right mouth corner raised",
    },
    "S16": {
        "increase": "toward neutral/release right mouth-corner pull; no usable range above neutral",
        "decrease": "right mouth corner pulls backward",
        "soft_min": "right mouth corner pulled backward",
        "soft_max": "neutral",
    },
    "S17": {
        "increase": "left lower lip pulls downward/away",
        "decrease": "toward neutral/release left lower lip; no usable range below neutral",
        "soft_min": "neutral",
        "soft_max": "left lower lip pulled downward/away",
    },
    "S18": {
        "increase": "right lower lip pulls downward/away",
        "decrease": "toward neutral/release right lower lip; no usable range below neutral",
        "soft_min": "neutral",
        "soft_max": "right lower lip pulled downward/away",
    },
    "S19": {
        "increase": "jaw closes/toward neutral; no usable range above neutral",
        "decrease": "jaw opens",
        "soft_min": "jaw open",
        "soft_max": "neutral/jaw closed",
    },
    "S20": {
        "increase": "neck direction; frozen in demo and needs visual confirmation",
        "decrease": "opposite neck direction; frozen in demo and needs visual confirmation",
        "soft_min": "neck endpoint",
        "soft_max": "neck endpoint",
        "status": "frozen_needs_visual_confirm",
    },
    "S21": {
        "increase": "unused/frozen",
        "decrease": "unused/frozen",
        "soft_min": "unused/frozen neutral",
        "soft_max": "unused/frozen neutral",
        "status": "unused_frozen",
    },
}


SERVO_SPECS: dict[str, ServoSpec] = {}
for _name, (_soft_min, _neutral, _soft_max, _calibrated, _notes) in _LIMITS.items():
    _direction = _DIRECTION_EFFECTS.get(_name, {})
    SERVO_SPECS[_name] = ServoSpec(
        name=_name,
        neutral=_neutral,
        soft_min=_soft_min,
        soft_max=_soft_max,
        calibrated=True if _name in FROZEN_CHANNELS else _calibrated,
        notes=_notes,
        increase_effect=_direction.get("increase", ""),
        decrease_effect=_direction.get("decrease", ""),
        soft_min_effect=_direction.get("soft_min", ""),
        soft_max_effect=_direction.get("soft_max", ""),
        direction_status=_direction.get("status", "known"),
        frozen=_name in FROZEN_CHANNELS,
    )


def neutral_command() -> list[int]:
    return [int(SERVO_SPECS[name].neutral) for name in CHANNEL_NAMES]


def servo_direction_table() -> list[dict[str, object]]:
    """Return a serializable direction table for diagnostics and documentation."""

    rows: list[dict[str, object]] = []
    for name in CHANNEL_NAMES:
        spec = SERVO_SPECS[name]
        rows.append(
            {
                "channel": name,
                "soft_min": int(spec.soft_min),
                "neutral": int(spec.neutral),
                "soft_max": int(spec.soft_max),
                "decrease_effect": spec.decrease_effect,
                "increase_effect": spec.increase_effect,
                "soft_min_effect": spec.soft_min_effect,
                "soft_max_effect": spec.soft_max_effect,
                "direction_status": spec.direction_status,
                "frozen": bool(spec.frozen),
                "notes": spec.notes,
            }
        )
    return rows
