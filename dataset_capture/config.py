"""数据采集默认配置。

软限位以 limits_manual.json 为准；如果该文件不存在，才回退到默认位附近的小幅探索。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "mediapipe" / "face_landmarker.task"
OUTPUT_ROOT = PACKAGE_ROOT / "runs"
DIAGNOSTICS_ROOT = PACKAGE_ROOT / "diagnostics"
MANUAL_LIMITS_PATH = PACKAGE_ROOT / "limits_manual.json"

PROTOCOL_HEADER = 0xAA
PROTOCOL_TAIL = 0x55
DEFAULT_MODE = 0
DEFAULT_BAUD = 115200

DEFAULT_CAMERA_ID = 0
DEFAULT_CAMERA_WIDTH = 1920
DEFAULT_CAMERA_HEIGHT = 1080
DEFAULT_CAMERA_FPS = 30
DEFAULT_CAMERA_BACKEND = "dshow"
DEFAULT_MEDIAPIPE_CONFIDENCE = 0.85
DEFAULT_CAMERA_WARMUP_SECONDS = 2.0
DEFAULT_CAMERA_NONBLACK_TIMEOUT_SECONDS = 4.0
DEFAULT_CAMERA_FLUSH_FRAMES = 12
DEFAULT_CAMERA_FLUSH_INTERVAL = 0.0

DEFAULT_SAMPLES = 20
DEFAULT_BURST_FRAMES = 5
DEFAULT_STABILIZE_WAIT = 1.2
DEFAULT_BURST_INTERVAL = 0.03
DEFAULT_SAVE_SAMPLE_EVERY = 5
DEFAULT_REST_EVERY_SAMPLES = 300
DEFAULT_REST_SECONDS = 180
DEFAULT_COMMAND_ORDER_STRATEGY = "nearest"
DEFAULT_MAX_STEP_DELTA = 10
DEFAULT_STEP_WAIT_SECONDS = 0.04
DEFAULT_EXTREME_SAMPLE_PROBABILITY = 0.08
DEFAULT_LOCAL_SCAN_SPAN = 0
# 兼容旧参数名。当前语义是“总窗口宽度”，不是半径；0 表示按通道默认窗口。
DEFAULT_LOCAL_SCAN_RADIUS = DEFAULT_LOCAL_SCAN_SPAN
DEFAULT_ANCHOR_REPEATS = 3
DEFAULT_PREVIEW_FRAMES = 3
DEFAULT_RANDOM_SEED = 42

CHANNEL_LOCAL_SCAN_SPANS = {
    # baseline_scan 使用的局部窗口总宽度。触到软限位时，窗口会整体推到可走的一侧。
    # 眉毛：总宽度 24，居中时约等于 neutral ±12。
    "S1": 24,
    "S2": 24,
    "S3": 24,
    "S4": 24,
    # 眼球/眼皮：总宽度 16，居中时约等于 neutral ±8。
    "S5": 16,
    "S6": 16,
    "S7": 16,
    "S8": 16,
    "S9": 16,
    "S10": 16,
    # 脸颊/嘴角/嘴唇：总宽度 24，居中时约等于 neutral ±12。
    "S11": 24,
    "S12": 24,
    "S13": 24,
    "S14": 24,
    "S15": 24,
    "S16": 24,
    "S17": 24,
    "S18": 24,
    # 下巴/张嘴：总宽度 16，居中时约等于 neutral ±8。
    "S19": 16,
}

ANCHOR_DRIFT_THRESHOLDS = {
    "blend_mean_abs_warn": 0.012,
    "blend_mean_abs_fail": 0.030,
    "landmark_mean_l2_warn": 0.004,
    "landmark_mean_l2_fail": 0.010,
    "detection_rate_warn": 0.95,
    "detection_rate_fail": 0.85,
}

BURST_STABILITY_THRESHOLDS = {
    "blend_std_mean_warn": 0.008,
    "blend_std_mean_fail": 0.025,
    "landmark_mean_l2_std_warn": 0.003,
    "landmark_mean_l2_std_fail": 0.008,
}

CHANNEL_NAMES = [f"S{i}" for i in range(1, 22)]


@dataclass(frozen=True)
class ServoSpec:
    """单个舵机通道的采样与安全配置。"""

    name: str
    neutral: int
    hard_min: int = 0
    hard_max: int = 255
    soft_min: int = 0
    soft_max: int = 255
    calibrated: bool = False
    region: str = "unknown"
    notes: str = ""
    risky: bool = False
    frozen: bool = False

    def clamp(self, value: int) -> int:
        if self.frozen:
            return self.neutral
        value = int(round(value))
        return min(max(value, self.soft_min), self.soft_max)

    def normalize(self, value: int) -> float:
        span = self.hard_max - self.hard_min
        if span <= 0:
            return 0.0
        return (float(value) - self.hard_min) / span


@dataclass(frozen=True)
class PoseSpec:
    """命名姿态配置。

    values 只写相对 hardware_neutral 的覆盖值；未写通道保持 neutral。
    """

    name: str
    description: str
    values: dict[str, int]
    calibrated: bool = False
    notes: str = ""


def _soft_window(neutral: int, delta: int = 6) -> tuple[int, int]:
    return max(0, neutral - delta), min(255, neutral + delta)


# 兜底默认位。正常采集以 limits_manual.json 为准；这里同步当前新硬件
# neutral，避免手动限位文件缺失时回到旧硬件默认位。
_NEUTRAL_VALUES = {
    "S1": 90,
    "S2": 90,
    "S3": 90,
    "S4": 90,
    "S5": 105,
    "S6": 80,
    "S7": 85,
    "S8": 85,
    "S9": 65,
    "S10": 102,
    "S11": 92,
    "S12": 83,
    "S13": 90,
    "S14": 94,
    "S15": 109,
    "S16": 110,
    "S17": 70,
    "S18": 62,
    "S19": 205,
    "S20": 137,
    "S21": 178,
}

_REGION_BY_CHANNEL = {
    "S1": "brow",
    "S2": "brow",
    "S3": "brow",
    "S4": "brow",
    "S5": "eye",
    "S6": "eye",
    "S7": "eye",
    "S8": "eye",
    "S9": "eyelid",
    "S10": "eyelid",
    "S11": "mouth",
    "S12": "mouth",
    "S13": "mouth",
    "S14": "mouth",
    "S15": "mouth",
    "S16": "mouth",
    "S17": "mouth",
    "S18": "mouth",
    "S19": "jaw",
    "S20": "neck",
    "S21": "auxiliary",
}

_NOTES_BY_CHANNEL = {
    "S1": "眉毛通道，左/右侧定义待实机确认。",
    "S2": "眉毛通道，左/右侧定义待实机确认。",
    "S3": "眉毛通道，左/右侧定义待实机确认。",
    "S4": "眉毛通道，左/右侧定义待实机确认。",
    "S5": "眼球通道，和 S6 耦合控制一只眼。",
    "S6": "眼球通道，和 S5 耦合控制一只眼。",
    "S7": "右眼球通道，和 S8 耦合控制一只眼；新硬件需重新确认方向和安全范围。",
    "S8": "右眼球通道，和 S7 耦合控制一只眼；新硬件需重新确认方向和安全范围。",
    "S9": "右眼皮通道；数值过大接近睁眼极限，采样时会降低高端极限出现频率。",
    "S10": "左眼皮通道；数值过小接近睁眼极限，采样时会降低低端极限出现频率。",
    "S15": "右嘴角控制1；当前新硬件 neutral=109，以 limits_manual.json 为准。",
    "S19": "下巴/嘴巴开合通道；本轮 lower/audio-mouth 采集重点通道之一，最小值对应张嘴最大。",
    "S20": "脖子通道，记录软限位但本轮采集执行时冻结在 neutral，不参与 lower/audio-mouth 采样或 mapping。",
    "S21": "当前无功能通道，执行时冻结在 neutral，不参与采样或 mapping。",
}

# 当前暂时不开放采集和训练的通道：S21 当前无功能。
TEMP_UNAVAILABLE_CHANNELS = {"S21"}
# S20 是脖子通道，本轮 lower/audio-mouth 采集冻结在 neutral。
PERMANENT_EXCLUDED_CHANNELS = {"S20"}
FROZEN_CHANNELS = TEMP_UNAVAILABLE_CHANNELS | PERMANENT_EXCLUDED_CHANNELS
RISKY_CHANNELS: set[str] = set()

# 眼皮极限保护：避免在当前硬件上过多采集睁眼极限位置。
EDGE_AVOID_CHANNELS = {
    "S9": {
        "avoid": "high",
        "safe_fraction": 0.60,
        "notes": "S9 数值过大接近右眼皮睁眼极限，默认减少高端极限采样。",
    },
    "S10": {
        "avoid": "low",
        "safe_fraction": 0.60,
        "notes": "S10 数值过小接近左眼皮睁眼极限，默认减少低端极限采样。",
    },
}

SERVO_SPECS: dict[str, ServoSpec] = {}
for _name in CHANNEL_NAMES:
    _neutral = _NEUTRAL_VALUES[_name]
    _soft_min, _soft_max = _soft_window(_neutral)
    if _name in FROZEN_CHANNELS:
        _soft_min, _soft_max = _neutral, _neutral
    SERVO_SPECS[_name] = ServoSpec(
        name=_name,
        neutral=_neutral,
        soft_min=_soft_min,
        soft_max=_soft_max,
        calibrated=False,
        region=_REGION_BY_CHANNEL[_name],
        notes=_NOTES_BY_CHANNEL.get(_name, "未标定通道，先按中位附近小幅探索。"),
        risky=_name in RISKY_CHANNELS and _name not in FROZEN_CHANNELS,
        frozen=_name in FROZEN_CHANNELS,
    )


def _as_uint8(value: object, field_name: str, channel_name: str) -> int:
    if not isinstance(value, int):
        raise ValueError(f"{MANUAL_LIMITS_PATH} 中 {channel_name}.{field_name} 必须是整数")
    if value < 0 or value > 255:
        raise ValueError(f"{MANUAL_LIMITS_PATH} 中 {channel_name}.{field_name} 必须在 0-255")
    return value


def _apply_manual_limits(path: Path = MANUAL_LIMITS_PATH) -> bool:
    """读取手写软限位配置。

    这个文件是用户手动维护的权威来源；S20 这类冻结通道可以记录
    soft_min/neutral/soft_max，但执行时会被 clamp 到 neutral。
    """
    if not path.exists():
        return False

    raw = json.loads(path.read_text(encoding="utf-8"))
    channels = raw.get("channels", {})
    if not isinstance(channels, dict):
        raise ValueError(f"{path} 顶层需要包含 channels 对象")

    for channel_name, override in channels.items():
        if channel_name not in SERVO_SPECS:
            raise ValueError(f"{path} 包含未知通道: {channel_name}")
        if not isinstance(override, dict):
            raise ValueError(f"{path} 中 {channel_name} 必须是对象")

        current = SERVO_SPECS[channel_name]
        neutral = _as_uint8(override.get("neutral", current.neutral), "neutral", channel_name)
        soft_min = _as_uint8(override.get("soft_min", current.soft_min), "soft_min", channel_name)
        soft_max = _as_uint8(override.get("soft_max", current.soft_max), "soft_max", channel_name)
        calibrated = bool(override.get("calibrated", current.calibrated))
        notes = str(override.get("notes", current.notes))

        if channel_name in FROZEN_CHANNELS:
            calibrated = True

        if soft_min > neutral or neutral > soft_max:
            raise ValueError(
                f"{path} 中 {channel_name} 需要满足 soft_min <= neutral <= soft_max"
            )

        SERVO_SPECS[channel_name] = replace(
            current,
            neutral=neutral,
            soft_min=soft_min,
            soft_max=soft_max,
            calibrated=calibrated,
            notes=notes,
        )
    return True


MANUAL_LIMITS_LOADED = _apply_manual_limits()

def _available(channel_names: list[str]) -> list[str]:
    return [name for name in channel_names if name not in FROZEN_CHANNELS]


_BROW_CHANNELS = _available(["S1", "S2", "S3", "S4"])
_EYEBALL_CHANNELS = _available(["S5", "S6", "S7", "S8"])
_EYELID_CHANNELS = _available(["S9", "S10"])
_EYE_CHANNELS = _available(["S5", "S6", "S7", "S8", "S9", "S10"])
_CHEEK_CHANNELS = _available(["S11", "S12"])
_MOUTH_CORNER_CHANNELS = _available(["S13", "S14", "S15", "S16"])
_LIP_CHANNELS = _available(["S17", "S18"])
_JAW_CHANNELS = _available(["S19"])
_MOUTH_NO_JAW_CHANNELS = _MOUTH_CORNER_CHANNELS + _LIP_CHANNELS
_MOUTH_CHANNELS = _MOUTH_NO_JAW_CHANNELS + _JAW_CHANNELS
_UPPER_CHANNELS = _BROW_CHANNELS + _EYE_CHANNELS
_LOWER_CHANNELS = _CHEEK_CHANNELS + _MOUTH_CHANNELS
_ALL_SAMPLE_CHANNELS = _available(CHANNEL_NAMES)

REGIONS = {
    "upper": _UPPER_CHANNELS,
    "lower": _LOWER_CHANNELS,
    "all": _ALL_SAMPLE_CHANNELS,
    "baseline_scan": _ALL_SAMPLE_CHANNELS,
    "brows": _BROW_CHANNELS,
    "eyeballs": _EYEBALL_CHANNELS,
    "eyelids": _EYELID_CHANNELS,
    "mouth_no_jaw": _MOUTH_NO_JAW_CHANNELS,
    "jaw": _JAW_CHANNELS,
}

REGION_NOTES = {
    "upper": "上半脸：眉毛、眼球、眼皮；新硬件下 S5-S8 都保留为可采样，需以软限位为准。",
    "lower": "下半脸：脸颊、嘴角、嘴唇、下巴/张嘴；包含 S11-S19，不含锁定的 S20/S21。",
    "all": "当前可采样表情通道全集，不含锁定的 S20/S21。",
    "baseline_scan": "中位值附近 baseline 候选扫描区域：S1-S19，推荐搭配 --sampling-mode local_scan。",
    "brows": "眉毛补采区域：S1-S4。",
    "eyeballs": "眼球补采区域：S5-S8。",
    "eyelids": "眼皮补采区域：S9/S10，默认避开睁眼极限高频采样。",
    "mouth_no_jaw": "嘴巴补采区域：嘴角 S13-S16、嘴唇 S17-S18，不含下巴 S19。",
    "jaw": "下巴/张嘴补采区域：S19。",
}

TRAINING_OUTPUT_CHANNELS = _ALL_SAMPLE_CHANNELS

POSES = {
    "hardware_neutral": PoseSpec(
        name="hardware_neutral",
        description="硬件安全默认位；采集脚本回中和未采样通道保持时使用。",
        values={},
        calibrated=True,
        notes="来自上位机默认 TX 帧，不等同于表情中性脸。",
    ),
    "activation_eyes_closed": PoseSpec(
        name="activation_eyes_closed",
        description="机器人激活/待机用闭眼姿态。",
        values={},
        calibrated=False,
        notes="占位姿态：眼皮通道 S9/S10 尚未标定闭眼值，当前等同 hardware_neutral。",
    ),
}

CAMERA_PROFILE_NOTE = (
    "Logi 软件手动锁定曝光、白平衡、对焦；脚本只设置并记录分辨率/FPS。"
)


def neutral_command() -> list[int]:
    """返回 S1-S21 的默认位。"""
    return [SERVO_SPECS[name].neutral for name in CHANNEL_NAMES]


def pose_command(pose_name: str) -> list[int]:
    """返回命名姿态对应的 S1-S21 指令。"""
    if pose_name not in POSES:
        raise ValueError(f"未知 pose={pose_name}，可选: {', '.join(sorted(POSES))}")

    values = neutral_command()
    pose = POSES[pose_name]
    for channel_name, channel_value in pose.values.items():
        if channel_name not in SERVO_SPECS:
            raise ValueError(f"pose {pose_name} 包含未知通道: {channel_name}")
        idx = CHANNEL_NAMES.index(channel_name)
        values[idx] = SERVO_SPECS[channel_name].clamp(channel_value)
    return values


def specs_as_dict() -> dict[str, dict]:
    """用于写入 run_config.json/metadata.json。"""
    return {name: asdict(spec) for name, spec in SERVO_SPECS.items()}


def poses_as_dict() -> dict[str, dict]:
    """用于写入文档和 run_config。"""
    return {name: asdict(pose) for name, pose in POSES.items()}
