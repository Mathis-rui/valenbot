#!/usr/bin/env python3
"""21 通道人头 mapping 数据采集主入口。"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import time
from itertools import combinations, product
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .config import (
        CAMERA_PROFILE_NOTE,
        CHANNEL_LOCAL_SCAN_SPANS,
        CHANNEL_NAMES,
        ANCHOR_DRIFT_THRESHOLDS,
        BURST_STABILITY_THRESHOLDS,
        DEFAULT_BAUD,
        DEFAULT_ANCHOR_REPEATS,
        DEFAULT_BURST_FRAMES,
        DEFAULT_BURST_INTERVAL,
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_FLUSH_FRAMES,
        DEFAULT_CAMERA_FLUSH_INTERVAL,
        DEFAULT_CAMERA_NONBLACK_TIMEOUT_SECONDS,
        DEFAULT_CAMERA_WARMUP_SECONDS,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_COMMAND_ORDER_STRATEGY,
        DEFAULT_EXTREME_SAMPLE_PROBABILITY,
        DEFAULT_LOCAL_SCAN_SPAN,
        DEFAULT_MAX_STEP_DELTA,
        DEFAULT_MEDIAPIPE_CONFIDENCE,
        DEFAULT_MODE,
        DEFAULT_PREVIEW_FRAMES,
        DEFAULT_RANDOM_SEED,
        DEFAULT_REST_EVERY_SAMPLES,
        DEFAULT_REST_SECONDS,
        DEFAULT_SAMPLES,
        DEFAULT_SAVE_SAMPLE_EVERY,
        DEFAULT_STABILIZE_WAIT,
        DEFAULT_STEP_WAIT_SECONDS,
        DIAGNOSTICS_ROOT,
        EDGE_AVOID_CHANNELS,
        FROZEN_CHANNELS,
        MODEL_PATH,
        MANUAL_LIMITS_LOADED,
        MANUAL_LIMITS_PATH,
        OUTPUT_ROOT,
        PERMANENT_EXCLUDED_CHANNELS,
        PROJECT_ROOT,
        REGION_NOTES,
        REGIONS,
        SERVO_SPECS,
        TEMP_UNAVAILABLE_CHANNELS,
        TRAINING_OUTPUT_CHANNELS,
        neutral_command,
        poses_as_dict,
        specs_as_dict,
    )
    from .hardware import (
        SerialServoController,
        build_frame,
        clamp_command,
        frame_hex,
    )
    from .storage import DatasetWriter, make_run_dir, write_command_plan, write_json
except ImportError:  # 兼容 python dataset_capture/collect.py 直接运行
    from config import (
        CAMERA_PROFILE_NOTE,
        CHANNEL_LOCAL_SCAN_SPANS,
        CHANNEL_NAMES,
        ANCHOR_DRIFT_THRESHOLDS,
        BURST_STABILITY_THRESHOLDS,
        DEFAULT_BAUD,
        DEFAULT_ANCHOR_REPEATS,
        DEFAULT_BURST_FRAMES,
        DEFAULT_BURST_INTERVAL,
        DEFAULT_CAMERA_BACKEND,
        DEFAULT_CAMERA_FLUSH_FRAMES,
        DEFAULT_CAMERA_FLUSH_INTERVAL,
        DEFAULT_CAMERA_NONBLACK_TIMEOUT_SECONDS,
        DEFAULT_CAMERA_WARMUP_SECONDS,
        DEFAULT_CAMERA_FPS,
        DEFAULT_CAMERA_HEIGHT,
        DEFAULT_CAMERA_ID,
        DEFAULT_CAMERA_WIDTH,
        DEFAULT_COMMAND_ORDER_STRATEGY,
        DEFAULT_EXTREME_SAMPLE_PROBABILITY,
        DEFAULT_LOCAL_SCAN_SPAN,
        DEFAULT_MAX_STEP_DELTA,
        DEFAULT_MEDIAPIPE_CONFIDENCE,
        DEFAULT_MODE,
        DEFAULT_PREVIEW_FRAMES,
        DEFAULT_RANDOM_SEED,
        DEFAULT_REST_EVERY_SAMPLES,
        DEFAULT_REST_SECONDS,
        DEFAULT_SAMPLES,
        DEFAULT_SAVE_SAMPLE_EVERY,
        DEFAULT_STABILIZE_WAIT,
        DEFAULT_STEP_WAIT_SECONDS,
        DIAGNOSTICS_ROOT,
        EDGE_AVOID_CHANNELS,
        FROZEN_CHANNELS,
        MODEL_PATH,
        MANUAL_LIMITS_LOADED,
        MANUAL_LIMITS_PATH,
        OUTPUT_ROOT,
        PERMANENT_EXCLUDED_CHANNELS,
        PROJECT_ROOT,
        REGION_NOTES,
        REGIONS,
        SERVO_SPECS,
        TEMP_UNAVAILABLE_CHANNELS,
        TRAINING_OUTPUT_CHANNELS,
        neutral_command,
        poses_as_dict,
        specs_as_dict,
    )
    from hardware import (
        SerialServoController,
        build_frame,
        clamp_command,
        frame_hex,
    )
    from storage import DatasetWriter, make_run_dir, write_command_plan, write_json


def _load_capture_dependencies():
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境没有安装 opencv-python。请先安装依赖，或使用 --dry-run。") from exc

    if __package__:
        from .camera import CameraCapture, is_probably_black_frame
        from .extractor import FaceExtractor, aggregate_results
    else:
        from camera import CameraCapture, is_probably_black_frame
        from extractor import FaceExtractor, aggregate_results
    return cv2, CameraCapture, is_probably_black_frame, FaceExtractor, aggregate_results


def _unique_preserve_order(values: list[int]) -> list[int]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        value = int(round(value))
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _scan_levels(name: str, include_edge_extremes: bool) -> list[int]:
    spec = SERVO_SPECS[name]
    soft_min, soft_max = _sampling_bounds(name, include_extreme=include_edge_extremes)
    raw_levels = [
        soft_min,
        round((soft_min + spec.neutral) / 2),
        spec.neutral,
        round((spec.neutral + soft_max) / 2),
        soft_max,
    ]
    return [value for value in _unique_preserve_order(raw_levels) if value != spec.neutral]


def _edge_scan_levels(name: str, include_edge_extremes: bool) -> list[int]:
    """软限位两端专项扫描点；实际执行仍会展开成连续路径。"""
    spec = SERVO_SPECS[name]
    soft_min, soft_max = _sampling_bounds(name, include_extreme=include_edge_extremes)
    span = soft_max - soft_min
    if span <= 0:
        return []

    inner = max(1, min(6, max(1, span // 6)))
    outer = max(inner + 1, min(12, max(2, span // 3)))
    raw_levels = [
        soft_min,
        soft_min + inner,
        soft_min + outer,
        soft_max - outer,
        soft_max - inner,
        soft_max,
    ]
    return [
        value for value in _unique_preserve_order(raw_levels)
        if soft_min <= value <= soft_max and value != spec.neutral
    ]


def _local_scan_span(name: str, span: int) -> int:
    if span and span > 0:
        return int(span)
    return int(CHANNEL_LOCAL_SCAN_SPANS.get(name, 16))


def _local_scan_offsets(name: str, span: int) -> tuple[int, int]:
    effective_span = max(2, _local_scan_span(name, span))
    outer_offset = max(1, int(round(effective_span / 2)))
    inner_offset = max(1, int(round(outer_offset / 2)))
    return inner_offset, outer_offset


def _local_sampling_bounds(name: str, span: int) -> tuple[int, int]:
    spec = SERVO_SPECS[name]
    effective_span = max(2, _local_scan_span(name, span))
    total_available = spec.soft_max - spec.soft_min
    if total_available <= 0:
        return spec.neutral, spec.neutral

    window = min(effective_span, total_available)
    low = int(round(spec.neutral - window / 2))
    high = low + window
    if low < spec.soft_min:
        low = spec.soft_min
        high = low + window
    if high > spec.soft_max:
        high = spec.soft_max
        low = high - window
    return int(low), int(high)


def _local_scan_levels(name: str, span: int) -> list[int]:
    spec = SERVO_SPECS[name]
    low, high = _local_sampling_bounds(name, span)
    raw_levels = [
        low,
        round((low + spec.neutral) / 2),
        spec.neutral,
        round((spec.neutral + high) / 2),
        high,
    ]
    return [value for value in _unique_preserve_order(raw_levels) if value != spec.neutral]


def _sample_local_channel_value(name: str, rng: random.Random, span: int) -> int:
    low, high = _local_sampling_bounds(name, span)
    return rng.randint(low, high)


def _local_walk_step(name: str, span: int) -> int:
    effective_span = max(2, _local_scan_span(name, span))
    return max(1, int(round(effective_span / 4)))


def _sampling_bounds(name: str, include_extreme: bool) -> tuple[int, int]:
    spec = SERVO_SPECS[name]
    soft_min = spec.soft_min
    soft_max = spec.soft_max
    if include_extreme or name not in EDGE_AVOID_CHANNELS:
        return soft_min, soft_max

    rule = EDGE_AVOID_CHANNELS[name]
    fraction = float(rule.get("safe_fraction", 0.60))
    if rule.get("avoid") == "high":
        soft_max = spec.neutral + round((spec.soft_max - spec.neutral) * fraction)
    elif rule.get("avoid") == "low":
        soft_min = spec.neutral - round((spec.neutral - spec.soft_min) * fraction)
    return soft_min, soft_max


def _sample_channel_value(
    name: str,
    rng: random.Random,
    extreme_probability: float,
    include_edge_extremes: bool,
) -> int:
    include_extreme = include_edge_extremes or rng.random() < extreme_probability
    soft_min, soft_max = _sampling_bounds(name, include_extreme=include_extreme)
    return rng.randint(soft_min, soft_max)


def _parse_name_list(raw: str) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]


def _resolve_locked_channels(lock_channels: str, lock_regions: str) -> set[str]:
    locked: set[str] = set()
    for channel_name in _parse_name_list(lock_channels):
        channel_name = channel_name.upper()
        if channel_name not in CHANNEL_NAMES:
            raise ValueError(f"未知锁定通道: {channel_name}")
        locked.add(channel_name)

    for region_name in _parse_name_list(lock_regions):
        if region_name not in REGIONS:
            raise ValueError(f"未知锁定区域: {region_name}，可选: {', '.join(sorted(REGIONS))}")
        locked.update(REGIONS[region_name])

    return locked


def _active_channels_for_region(region: str, locked_channels: set[str]) -> list[str]:
    if region not in REGIONS:
        raise ValueError(f"未知 region={region}，可选: {', '.join(sorted(REGIONS))}")
    return [
        name for name in REGIONS[region]
        if name not in locked_channels and not SERVO_SPECS[name].frozen
    ]


def _command_record(
    sample_index: int,
    region: str,
    values: list[int],
    sampling_mode: str,
    moving_channels: list[str],
    body_sample_index: int | None = None,
    anchor_group: str = "",
    anchor_repeat_index: int | None = None,
) -> dict[str, Any]:
    values, safety = clamp_command(values, SERVO_SPECS)
    moving_channels = [
        name for name in moving_channels
        if not SERVO_SPECS[name].frozen
        and values[CHANNEL_NAMES.index(name)] != SERVO_SPECS[name].neutral
    ]
    return {
        "sample_index": sample_index,
        "body_sample_index": body_sample_index,
        "region": region,
        "sampling_mode": sampling_mode,
        "values": values,
        "moving_channels": moving_channels,
        "anchor_group": anchor_group,
        "anchor_repeat_index": anchor_repeat_index,
        "clipped_channels": safety.clipped_channels,
        "risky_channels": safety.risky_channels,
    }


def _bounded_path_values(
    start_values: list[int],
    target_values: list[int],
    max_delta: int,
) -> list[list[int]]:
    max_delta = max(1, int(max_delta))
    max_distance = max(abs(a - b) for a, b in zip(start_values, target_values))
    if max_distance == 0:
        return []
    steps = (max_distance + max_delta - 1) // max_delta
    return [
        [
            int(round(start + (target - start) * (step_index / steps)))
            for start, target in zip(start_values, target_values)
        ]
        for step_index in range(1, steps + 1)
    ]


def _moving_channels_for_values(values: list[int], active_channels: set[str]) -> list[str]:
    return [
        name for i, name in enumerate(CHANNEL_NAMES)
        if name in active_channels and values[i] != SERVO_SPECS[name].neutral
    ]


def _append_path_commands(
    commands: list[dict[str, Any]],
    current_values: list[int],
    target_values: list[int],
    region: str,
    sampling_mode: str,
    active_channels: set[str],
    max_step_delta: int,
    samples: int,
) -> list[int]:
    for values in _bounded_path_values(current_values, target_values, max_step_delta):
        if len(commands) >= samples:
            break
        commands.append(
            _command_record(
                len(commands),
                region,
                values,
                sampling_mode,
                _moving_channels_for_values(values, active_channels),
                body_sample_index=len(commands),
            )
        )
        current_values = values
    return current_values


def _generate_random_commands(
    region: str,
    samples: int,
    seed: int,
    extreme_sample_probability: float,
    locked_channels: set[str],
    include_edge_extremes: bool,
    max_step_delta: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    active_channels = set(_active_channels_for_region(region, locked_channels))
    if not active_channels:
        raise ValueError(f"region={region} 被锁定后没有可采样通道")
    commands: list[dict[str, Any]] = []
    current_values = neutral_command()
    while len(commands) < samples:
        target_values = neutral_command()
        for i, name in enumerate(CHANNEL_NAMES):
            if name not in active_channels:
                continue
            target_values[i] = _sample_channel_value(
                name,
                rng,
                extreme_sample_probability,
                include_edge_extremes,
            )
        current_values = _append_path_commands(
            commands,
            current_values,
            target_values,
            region,
            "random",
            active_channels,
            max_step_delta,
            samples,
        )
    return commands


def _generate_local_random_commands(
    region: str,
    samples: int,
    seed: int,
    locked_channels: set[str],
    local_scan_span: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    active_channels = set(_active_channels_for_region(region, locked_channels))
    if not active_channels:
        raise ValueError(f"region={region} 被锁定后没有可采样通道")
    commands: list[dict[str, Any]] = []
    current_values = neutral_command()
    active_list = [
        name for name in CHANNEL_NAMES
        if name in active_channels
    ]
    for sample_index in range(samples):
        values = list(current_values)
        for name in active_list:
            idx = CHANNEL_NAMES.index(name)
            low, high = _local_sampling_bounds(name, local_scan_span)
            step = _local_walk_step(name, local_scan_span)
            delta = rng.randint(-step, step)
            values[idx] = min(max(values[idx] + delta, low), high)

        if all(values[CHANNEL_NAMES.index(name)] == SERVO_SPECS[name].neutral for name in active_list):
            name = rng.choice(active_list)
            idx = CHANNEL_NAMES.index(name)
            low, high = _local_sampling_bounds(name, local_scan_span)
            step = _local_walk_step(name, local_scan_span)
            direction_candidates = []
            if values[idx] > low:
                direction_candidates.append(-1)
            if values[idx] < high:
                direction_candidates.append(1)
            if direction_candidates:
                values[idx] = min(
                    max(values[idx] + rng.choice(direction_candidates) * step, low),
                    high,
                )

        moving_channels = [
            name for i, name in enumerate(CHANNEL_NAMES)
            if name in active_channels and values[i] != SERVO_SPECS[name].neutral
        ]
        commands.append(
            _command_record(
                sample_index,
                region,
                values,
                "local_random",
                moving_channels,
                body_sample_index=sample_index,
            )
        )
        current_values = values
    return commands


def _generate_scan_commands(
    region: str,
    samples: int,
    seed: int,
    locked_channels: set[str],
    include_edge_extremes: bool,
    max_step_delta: int,
) -> list[dict[str, Any]]:
    return _generate_level_scan_commands(
        region=region,
        samples=samples,
        seed=seed,
        locked_channels=locked_channels,
        level_fn=lambda name: _scan_levels(name, include_edge_extremes),
        output_sampling_mode="scan",
        max_step_delta=max_step_delta,
    )


def _generate_local_scan_commands(
    region: str,
    samples: int,
    seed: int,
    locked_channels: set[str],
    local_scan_span: int,
    max_step_delta: int,
) -> list[dict[str, Any]]:
    return _generate_level_scan_commands(
        region=region,
        samples=samples,
        seed=seed,
        locked_channels=locked_channels,
        level_fn=lambda name: _local_scan_levels(name, local_scan_span),
        output_sampling_mode="local_scan",
        max_step_delta=max_step_delta,
    )


def _generate_edge_scan_commands(
    region: str,
    samples: int,
    seed: int,
    locked_channels: set[str],
    include_edge_extremes: bool,
    max_step_delta: int,
) -> list[dict[str, Any]]:
    return _generate_level_scan_commands(
        region=region,
        samples=samples,
        seed=seed,
        locked_channels=locked_channels,
        level_fn=lambda name: _edge_scan_levels(name, include_edge_extremes),
        output_sampling_mode="edge_scan",
        max_step_delta=max_step_delta,
    )


def _generate_level_scan_commands(
    region: str,
    samples: int,
    seed: int,
    locked_channels: set[str],
    level_fn: Any,
    output_sampling_mode: str,
    max_step_delta: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    active_channels = [
        name for name in _active_channels_for_region(region, locked_channels)
        if level_fn(name)
    ]
    if not active_channels:
        raise ValueError(f"region={region} 没有可扫描通道")

    candidates: list[tuple[list[str], dict[str, int]]] = []

    # 单通道扫描：每次只让一个通道偏离 neutral。
    for name in active_channels:
        for level in level_fn(name):
            candidates.append(([name], {name: level}))

    # 双通道扫描：先保证每个通道对至少出现一次，再用其他组合补齐。
    pair_primary: list[tuple[list[str], dict[str, int]]] = []
    pair_extra: list[tuple[list[str], dict[str, int]]] = []
    for left, right in combinations(active_channels, 2):
        left_levels = level_fn(left)
        right_levels = level_fn(right)
        level_pairs = list(product(left_levels, right_levels))
        if not level_pairs:
            continue
        primary_left, primary_right = level_pairs[-1]
        pair_primary.append(([left, right], {left: primary_left, right: primary_right}))
        for left_value, right_value in level_pairs:
            if left_value == primary_left and right_value == primary_right:
                continue
            pair_extra.append(([left, right], {left: left_value, right: right_value}))

    rng.shuffle(pair_primary)
    rng.shuffle(pair_extra)
    candidates.extend(pair_primary)
    candidates.extend(pair_extra)

    # 极端情况下候选不足时，用确定性随机双通道扫描补足。
    while len(candidates) < samples:
        moving = rng.sample(active_channels, 2 if len(active_channels) >= 2 else 1)
        overrides = {
            name: rng.choice(level_fn(name))
            for name in moving
        }
        candidates.append((moving, overrides))

    target_commands: list[dict[str, Any]] = []
    for target_index, (moving_channels, overrides) in enumerate(candidates):
        values = neutral_command()
        for name, value in overrides.items():
            values[CHANNEL_NAMES.index(name)] = value
        target_commands.append(
            _command_record(
                target_index,
                region,
                values,
                output_sampling_mode,
                list(moving_channels),
                body_sample_index=target_index,
            )
        )

    # scan/local_scan 先追求覆盖顺序：单通道全覆盖，再双通道组合。
    # 相邻步进由 _append_path_commands 保证，因此这里不再用 nearest 重排。
    ordered_targets = target_commands
    active_channel_set = set(active_channels)
    commands: list[dict[str, Any]] = []
    current_values = neutral_command()
    target_cycle = list(ordered_targets)
    reverse_cycle = list(reversed(ordered_targets))
    while len(commands) < samples:
        added_this_cycle = 0
        for cycle in (target_cycle, reverse_cycle):
            for target in cycle:
                before = len(commands)
                current_values = _append_path_commands(
                    commands,
                    current_values,
                    target["values"],
                    region,
                    output_sampling_mode,
                    active_channel_set,
                    max_step_delta,
                    samples,
                )
                added_this_cycle += len(commands) - before
                if len(commands) >= samples:
                    break
            if len(commands) >= samples:
                break
        if added_this_cycle == 0:
            break
    return commands


def _anchor_commands(region: str, anchor_group: str, repeats: int) -> list[dict[str, Any]]:
    commands: list[dict[str, Any]] = []
    for repeat_index in range(repeats):
        commands.append(
            _command_record(
                sample_index=-1,
                region=region,
                values=neutral_command(),
                sampling_mode="anchor",
                moving_channels=[],
                body_sample_index=None,
                anchor_group=anchor_group,
                anchor_repeat_index=repeat_index,
            )
        )
    return commands


def _reindex_commands(commands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for sample_index, command in enumerate(commands):
        command["sample_index"] = sample_index
    return commands


def _transition_commands(
    start_values: list[int],
    target_values: list[int],
    region: str,
    max_step_delta: int,
) -> list[dict[str, Any]]:
    path = _bounded_path_values(start_values, target_values, max_step_delta)
    # 目标点本身会由后续 body 或 anchor 命令采集，这里只保留中间路径点。
    if path and path[-1] == target_values:
        path = path[:-1]
    return [
        _command_record(
            sample_index=-1,
            region=region,
            values=values,
            sampling_mode="anchor_transition",
            moving_channels=CHANNEL_NAMES,
            body_sample_index=None,
        )
        for values in path
    ]


def _insert_anchors(
    commands: list[dict[str, Any]],
    region: str,
    repeats: int,
    max_step_delta: int,
) -> list[dict[str, Any]]:
    if repeats <= 0:
        return _reindex_commands(commands)

    midpoint = len(commands) // 2
    anchored = _anchor_commands(region, "start", repeats)
    current_values = neutral_command()

    def append_body_sequence(body_commands: list[dict[str, Any]]) -> None:
        nonlocal current_values
        for command in body_commands:
            anchored.extend(
                _transition_commands(
                    current_values,
                    command["values"],
                    region,
                    max_step_delta,
                )
            )
            anchored.append(command)
            current_values = command["values"]

    append_body_sequence(commands[:midpoint])
    anchored.extend(_transition_commands(current_values, neutral_command(), region, max_step_delta))
    current_values = neutral_command()
    anchored.extend(_anchor_commands(region, "middle", repeats))

    append_body_sequence(commands[midpoint:])
    anchored.extend(_transition_commands(current_values, neutral_command(), region, max_step_delta))
    anchored.extend(_anchor_commands(region, "end", repeats))
    return _reindex_commands(anchored)


def _command_distance(left: list[int], right: list[int]) -> tuple[int, int]:
    deltas = [abs(a - b) for a, b in zip(left, right)]
    return max(deltas), sum(deltas)


def _order_body_commands(commands: list[dict[str, Any]], strategy: str) -> list[dict[str, Any]]:
    if strategy == "generation":
        return commands
    if strategy != "nearest":
        raise ValueError(f"未知 order_strategy={strategy}")

    remaining = list(commands)
    ordered: list[dict[str, Any]] = []
    current_values = neutral_command()

    while remaining:
        best_index = min(
            range(len(remaining)),
            key=lambda idx: (
                _command_distance(current_values, remaining[idx]["values"]),
                remaining[idx].get("body_sample_index", idx),
            ),
        )
        command = remaining.pop(best_index)
        ordered.append(command)
        current_values = command["values"]

    return ordered


def _generate_commands(
    region: str,
    samples: int,
    seed: int,
    sampling_mode: str,
    anchor_repeats: int,
    order_strategy: str,
    extreme_sample_probability: float,
    locked_channels: set[str],
    include_edge_extremes: bool,
    local_scan_span: int,
    max_step_delta: int,
) -> list[dict[str, Any]]:
    if sampling_mode == "random":
        commands = _generate_random_commands(
            region,
            samples,
            seed,
            extreme_sample_probability,
            locked_channels,
            include_edge_extremes,
            max_step_delta,
        )
        return _insert_anchors(commands, region, anchor_repeats, max_step_delta)
    if sampling_mode == "scan":
        commands = _generate_scan_commands(
            region,
            samples,
            seed,
            locked_channels,
            include_edge_extremes,
            max_step_delta,
        )
        return _insert_anchors(commands, region, anchor_repeats, max_step_delta)
    if sampling_mode == "edge_scan":
        commands = _generate_edge_scan_commands(
            region,
            samples,
            seed,
            locked_channels,
            include_edge_extremes,
            max_step_delta,
        )
        return _insert_anchors(commands, region, anchor_repeats, max_step_delta)
    if sampling_mode == "local_random":
        commands = _generate_local_random_commands(
            region,
            samples,
            seed,
            locked_channels,
            local_scan_span,
        )
        return _insert_anchors(commands, region, anchor_repeats, max_step_delta)
    if sampling_mode == "local_scan":
        commands = _generate_local_scan_commands(
            region,
            samples,
            seed,
            locked_channels,
            local_scan_span,
            max_step_delta,
        )
        return _insert_anchors(commands, region, anchor_repeats, max_step_delta)
    raise ValueError(f"未知 sampling_mode={sampling_mode}")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="21 通道人头 mapping 数据采集。默认 dry-run，不连接串口/相机。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true", help="只生成采样计划和协议帧")
    parser.add_argument("--serial", action="store_true", help="真实串口发送并采集相机/MediaPipe 数据")
    parser.add_argument("--port", type=str, default=None, help="串口端口，例如 COM5 或 /dev/tty.usbserial")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="串口波特率")
    parser.add_argument("--mode", type=int, default=DEFAULT_MODE, help="控制协议 mode 字节")
    parser.add_argument("--allow-uncalibrated", action="store_true", help="限位未标定时仍允许真实发送")

    parser.add_argument("--region", choices=sorted(REGIONS), default="upper", help="采样分区")
    parser.add_argument(
        "--sampling-mode",
        choices=["random", "scan", "edge_scan", "local_random", "local_scan"],
        default="random",
        help="采样模式：random 为完整软限位随机路径；scan 为完整软限位单/双通道扫描路径；edge_scan 为软限位两端专项扫描；local_scan 用于 baseline 附近局部扫描；local_random 为可选局部随机诊断模式",
    )
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="采样姿态数量")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="随机种子")
    parser.add_argument(
        "--lock-channels",
        type=str,
        default="",
        help="本次采集临时锁定的通道，逗号分隔，例如 S7,S8,S19,S21",
    )
    parser.add_argument(
        "--lock-regions",
        type=str,
        default="",
        help="本次采集临时锁定的区域，逗号分隔，例如 eyeballs,brows",
    )
    parser.add_argument(
        "--order-strategy",
        choices=["nearest", "generation"],
        default=DEFAULT_COMMAND_ORDER_STRATEGY,
        help="命令执行顺序：nearest 尽量减少相邻姿态跳变；generation 保持生成顺序",
    )
    parser.add_argument(
        "--extreme-sample-probability",
        type=float,
        default=DEFAULT_EXTREME_SAMPLE_PROBABILITY,
        help="S9/S10 等边界敏感通道采到极限侧全范围的概率",
    )
    parser.add_argument(
        "--include-edge-extremes",
        action="store_true",
        help="允许 S9/S10 等边界敏感通道在 scan/采样中使用完整软限位；建议只用于短补采",
    )
    parser.add_argument(
        "--local-scan-span",
        type=int,
        default=DEFAULT_LOCAL_SCAN_SPAN,
        help="局部扫描总窗口宽度；0 表示按通道默认值，眼/下巴 16=±8，眉/嘴 24=±12",
    )
    parser.add_argument(
        "--local-scan-radius",
        dest="local_scan_span",
        type=int,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--burst-frames", type=int, default=DEFAULT_BURST_FRAMES, help="每个姿态拍几帧")
    parser.add_argument("--burst-interval", type=float, default=DEFAULT_BURST_INTERVAL, help="burst 帧间隔秒数")
    parser.add_argument("--stabilize-wait", type=float, default=DEFAULT_STABILIZE_WAIT, help="发送电机后等待稳定秒数")
    parser.add_argument(
        "--max-step-delta",
        type=int,
        default=DEFAULT_MAX_STEP_DELTA,
        help="真实发送时每个中间转场命令允许的单通道最大变化；0 表示不插入转场",
    )
    parser.add_argument(
        "--step-wait",
        type=float,
        default=DEFAULT_STEP_WAIT_SECONDS,
        help="中间转场命令之间的等待秒数；中间转场不会拍照或写入 dataset",
    )
    parser.add_argument("--save-sample-every", type=int, default=DEFAULT_SAVE_SAMPLE_EVERY, help="每隔多少个姿态保存一张抽检图")
    parser.add_argument("--rest-every-samples", type=int, default=DEFAULT_REST_EVERY_SAMPLES, help="每完成多少组姿态后休息；0 表示不休息")
    parser.add_argument("--rest-seconds", type=float, default=DEFAULT_REST_SECONDS, help="每次批间休息秒数")
    parser.add_argument("--anchor-repeats", type=int, default=DEFAULT_ANCHOR_REPEATS, help="在开头/中间/结尾各重复采集多少条 hardware_neutral anchor；0 表示关闭")
    parser.add_argument(
        "--anchor-analysis",
        choices=["auto", "off"],
        default="auto",
        help="真实采集完成后是否自动分析 anchor 漂移并生成训练质量过滤文件",
    )
    parser.add_argument("--anchor-top-k", type=int, default=8, help="anchor 分析中每条记录输出的 top blendshape 漂移数量")

    parser.add_argument("--camera-id", type=int, default=DEFAULT_CAMERA_ID, help="OpenCV camera id")
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH, help="请求相机宽度")
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT, help="请求相机高度")
    parser.add_argument("--camera-fps", type=int, default=DEFAULT_CAMERA_FPS, help="请求相机 FPS")
    parser.add_argument("--camera-warmup-seconds", type=float, default=DEFAULT_CAMERA_WARMUP_SECONDS, help="打开相机后预热秒数")
    parser.add_argument("--camera-nonblack-timeout", type=float, default=DEFAULT_CAMERA_NONBLACK_TIMEOUT_SECONDS, help="采集前等待非黑帧秒数")
    parser.add_argument("--camera-flush-frames", type=int, default=DEFAULT_CAMERA_FLUSH_FRAMES, help="每次电机稳定后先丢弃多少帧相机缓冲")
    parser.add_argument("--camera-flush-interval", type=float, default=DEFAULT_CAMERA_FLUSH_INTERVAL, help="丢弃相机缓冲帧时的帧间隔秒数")
    parser.add_argument("--black-mean-threshold", type=float, default=2.0, help="黑帧 mean 阈值")
    parser.add_argument("--black-max-threshold", type=int, default=8, help="黑帧 max 阈值")
    parser.add_argument("--allow-black-camera", action="store_true", help="即使启动检查是黑帧也继续采集，仅用于诊断")
    parser.add_argument(
        "--camera-backend",
        choices=["auto", "dshow", "msmf"],
        default=DEFAULT_CAMERA_BACKEND,
        help="OpenCV 相机后端。Windows 上推荐先试 dshow",
    )
    parser.add_argument("--preview-frames", type=int, default=DEFAULT_PREVIEW_FRAMES, help="采集开始前保存几张预览图")
    parser.add_argument("--confidence", type=float, default=DEFAULT_MEDIAPIPE_CONFIDENCE, help="MediaPipe 人脸检测置信度")
    parser.add_argument("--skip-mediapipe-preflight", action="store_true", help="跳过 MediaPipe 子进程自检")

    parser.add_argument("--name", type=str, default=None, help="run 目录名")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT, help="输出根目录")
    return parser


def _check_pyserial_available() -> None:
    try:
        import serial  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境没有安装 pyserial。请先安装 pyserial，或使用 --dry-run。") from exc


def _mediapipe_preflight(model_path: Path, timeout_s: float = 30.0) -> tuple[bool, str]:
    """在子进程里初始化 MediaPipe，避免 C++ abort 杀掉主采集进程。"""
    code = (
        "from pathlib import Path\n"
        "from dataset_capture.extractor import FaceExtractor\n"
        f"extractor = FaceExtractor(Path({str(model_path)!r}))\n"
        "extractor.close()\n"
        "print('ok')\n"
    )
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not existing_pythonpath
        else str(PROJECT_ROOT) + os.pathsep + existing_pythonpath
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "MediaPipe 初始化超时。"

    if result.returncode == 0:
        return True, result.stdout.strip()
    detail = (result.stderr or result.stdout or "").strip()
    return False, detail[-1600:]


def _validate_args(args: argparse.Namespace) -> bool:
    dry_run = args.dry_run or not args.serial
    if args.samples <= 0:
        raise ValueError("--samples 必须大于 0")
    if args.burst_frames <= 0:
        raise ValueError("--burst-frames 必须大于 0")
    if args.rest_every_samples < 0:
        raise ValueError("--rest-every-samples 必须大于等于 0")
    if args.rest_seconds < 0:
        raise ValueError("--rest-seconds 必须大于等于 0")
    if args.anchor_repeats < 0:
        raise ValueError("--anchor-repeats 必须大于等于 0")
    if args.anchor_top_k <= 0:
        raise ValueError("--anchor-top-k 必须大于 0")
    if args.extreme_sample_probability < 0 or args.extreme_sample_probability > 1:
        raise ValueError("--extreme-sample-probability 必须在 0-1")
    if args.local_scan_span < 0:
        raise ValueError("--local-scan-span 必须大于等于 0")
    if args.max_step_delta < 0:
        raise ValueError("--max-step-delta 必须大于等于 0")
    if args.step_wait < 0:
        raise ValueError("--step-wait 必须大于等于 0")
    if args.serial:
        if not args.port:
            raise ValueError("使用 --serial 时必须提供 --port")
        if not args.allow_uncalibrated:
            raise ValueError(
                "当前限位尚未标定。若确认只做小幅安全探索，请追加 --allow-uncalibrated。"
            )
        _check_pyserial_available()
    return dry_run


def _base_metadata(args: argparse.Namespace, dry_run: bool, commands: list[dict[str, Any]]) -> dict[str, Any]:
    locked_channels = sorted(_resolve_locked_channels(args.lock_channels, args.lock_regions))
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "dry_run" if dry_run else "collecting",
        "camera_note": CAMERA_PROFILE_NOTE,
        "model_path": MODEL_PATH,
        "dry_run": dry_run,
        "region": args.region,
        "region_channels": REGIONS[args.region],
        "region_note": REGION_NOTES.get(args.region, ""),
        "locked_channels": locked_channels,
        "frozen_channels": sorted(FROZEN_CHANNELS),
        "temporary_unavailable_channels": sorted(TEMP_UNAVAILABLE_CHANNELS),
        "permanent_excluded_channels": sorted(PERMANENT_EXCLUDED_CHANNELS),
        "training_output_channels": TRAINING_OUTPUT_CHANNELS,
        "sampling_mode": args.sampling_mode,
        "order_strategy": args.order_strategy,
        "max_step_delta": args.max_step_delta,
        "step_wait": args.step_wait,
        "extreme_sample_probability": args.extreme_sample_probability,
        "local_scan_span": args.local_scan_span,
        "channel_local_scan_spans": CHANNEL_LOCAL_SCAN_SPANS,
        "include_edge_extremes": args.include_edge_extremes,
        "edge_avoid_channels": EDGE_AVOID_CHANNELS,
        "anchor_drift_thresholds": ANCHOR_DRIFT_THRESHOLDS,
        "burst_stability_thresholds": BURST_STABILITY_THRESHOLDS,
        "samples_requested": args.samples,
        "total_commands": len(commands),
        "burst_frames": args.burst_frames,
        "anchor": {
            "enabled": args.anchor_repeats > 0,
            "repeats_per_group": args.anchor_repeats,
            "groups": ["start", "middle", "end"] if args.anchor_repeats > 0 else [],
            "pose": "hardware_neutral",
            "extra_commands": args.anchor_repeats * 3,
            "samples_requested_excludes_anchors": True,
        },
        "rest_every_samples": args.rest_every_samples,
        "rest_seconds": args.rest_seconds,
        "camera_flush_frames": args.camera_flush_frames,
        "camera_flush_interval": args.camera_flush_interval,
        "channel_names": CHANNEL_NAMES,
        "servo_specs": specs_as_dict(),
        "manual_limits_loaded": MANUAL_LIMITS_LOADED,
        "manual_limits_path": MANUAL_LIMITS_PATH,
        "first_frame_hex": frame_hex(build_frame(commands[0]["values"], args.mode)) if commands else "",
    }


def _rest_between_batches(completed_count: int, total_samples: int, args: argparse.Namespace) -> None:
    if args.rest_every_samples <= 0 or args.rest_seconds <= 0:
        return
    if completed_count >= total_samples or completed_count % args.rest_every_samples != 0:
        return

    rest_seconds = float(args.rest_seconds)
    print(
        f"[休息] 已完成 {completed_count}/{total_samples} 组，"
        f"休息 {rest_seconds / 60:.1f} 分钟后继续。"
    )

    remaining = rest_seconds
    next_notice = 30.0
    while remaining > 0:
        step = min(remaining, next_notice)
        time.sleep(step)
        remaining -= step
        if remaining > 0:
            print(f"[休息] 剩余约 {remaining / 60:.1f} 分钟")

    print("[休息] 休息结束，继续采集。")


def _stepped_values(
    start_values: list[int],
    target_values: list[int],
    max_step_delta: int,
) -> list[list[int]]:
    if max_step_delta <= 0:
        return [target_values]
    max_delta = max(abs(a - b) for a, b in zip(start_values, target_values))
    if max_delta <= max_step_delta:
        return [target_values]

    steps = (max_delta + max_step_delta - 1) // max_step_delta
    path: list[list[int]] = []
    for step_index in range(1, steps + 1):
        ratio = step_index / steps
        path.append(
            [
                int(round(start + (target - start) * ratio))
                for start, target in zip(start_values, target_values)
            ]
        )
    return path


def _send_with_step_limit(
    controller: SerialServoController,
    current_values: list[int],
    target_values: list[int],
    args: argparse.Namespace,
) -> tuple[list[int], int]:
    path = _stepped_values(current_values, target_values, args.max_step_delta)
    for values in path:
        controller.send(values)
        if args.step_wait > 0:
            time.sleep(args.step_wait)
    return list(target_values), max(0, len(path) - 1)


def _run_anchor_quality_analysis(run_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    if args.anchor_analysis == "off":
        return {"status": "skipped", "reason": "--anchor-analysis off"}
    if args.anchor_repeats <= 0:
        return {"status": "skipped", "reason": "--anchor-repeats 0，没有 anchor 样本"}
    if not (run_dir / "dataset.npz").exists():
        return {"status": "skipped", "reason": "没有 dataset.npz"}

    output_dir = DIAGNOSTICS_ROOT / f"anchor_drift_{run_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        if __package__:
            from .analyze_anchor_drift import analyze_anchor_drift
        else:
            from analyze_anchor_drift import analyze_anchor_drift

        summary = analyze_anchor_drift(
            run_dir=run_dir,
            output_dir=output_dir,
            top_k=args.anchor_top_k,
            thresholds=ANCHOR_DRIFT_THRESHOLDS,
        )
    except Exception as exc:
        return {
            "status": "failed",
            "error": str(exc),
            "output_dir": str(output_dir),
        }

    return {
        "status": "completed",
        "output_dir": str(output_dir),
        "quality": summary.get("quality", {}),
        "training_filter": summary.get("training_filter", {}),
    }


def run(args: argparse.Namespace) -> Path:
    dry_run = _validate_args(args)
    locked_channels = _resolve_locked_channels(args.lock_channels, args.lock_regions)
    commands = _generate_commands(
        args.region,
        args.samples,
        args.seed,
        args.sampling_mode,
        args.anchor_repeats,
        args.order_strategy,
        args.extreme_sample_probability,
        locked_channels,
        args.include_edge_extremes,
        args.local_scan_span,
        args.max_step_delta,
    )
    run_dir = make_run_dir(args.output_root, args.name)

    run_config = {
        "args": vars(args),
        "effective_dry_run": dry_run,
        "regions": REGIONS,
        "region_notes": REGION_NOTES,
        "locked_channels": sorted(locked_channels),
        "frozen_channels": sorted(FROZEN_CHANNELS),
        "temporary_unavailable_channels": sorted(TEMP_UNAVAILABLE_CHANNELS),
        "permanent_excluded_channels": sorted(PERMANENT_EXCLUDED_CHANNELS),
        "training_output_channels": TRAINING_OUTPUT_CHANNELS,
        "poses": poses_as_dict(),
        "anchor_drift_thresholds": ANCHOR_DRIFT_THRESHOLDS,
        "burst_stability_thresholds": BURST_STABILITY_THRESHOLDS,
        "manual_limits_loaded": MANUAL_LIMITS_LOADED,
        "manual_limits_path": MANUAL_LIMITS_PATH,
        "servo_specs": specs_as_dict(),
    }
    write_json(run_dir / "run_config.json", run_config)

    metadata = _base_metadata(args, dry_run, commands)
    write_json(run_dir / "metadata.json", metadata)
    write_command_plan(run_dir / "commands.csv", commands, args.mode, SERVO_SPECS)

    if dry_run:
        print("dry-run 完成：已生成采样计划，不连接串口/相机。")
        print(f"输出目录: {run_dir}")
        print(f"首条协议帧: {metadata['first_frame_hex']}")
        return run_dir

    if not args.skip_mediapipe_preflight:
        ok, detail = _mediapipe_preflight(MODEL_PATH)
        if not ok:
            metadata.update(
                {
                    "status": "mediapipe_preflight_failed",
                    "mediapipe_preflight_error": detail,
                }
            )
            write_json(run_dir / "metadata.json", metadata)
            raise RuntimeError(
                "MediaPipe 自检失败。当前环境可能没有可用图形上下文，"
                "或官方 mediapipe 包无法初始化 FaceLandmarker。"
                f"详细信息已写入 metadata.json。摘要: {detail[:300]}"
            )

    controller = SerialServoController(args.port, args.baud, args.mode)
    cv2, CameraCapture, is_probably_black_frame, FaceExtractor, aggregate_results = _load_capture_dependencies()
    camera = None
    extractor = None
    writer = DatasetWriter(run_dir, SERVO_SPECS)
    status = "completed"
    start_time = time.time()
    current_values = neutral_command()
    inserted_transition_commands = 0

    try:
        camera = CameraCapture(
            args.camera_id,
            args.camera_width,
            args.camera_height,
            args.camera_fps,
            backend=args.camera_backend,
            warmup_frames=max(1, int(args.camera_warmup_seconds * max(1, args.camera_fps))),
        )
        preview_paths = camera.save_preview(writer.preview_dir, args.preview_frames)
        startup_frame, startup_stats, startup_attempts, startup_black = camera.wait_for_non_black(
            args.camera_nonblack_timeout,
            mean_threshold=args.black_mean_threshold,
            max_threshold=args.black_max_threshold,
        )
        startup_path = ""
        if startup_frame is not None:
            startup_path = str(writer.preview_dir / "startup_check.png")
            cv2.imwrite(startup_path, startup_frame)
        if startup_frame is None or (
            is_probably_black_frame(
                startup_frame,
                mean_threshold=args.black_mean_threshold,
                max_threshold=args.black_max_threshold,
            )
            and not args.allow_black_camera
        ):
            status = "camera_black"
            metadata.update(
                {
                    "status": status,
                    "camera_actual_profile": camera.actual_profile,
                    "preview_paths": preview_paths,
                    "camera_startup_check": {
                        "frame_path": startup_path,
                        "attempts": startup_attempts,
                        "black": startup_black,
                        "stats": startup_stats,
                    },
                }
            )
            write_json(run_dir / "metadata.json", metadata)
            raise RuntimeError(
                "相机启动检查仍为黑帧，已停止采集且未发送任何姿态命令。"
                "请在 Windows 上关闭占用相机的软件，检查 Logi 隐私/遮挡状态，"
                "或重新插拔相机后先运行 camera_mediapipe_check.py。"
            )
        extractor = FaceExtractor(MODEL_PATH, confidence=args.confidence)

        metadata.update(
            {
                "status": "collecting",
                "camera_actual_profile": camera.actual_profile,
                "preview_paths": preview_paths,
                "camera_startup_check": {
                    "frame_path": startup_path,
                    "attempts": startup_attempts,
                    "black": startup_black,
                    "stats": startup_stats,
                },
            }
        )
        write_json(run_dir / "metadata.json", metadata)

        total_commands = len(commands)
        for command in commands:
            sample_index = command["sample_index"]
            values = command["values"]
            current_values, transition_count = _send_with_step_limit(
                controller,
                current_values,
                values,
                args,
            )
            inserted_transition_commands += transition_count
            time.sleep(args.stabilize_wait)
            camera.flush_frames(args.camera_flush_frames, args.camera_flush_interval)

            frames = camera.capture_burst(args.burst_frames, args.burst_interval)
            if not frames:
                writer.add_failure(
                    sample_index,
                    args.region,
                    values,
                    "camera_empty",
                    "相机未返回任何帧",
                    sampling_mode=command.get("sampling_mode", "random"),
                    moving_channels=command.get("moving_channels", []),
                    body_sample_index=command.get("body_sample_index"),
                    anchor_group=command.get("anchor_group", ""),
                    anchor_repeat_index=command.get("anchor_repeat_index"),
                )
                print(f"[{sample_index + 1}/{total_commands}] 相机无帧，跳过")
                _rest_between_batches(sample_index + 1, total_commands, args)
                continue

            results = []
            sample_frame_path = ""
            for frame in frames:
                result = extractor.extract(frame)
                if result is not None:
                    results.append(result)
                    if not sample_frame_path and args.save_sample_every > 0:
                        if sample_index % args.save_sample_every == 0:
                            sample_frame_path = writer.save_sample_frame(frame, sample_index)

            if not results or extractor.blend_names is None:
                failure_frame_path = writer.save_failure_frame(frames[0], sample_index)
                writer.add_failure(
                    sample_index,
                    args.region,
                    values,
                    "no_face",
                    "burst 中没有检测到有效人脸",
                    frame_path=failure_frame_path,
                    sampling_mode=command.get("sampling_mode", "random"),
                    moving_channels=command.get("moving_channels", []),
                    body_sample_index=command.get("body_sample_index"),
                    anchor_group=command.get("anchor_group", ""),
                    anchor_repeat_index=command.get("anchor_repeat_index"),
                )
                print(f"[{sample_index + 1}/{total_commands}] 未检测到人脸，跳过")
                _rest_between_batches(sample_index + 1, total_commands, args)
                continue

            blend_mean, landmarks_mean, burst_stability = aggregate_results(
                results,
                extractor.blend_names,
            )
            writer.add_sample(
                sample_index=sample_index,
                region=args.region,
                values=values,
                blendshape=blend_mean,
                landmarks=landmarks_mean,
                burst_frames=args.burst_frames,
                valid_frames=len(results),
                clipped_channels=command["clipped_channels"],
                risky_channels=command["risky_channels"],
                burst_stability=burst_stability,
                frame_path=sample_frame_path,
                sampling_mode=command.get("sampling_mode", "random"),
                moving_channels=command.get("moving_channels", []),
                body_sample_index=command.get("body_sample_index"),
                anchor_group=command.get("anchor_group", ""),
                anchor_repeat_index=command.get("anchor_repeat_index"),
            )

            elapsed = time.time() - start_time
            print(
                f"[{sample_index + 1}/{total_commands}] 有效帧 {len(results)}/{args.burst_frames} "
                f"耗时 {elapsed:.1f}s"
            )
            _rest_between_batches(sample_index + 1, total_commands, args)
    except KeyboardInterrupt:
        status = "interrupted"
        print("\n收到中断，保存已采集数据。")
    except Exception:
        if status == "completed":
            status = "failed"
        raise
    finally:
        writer.save()
        if extractor is not None:
            extractor.close()
        if camera is not None:
            camera.close()
        controller.close()

        metadata.update(
            {
                "status": status,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "inserted_transition_commands": inserted_transition_commands,
            }
        )
        if not dry_run:
            quality_report = _run_anchor_quality_analysis(run_dir, args)
            metadata["quality_report"] = quality_report
            if quality_report.get("status") == "completed":
                print(f"anchor 漂移/训练质量分析完成: {quality_report.get('output_dir')}")
                quality = quality_report.get("quality", {})
                if quality:
                    print(f"质量状态: {quality.get('status')} - {quality.get('recommendation_cn')}")
            elif quality_report.get("status") != "skipped":
                print(f"anchor 漂移/训练质量分析未完成: {quality_report}")
        write_json(run_dir / "metadata.json", metadata)

    print(f"采集结束: {status}")
    print(f"输出目录: {run_dir}")
    return run_dir


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
