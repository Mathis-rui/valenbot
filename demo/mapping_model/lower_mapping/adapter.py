"""Scale adapter from raw Morpheus BS to robot-reachable lower BS delta."""

from __future__ import annotations

from typing import Any

import numpy as np

from .blendshape_names import MORPHEUS_BS_NAMES


def _activation(x: np.ndarray, deadzone: float, high: float, gamma: float) -> np.ndarray:
    denom = max(float(high) - float(deadzone), 1e-6)
    a = np.clip((x - float(deadzone)) / denom, 0.0, 1.0)
    if gamma != 1.0:
        a = np.power(a, gamma)
    return a.astype(np.float32)


def _clip_toward_zero(values: np.ndarray, target: float) -> np.ndarray:
    if target >= 0:
        return np.clip(values, 0.0, target).astype(np.float32)
    return np.clip(values, target, 0.0).astype(np.float32)


def project(config: dict[str, Any], morpheus: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Project raw Morpheus 52D output into configured robot target BS deltas."""

    source_by_name = {name: morpheus[:, idx] for idx, name in enumerate(MORPHEUS_BS_NAMES)}
    outputs: dict[str, np.ndarray] = {}
    weak_contrib: dict[str, np.ndarray] = {}

    for feature, item in config["features"].items():
        x = source_by_name[feature]
        out = np.zeros_like(x, dtype=np.float32)
        pos = item["positive"]
        if item["direct_target_enabled"] and pos["enabled"]:
            out += _activation(x, pos["morpheus_deadzone"], pos["morpheus_high"], pos["gamma"]) * float(
                pos["robot_target_delta"]
            )
        neg = item["negative"]
        if item["direct_target_enabled"] and neg["enabled"]:
            neg_act = _activation(-x, neg["morpheus_deadzone_abs"], neg["morpheus_high_abs"], neg["gamma"])
            out += neg_act * float(neg["robot_target_delta"])
        outputs[feature] = out.astype(np.float32)

    for source, rule in config.get("weak_robot_policy", {}).get("remap_features", {}).items():
        x = source_by_name[source]
        source_act = _activation(x, rule["source_morpheus_deadzone"], rule["source_morpheus_high"], 1.0)
        for remap in rule["remaps"]:
            target = remap["target"]
            target_item = config["features"][target]
            target_delta = float(target_item["positive"]["robot_target_delta"])
            add = source_act * float(remap["weight"]) * target_delta
            outputs[target] = _clip_toward_zero(outputs[target] + add, target_delta)
            weak_contrib[target] = weak_contrib.get(target, np.zeros_like(add, dtype=np.float32)) + add

    return outputs, weak_contrib

