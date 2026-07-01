#!/usr/bin/env python3
"""分析采集 run 中 start/middle/end anchor 的表情漂移。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

try:
    from .config import (
        ANCHOR_DRIFT_THRESHOLDS,
        BURST_STABILITY_THRESHOLDS,
        DIAGNOSTICS_ROOT,
        OUTPUT_ROOT,
    )
except ImportError:  # 兼容 python dataset_capture/analyze_anchor_drift.py 直接运行
    from config import (
        ANCHOR_DRIFT_THRESHOLDS,
        BURST_STABILITY_THRESHOLDS,
        DIAGNOSTICS_ROOT,
        OUTPUT_ROOT,
    )


def _resolve_run_dir(raw_run: str) -> Path:
    run = Path(raw_run)
    if run.exists():
        return run.resolve()
    candidate = OUTPUT_ROOT / raw_run
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(f"找不到 run: {raw_run}")


def _load_numpy():
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境缺少 numpy，无法分析 anchor 漂移。") from exc
    return np


def _as_str_list(values: Any) -> list[str]:
    return [str(value) for value in values.tolist()]


def _top_blend_deltas(blend_names: list[str], delta: Any, top_k: int) -> list[dict[str, float | str]]:
    np = _load_numpy()
    if not blend_names:
        return []
    order = np.argsort(np.abs(delta))[::-1][:top_k]
    return [
        {
            "name": blend_names[int(index)],
            "delta": float(delta[int(index)]),
            "abs_delta": float(abs(delta[int(index)])),
        }
        for index in order
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _quality_status(rows: list[dict[str, Any]], thresholds: dict[str, float]) -> dict[str, Any]:
    non_start_rows = [row for row in rows if row["anchor_group"] != "start"]
    if not non_start_rows:
        return {
            "status": "unknown",
            "reason": "只有 start anchor，无法判断长时间漂移",
            "recommendation_cn": "建议采集时保留 middle/end anchor。",
        }

    max_blend_mean_abs = max(float(row["blend_mean_abs"]) for row in non_start_rows)
    max_landmark_mean_l2 = max(float(row["landmark_mean_l2"]) for row in non_start_rows)
    min_detection_rate = min(float(row["detection_rate"]) for row in rows)
    detection_rate_fail = thresholds.get(
        "detection_rate_fail",
        thresholds["detection_rate_warn"] * 0.75,
    )

    status = "ok"
    reasons: list[str] = []
    if (
        max_blend_mean_abs >= thresholds["blend_mean_abs_fail"]
        or max_landmark_mean_l2 >= thresholds["landmark_mean_l2_fail"]
        or min_detection_rate < detection_rate_fail
    ):
        status = "fail"
    elif (
        max_blend_mean_abs >= thresholds["blend_mean_abs_warn"]
        or max_landmark_mean_l2 >= thresholds["landmark_mean_l2_warn"]
        or min_detection_rate < thresholds["detection_rate_warn"]
    ):
        status = "warn"

    if max_blend_mean_abs >= thresholds["blend_mean_abs_warn"]:
        reasons.append(f"blend_mean_abs 最大 {max_blend_mean_abs:.4f}")
    if max_landmark_mean_l2 >= thresholds["landmark_mean_l2_warn"]:
        reasons.append(f"landmark_mean_l2 最大 {max_landmark_mean_l2:.4f}")
    if min_detection_rate < thresholds["detection_rate_warn"]:
        reasons.append(f"anchor detection_rate 最低 {min_detection_rate:.3f}")

    recommendations = {
        "ok": "漂移在当前阈值内；训练时排除 anchor，主体样本可正常使用。",
        "warn": "检测到轻中度漂移；训练时建议使用 sample_quality 的 quality_weight 降权，优先抽查 middle/end 附近样本。",
        "fail": "漂移超过失败阈值；训练时建议排除 train_mask=False 的样本，并优先复采该 run 或只保留漂移前的片段。",
    }
    return {
        "status": status,
        "thresholds": thresholds,
        "max_blend_mean_abs": max_blend_mean_abs,
        "max_landmark_mean_l2": max_landmark_mean_l2,
        "min_detection_rate": min_detection_rate,
        "detection_rate_fail": detection_rate_fail,
        "reasons": reasons,
        "recommendation_cn": recommendations[status],
    }


def _group_scores(
    group_summary: dict[str, dict[str, float | int]],
    rows: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for group in {str(row["anchor_group"]) for row in rows}:
        if group == "start":
            scores[group] = 0.0
            continue
        summary = group_summary[group]
        blend_score = float(summary["blend_mean_abs_mean"]) / thresholds["blend_mean_abs_fail"]
        landmark_score = (
            float(summary["landmark_mean_l2_mean"]) / thresholds["landmark_mean_l2_fail"]
        )
        scores[group] = max(blend_score, landmark_score)
    return scores


def _interpolate_score(x: float, points: list[tuple[float, float]]) -> float:
    points = sorted(points)
    if not points:
        return 0.0
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]

    for (left_x, left_score), (right_x, right_score) in zip(points, points[1:]):
        if left_x <= x <= right_x:
            span = right_x - left_x
            if span <= 0:
                return max(left_score, right_score)
            ratio = (x - left_x) / span
            return left_score + (right_score - left_score) * ratio
    return points[-1][1]


def _high_value_weight(value: float, warn: float, fail: float) -> tuple[bool, float, str]:
    """数值越大越差的质量权重。"""
    if value >= fail:
        return False, 0.0, "fail"
    if value <= warn:
        return True, 1.0, "ok"
    ratio = (value - warn) / max(1e-6, fail - warn)
    return True, max(0.25, 1.0 - 0.75 * ratio), "warn"


def _low_value_weight(value: float, warn: float, fail: float) -> tuple[bool, float, str]:
    """数值越小越差的质量权重。"""
    if value < fail:
        return False, 0.0, "fail"
    if value >= warn:
        return True, 1.0, "ok"
    ratio = (warn - value) / max(1e-6, warn - fail)
    return True, max(0.25, 1.0 - 0.75 * ratio), "warn"


def _write_training_filter(
    output_dir: Path,
    sample_indices: list[int],
    anchor_groups: list[str],
    detection_rate: Any,
    burst_blend_std_mean: Any,
    burst_landmark_mean_l2_std: Any,
    rows: list[dict[str, Any]],
    group_summary: dict[str, dict[str, float | int]],
    thresholds: dict[str, float],
    burst_thresholds: dict[str, float],
) -> dict[str, Any]:
    np = _load_numpy()
    group_centers: dict[str, float] = {}
    for group in {row["anchor_group"] for row in rows}:
        group_indices = [float(row["sample_index"]) for row in rows if row["anchor_group"] == group]
        if group_indices:
            group_centers[str(group)] = float(np.mean(group_indices))

    scores = _group_scores(group_summary, rows, thresholds)
    points = [
        (group_centers[group], scores.get(group, 0.0))
        for group in group_centers
        if group in scores
    ]
    warn_score = max(
        thresholds["blend_mean_abs_warn"] / thresholds["blend_mean_abs_fail"],
        thresholds["landmark_mean_l2_warn"] / thresholds["landmark_mean_l2_fail"],
    )

    quality_rows: list[dict[str, Any]] = []
    train_mask: list[bool] = []
    quality_weight: list[float] = []
    drift_score: list[float] = []
    drift_weight: list[float] = []
    detection_weight: list[float] = []
    burst_weight: list[float] = []
    is_anchor: list[bool] = []

    for array_index, (sample_index, anchor_group) in enumerate(zip(sample_indices, anchor_groups)):
        anchor = bool(anchor_group)
        score = _interpolate_score(float(sample_index), points)
        if anchor:
            drift_include = False
            drift_w = 0.0
            reasons = ["anchor_for_drift_check"]
        elif score >= 1.0:
            drift_include = False
            drift_w = 0.0
            reasons = ["anchor_drift_fail"]
        elif score >= warn_score:
            drift_include = True
            decay = (score - warn_score) / max(1e-6, 1.0 - warn_score)
            drift_w = max(0.25, 1.0 - 0.75 * decay)
            reasons = ["anchor_drift_warn"]
        else:
            drift_include = True
            drift_w = 1.0
            reasons = ["ok"]

        det = float(detection_rate[array_index])
        det_include, det_w, det_status = _low_value_weight(
            det,
            thresholds["detection_rate_warn"],
            thresholds.get("detection_rate_fail", thresholds["detection_rate_warn"] * 0.75),
        )
        blend_std = float(burst_blend_std_mean[array_index])
        landmark_std = float(burst_landmark_mean_l2_std[array_index])
        blend_include, blend_w, blend_status = _high_value_weight(
            blend_std,
            burst_thresholds["blend_std_mean_warn"],
            burst_thresholds["blend_std_mean_fail"],
        )
        landmark_include, landmark_w, landmark_status = _high_value_weight(
            landmark_std,
            burst_thresholds["landmark_mean_l2_std_warn"],
            burst_thresholds["landmark_mean_l2_std_fail"],
        )
        if det_status != "ok":
            reasons.append(f"detection_rate_{det_status}")
        if blend_status != "ok":
            reasons.append(f"burst_blend_std_{blend_status}")
        if landmark_status != "ok":
            reasons.append(f"burst_landmark_std_{landmark_status}")

        burst_w = min(blend_w, landmark_w)
        include = drift_include and det_include and blend_include and landmark_include
        weight = min(drift_w, det_w, burst_w) if include else 0.0

        train_mask.append(include)
        quality_weight.append(weight)
        drift_score.append(score)
        drift_weight.append(drift_w)
        detection_weight.append(det_w)
        burst_weight.append(burst_w)
        is_anchor.append(anchor)
        quality_rows.append(
            {
                "array_index": array_index,
                "sample_index": sample_index,
                "anchor_group": anchor_group,
                "is_anchor": int(anchor),
                "drift_score": f"{score:.6f}",
                "drift_weight": f"{drift_w:.6f}",
                "detection_rate": f"{det:.6f}",
                "detection_weight": f"{det_w:.6f}",
                "burst_blend_std_mean": f"{blend_std:.6f}",
                "burst_landmark_mean_l2_std": f"{landmark_std:.6f}",
                "burst_weight": f"{burst_w:.6f}",
                "quality_weight": f"{weight:.6f}",
                "train_mask": int(include),
                "reason": "|".join(reasons),
            }
        )

    csv_path = output_dir / "sample_quality.csv"
    npz_path = output_dir / "sample_quality.npz"
    _write_csv(csv_path, quality_rows)
    np.savez_compressed(
        npz_path,
        sample_index=np.array(sample_indices, dtype=np.int32),
        is_anchor=np.array(is_anchor, dtype=bool),
        train_mask=np.array(train_mask, dtype=bool),
        quality_weight=np.array(quality_weight, dtype=np.float32),
        drift_score=np.array(drift_score, dtype=np.float32),
        drift_weight=np.array(drift_weight, dtype=np.float32),
        detection_rate=np.array(detection_rate, dtype=np.float32),
        detection_weight=np.array(detection_weight, dtype=np.float32),
        burst_blend_std_mean=np.array(burst_blend_std_mean, dtype=np.float32),
        burst_landmark_mean_l2_std=np.array(burst_landmark_mean_l2_std, dtype=np.float32),
        burst_weight=np.array(burst_weight, dtype=np.float32),
    )

    return {
        "csv_path": str(csv_path),
        "npz_path": str(npz_path),
        "trainable_samples": int(sum(train_mask)),
        "excluded_samples": int(len(train_mask) - sum(train_mask)),
        "warn_weighted_samples": int(
            sum(1 for include, weight in zip(train_mask, quality_weight) if include and weight < 1.0)
        ),
        "notes": "训练时排除 anchor，并优先使用 quality_weight 作为样本权重；该权重合并 drift、检测率和 burst 内稳定性。",
    }


def analyze_anchor_drift(
    run_dir: Path,
    output_dir: Path,
    top_k: int,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    np = _load_numpy()
    thresholds = thresholds or ANCHOR_DRIFT_THRESHOLDS
    dataset_path = run_dir / "dataset.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(f"找不到 dataset.npz: {dataset_path}")

    data = np.load(dataset_path, allow_pickle=True)
    required = {"blendshape", "landmarks", "detection_rate", "anchor_group"}
    missing = sorted(required - set(data.files))
    if missing:
        raise RuntimeError(
            f"{dataset_path} 缺少 anchor 分析字段: {missing}。"
            "请用新版 collect.py 加 --anchor-repeats 重新采集。"
        )

    anchor_groups = _as_str_list(data["anchor_group"])
    anchor_indices = [idx for idx, group in enumerate(anchor_groups) if group]
    if not anchor_indices:
        raise RuntimeError(f"{run_dir.name} 没有 anchor 样本，请采集时加 --anchor-repeats。")

    start_indices = [idx for idx in anchor_indices if anchor_groups[idx] == "start"]
    if not start_indices:
        raise RuntimeError(f"{run_dir.name} 没有 start anchor，无法建立漂移基线。")

    blend = data["blendshape"].astype(np.float32)
    landmarks = data["landmarks"].astype(np.float32)
    detection_rate = data["detection_rate"].astype(np.float32)
    burst_blend_std_mean = (
        data["burst_blend_std_mean"].astype(np.float32)
        if "burst_blend_std_mean" in data.files
        else np.zeros_like(detection_rate, dtype=np.float32)
    )
    burst_landmark_mean_l2_std = (
        data["burst_landmark_mean_l2_std"].astype(np.float32)
        if "burst_landmark_mean_l2_std" in data.files
        else np.zeros_like(detection_rate, dtype=np.float32)
    )
    blend_names = _as_str_list(data["blendshape_names"]) if "blendshape_names" in data.files else []
    sample_indices = (
        [int(value) for value in data["sample_index"].tolist()]
        if "sample_index" in data.files
        else list(range(len(blend)))
    )

    baseline_blend = np.mean(blend[start_indices], axis=0)
    baseline_landmarks = np.mean(landmarks[start_indices], axis=0)

    rows: list[dict[str, Any]] = []
    detailed_rows: list[dict[str, Any]] = []
    for idx in anchor_indices:
        group = anchor_groups[idx]
        blend_delta = blend[idx] - baseline_blend
        landmark_delta = landmarks[idx] - baseline_landmarks
        per_landmark_l2 = np.linalg.norm(landmark_delta, axis=1)
        row = {
            "array_index": idx,
            "sample_index": sample_indices[idx],
            "anchor_group": group,
            "detection_rate": float(detection_rate[idx]),
            "blend_l2": float(np.linalg.norm(blend_delta)),
            "blend_mean_abs": float(np.mean(np.abs(blend_delta))),
            "blend_max_abs": float(np.max(np.abs(blend_delta))),
            "landmark_mean_l2": float(np.mean(per_landmark_l2)),
            "landmark_max_l2": float(np.max(per_landmark_l2)),
            "top_blend_deltas": json.dumps(
                _top_blend_deltas(blend_names, blend_delta, top_k),
                ensure_ascii=False,
            ),
        }
        rows.append(row)
        for item in _top_blend_deltas(blend_names, blend_delta, top_k):
            detailed_rows.append(
                {
                    "array_index": idx,
                    "sample_index": sample_indices[idx],
                    "anchor_group": group,
                    **item,
                }
            )

    group_summary: dict[str, dict[str, float | int]] = {}
    for group in sorted({row["anchor_group"] for row in rows}):
        group_rows = [row for row in rows if row["anchor_group"] == group]
        group_summary[group] = {
            "count": len(group_rows),
            "blend_l2_mean": float(np.mean([row["blend_l2"] for row in group_rows])),
            "blend_l2_max": float(np.max([row["blend_l2"] for row in group_rows])),
            "blend_mean_abs_mean": float(np.mean([row["blend_mean_abs"] for row in group_rows])),
            "landmark_mean_l2_mean": float(np.mean([row["landmark_mean_l2"] for row in group_rows])),
            "landmark_mean_l2_max": float(np.max([row["landmark_mean_l2"] for row in group_rows])),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "anchor_drift.csv", rows)
    _write_csv(output_dir / "anchor_top_blend_deltas.csv", detailed_rows)
    quality = _quality_status(rows, thresholds)
    training_filter = _write_training_filter(
        output_dir,
        sample_indices,
        anchor_groups,
        detection_rate,
        burst_blend_std_mean,
        burst_landmark_mean_l2_std,
        rows,
        group_summary,
        thresholds,
        BURST_STABILITY_THRESHOLDS,
    )

    summary = {
        "run_dir": str(run_dir),
        "dataset_path": str(dataset_path),
        "output_dir": str(output_dir),
        "baseline": "mean(start anchors)",
        "anchor_count": len(anchor_indices),
        "start_anchor_count": len(start_indices),
        "group_summary": group_summary,
        "quality": quality,
        "burst_stability_thresholds": BURST_STABILITY_THRESHOLDS,
        "training_filter": training_filter,
        "notes": (
            "blendshape/landmark 漂移越小越好；middle/end anchor 相对 start baseline "
            "的指标可用于判断长采集中的硬件或相机状态漂移。"
            "训练时建议读取 sample_quality.npz/csv，排除 anchor，并按 quality_weight 降权。"
        ),
    }
    (output_dir / "anchor_drift_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="分析 run 中 anchor 样本的 MediaPipe blendshape/landmark 漂移。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run", required=True, help="run 名称或 run 目录路径")
    parser.add_argument("--output-name", default="", help="输出目录名，默认自动生成")
    parser.add_argument("--top-k", type=int, default=8, help="每条 anchor 记录最大的 blendshape 漂移项数量")
    parser.add_argument("--blend-warn", type=float, default=ANCHOR_DRIFT_THRESHOLDS["blend_mean_abs_warn"], help="blend_mean_abs 警告阈值")
    parser.add_argument("--blend-fail", type=float, default=ANCHOR_DRIFT_THRESHOLDS["blend_mean_abs_fail"], help="blend_mean_abs 失败阈值")
    parser.add_argument("--landmark-warn", type=float, default=ANCHOR_DRIFT_THRESHOLDS["landmark_mean_l2_warn"], help="landmark_mean_l2 警告阈值")
    parser.add_argument("--landmark-fail", type=float, default=ANCHOR_DRIFT_THRESHOLDS["landmark_mean_l2_fail"], help="landmark_mean_l2 失败阈值")
    parser.add_argument("--detection-warn", type=float, default=ANCHOR_DRIFT_THRESHOLDS["detection_rate_warn"], help="anchor detection_rate 警告阈值")
    parser.add_argument("--detection-fail", type=float, default=ANCHOR_DRIFT_THRESHOLDS["detection_rate_fail"], help="anchor detection_rate 失败阈值")
    return parser


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()
    run_dir = _resolve_run_dir(args.run)
    output_name = args.output_name or f"anchor_drift_{run_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir = DIAGNOSTICS_ROOT / output_name
    thresholds = {
        "blend_mean_abs_warn": args.blend_warn,
        "blend_mean_abs_fail": args.blend_fail,
        "landmark_mean_l2_warn": args.landmark_warn,
        "landmark_mean_l2_fail": args.landmark_fail,
        "detection_rate_warn": args.detection_warn,
        "detection_rate_fail": args.detection_fail,
    }
    summary = analyze_anchor_drift(run_dir, output_dir, args.top_k, thresholds)
    print(f"anchor 漂移分析完成: {output_dir}")
    print(json.dumps(summary["group_summary"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["quality"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(1)
