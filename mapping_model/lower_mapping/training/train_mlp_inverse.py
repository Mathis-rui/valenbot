#!/usr/bin/env python3
"""Train an MLP inverse model on split temporal pseudo datasets."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset_capture.config import SERVO_SPECS
from mapping_model.lower_mapping.model import ARCHITECTURES, build_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train MLP-base / MLP-wide inverse models from temporal pseudo datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset/pseudo_motor_sequence_trainsets/lower_inverse_pseudo_trainset_v1_20260628/bs_all_geo_aux_lower_base",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT
        / "model_archive/lower_mapping_training_reports/lower_inverse_pseudo_trainset_v1_20260628/bs_all_geo_aux_lower_base/base",
    )
    parser.add_argument("--arch", choices=sorted(ARCHITECTURES), default="base")
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.03)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--max-clips", type=int, default=0, help="0 means all clips. Nonzero uses emotion-balanced clip selection.")
    parser.add_argument("--loss", choices=["smooth_l1", "mse"], default="smooth_l1")
    parser.add_argument("--frame-weight", choices=["mixed_gate", "gate", "uniform"], default="mixed_gate")
    parser.add_argument("--speech-min-weight", type=float, default=0.50)
    parser.add_argument(
        "--bound-penalty",
        type=float,
        default=0.0,
        help="Extra MSE penalty for predictions outside limits_manual-derived feasible motor_delta side. Use >0 for one-sided motor groups.",
    )
    parser.add_argument(
        "--drop-motor-channels",
        default="",
        help="Comma-separated motor channels to remove from labels, e.g. S19. Default keeps all pseudo label channels.",
    )
    parser.add_argument(
        "--mouth-label-repair",
        choices=["none", "jaw_lip_open"],
        default="none",
        help="Repair weak pseudo labels for mouth opening. jaw_lip_open derives S19/S17/S18 supervision from jawOpen input.",
    )
    parser.add_argument(
        "--mouth-repair-jaw-open-ref",
        type=float,
        default=0.28616032,
        help="Robot BS delta treated as full jawOpen for label repair. Default matches adapter jawOpen target after target_gain=0.70.",
    )
    parser.add_argument("--mouth-repair-s19-gain", type=float, default=1.40)
    parser.add_argument("--mouth-repair-s17-gain", type=float, default=0.95)
    parser.add_argument("--mouth-repair-s18-gain", type=float, default=1.05)
    parser.add_argument(
        "--mouth-repair-mix",
        type=float,
        default=1.0,
        help="0 keeps original pseudo labels; 1 fully applies repaired S19/S17/S18 labels.",
    )
    parser.add_argument(
        "--channel-loss-weights",
        default="",
        help="Comma-separated per-motor weights, e.g. S19=2.5,S17=1.8,S18=1.8. Missing channels use 1.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser


def _device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_list(raw: str) -> list[str]:
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def _parse_channel_weights(raw: str, channels: list[str]) -> np.ndarray:
    weights = {channel: 1.0 for channel in channels}
    for part in _parse_list(raw):
        if "=" not in part:
            raise ValueError(f"Bad --channel-loss-weights entry {part!r}; expected S19=2.0")
        channel, value = part.split("=", 1)
        channel = channel.strip()
        if channel not in weights:
            raise ValueError(f"Unknown weighted channel {channel!r}; available={channels}")
        weights[channel] = float(value)
    return np.asarray([weights[channel] for channel in channels], dtype=np.float32)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _select_balanced(records: list[dict[str, Any]], max_clips: int, seed: int) -> list[dict[str, Any]]:
    if max_clips <= 0 or max_clips >= len(records):
        return records
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        buckets.setdefault(str(row.get("emotion_label", "")), []).append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected: list[dict[str, Any]] = []
    labels = sorted(buckets)
    while len(selected) < max_clips and labels:
        next_labels: list[str] = []
        for label in labels:
            if buckets[label] and len(selected) < max_clips:
                selected.append(buckets[label].pop())
            if buckets[label]:
                next_labels.append(label)
        labels = next_labels
    selected.sort(key=lambda r: str(r["clip_id"]))
    return selected


def _split_records(
    records: list[dict[str, Any]],
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        buckets.setdefault(str(row.get("emotion_label", "")), []).append(row)

    splits = {"train": [], "val": [], "test": []}
    for bucket in buckets.values():
        rng.shuffle(bucket)
        n = len(bucket)
        n_train = int(round(n * train_fraction))
        n_val = int(round(n * val_fraction))
        if n >= 3:
            n_train = min(max(n_train, 1), n - 2)
            n_val = min(max(n_val, 1), n - n_train - 1)
        else:
            n_train = max(1, n - 1)
            n_val = 0
        splits["train"].extend(bucket[:n_train])
        splits["val"].extend(bucket[n_train : n_train + n_val])
        splits["test"].extend(bucket[n_train + n_val :])

    for part in splits.values():
        part.sort(key=lambda r: str(r["clip_id"]))
    if not splits["val"]:
        splits["val"] = splits["test"][:] if splits["test"] else splits["train"][-1:]
    if not splits["test"]:
        splits["test"] = splits["val"][:]
    return splits


def _frame_weights(gate: np.ndarray, mode: str, min_weight: float) -> np.ndarray:
    gate = np.asarray(gate, dtype=np.float32)
    if mode == "uniform":
        return np.ones_like(gate, dtype=np.float32)
    if mode == "gate":
        return np.clip(gate, 0.05, 1.0).astype(np.float32)
    return (float(min_weight) + (1.0 - float(min_weight)) * np.clip(gate, 0.0, 1.0)).astype(np.float32)


def _repair_mouth_labels(
    x: np.ndarray,
    y: np.ndarray,
    bs_names: list[str],
    motor_channels: list[str],
    mode: str,
    jaw_open_ref: float,
    s19_gain: float,
    s17_gain: float,
    s18_gain: float,
    mix: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optionally repair pseudo labels for the physical mouth-open triplet.

    The pseudo optimizer can explain jawOpen through other lower motors and leave S19 weak.
    This repair makes the supervision explicit:
    jawOpen target BS increases -> S19 motor delta decreases, S17/S18 increase.
    """

    report: dict[str, Any] = {"mode": mode, "applied": False}
    if mode == "none":
        return y, report
    required_bs = {"jawOpen"}
    required_motor = {"S17", "S18", "S19"}
    if not required_bs.issubset(set(bs_names)) or not required_motor.issubset(set(motor_channels)):
        report["reason"] = "missing jawOpen or S17/S18/S19"
        return y, report

    jaw = np.maximum(x[:, bs_names.index("jawOpen")].astype(np.float32), 0.0)
    ref = max(float(jaw_open_ref), 1e-6)
    open_norm = np.clip(jaw / ref, 0.0, 1.0).astype(np.float32)
    out = y.astype(np.float32).copy()
    mix = float(np.clip(mix, 0.0, 1.0))

    s19 = motor_channels.index("S19")
    s17 = motor_channels.index("S17")
    s18 = motor_channels.index("S18")
    desired_s19 = -np.clip(open_norm * float(s19_gain), 0.0, 1.0)
    desired_s17 = np.clip(open_norm * float(s17_gain), 0.0, 1.0)
    desired_s18 = np.clip(open_norm * float(s18_gain), 0.0, 1.0)

    repaired_s19 = np.minimum(out[:, s19], desired_s19)
    repaired_s17 = np.maximum(out[:, s17], desired_s17)
    repaired_s18 = np.maximum(out[:, s18], desired_s18)
    out[:, s19] = out[:, s19] + mix * (repaired_s19 - out[:, s19])
    out[:, s17] = out[:, s17] + mix * (repaired_s17 - out[:, s17])
    out[:, s18] = out[:, s18] + mix * (repaired_s18 - out[:, s18])
    out[:, s19] = np.clip(out[:, s19], -1.0, 0.0)
    out[:, s17] = np.clip(out[:, s17], 0.0, 1.0)
    out[:, s18] = np.clip(out[:, s18], 0.0, 1.0)

    report.update(
        {
            "applied": True,
            "jaw_open_ref": ref,
            "s19_gain": float(s19_gain),
            "s17_gain": float(s17_gain),
            "s18_gain": float(s18_gain),
            "mix": mix,
            "open_norm_mean": float(np.mean(open_norm)),
            "open_norm_p95": float(np.percentile(open_norm, 95)),
            "changed_abs_mean": float(np.mean(np.abs(out - y))),
            "changed_abs_p95": float(np.percentile(np.abs(out - y), 95)),
        }
    )
    return out, report


def _load_split(
    records: list[dict[str, Any]],
    weight_mode: str,
    min_weight: float,
    bs_names: list[str],
    all_motor_channels: list[str],
    mouth_label_repair: str,
    mouth_repair_jaw_open_ref: float,
    mouth_repair_s19_gain: float,
    mouth_repair_s17_gain: float,
    mouth_repair_s18_gain: float,
    mouth_repair_mix: float,
    keep_motor_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    repair_reports: list[dict[str, Any]] = []
    for row in records:
        path = PROJECT_ROOT / row["pseudo_npz_path"]
        data = np.load(path, allow_pickle=False)
        x = data["model_input_bs_delta"].astype(np.float32)
        y = data["label_motor_delta"].astype(np.float32)
        y, repair_report = _repair_mouth_labels(
            x,
            y,
            bs_names,
            all_motor_channels,
            mouth_label_repair,
            mouth_repair_jaw_open_ref,
            mouth_repair_s19_gain,
            mouth_repair_s17_gain,
            mouth_repair_s18_gain,
            mouth_repair_mix,
        )
        repair_reports.append(repair_report)
        if keep_motor_indices is not None:
            y = y[:, keep_motor_indices]
        gate = data["speech_gate"].astype(np.float32)
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError(f"Bad sample shape in {path}")
        xs.append(x)
        ys.append(y)
        weights.append(_frame_weights(gate, weight_mode, min_weight))
    repair_applied = [r for r in repair_reports if r.get("applied")]
    repair_summary = {
        "mode": mouth_label_repair,
        "clip_count": len(repair_reports),
        "applied_clip_count": len(repair_applied),
        "changed_abs_mean": float(np.mean([r.get("changed_abs_mean", 0.0) for r in repair_applied])) if repair_applied else 0.0,
        "changed_abs_p95": float(np.mean([r.get("changed_abs_p95", 0.0) for r in repair_applied])) if repair_applied else 0.0,
        "open_norm_p95_mean": float(np.mean([r.get("open_norm_p95", 0.0) for r in repair_applied])) if repair_applied else 0.0,
    }
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(weights, axis=0), repair_summary


def _standardizer(x: np.ndarray) -> dict[str, list[float]]:
    mean = x.mean(axis=0).astype(np.float32)
    std = x.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return {"mean": mean.tolist(), "std": std.tolist()}


def _apply_standardizer(x: np.ndarray, standardizer: dict[str, list[float]]) -> np.ndarray:
    mean = np.asarray(standardizer["mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(standardizer["std"], dtype=np.float32).reshape(1, -1)
    return ((x - mean) / std).astype(np.float32)


def _make_loader(
    x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    batch_size: int,
    shuffle: bool,
    workers: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(x.astype(np.float32)),
        torch.from_numpy(y.astype(np.float32)),
        torch.from_numpy(weight.astype(np.float32)),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, drop_last=False)


def _weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    loss_name: str,
    channel_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if loss_name == "mse":
        loss = (pred - target) ** 2
    else:
        loss = torch.nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=0.05)
    if channel_weight is not None:
        loss = loss * channel_weight.reshape(1, -1)
    per_frame = loss.mean(dim=1)
    weight = torch.clamp(weight, min=1e-6)
    return torch.sum(per_frame * weight) / torch.sum(weight)


def _prediction_bound_penalty(pred: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    below = torch.relu(lower.reshape(1, -1) - pred)
    above = torch.relu(pred - upper.reshape(1, -1))
    return torch.mean(below * below + above * above)


def _motor_delta_bounds(channels: list[str]) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float | int]]]:
    lower: list[float] = []
    upper: list[float] = []
    meta: dict[str, dict[str, float | int]] = {}
    for channel in channels:
        spec = SERVO_SPECS[channel]
        negative_span = max(float(spec.neutral - spec.soft_min), 0.0)
        positive_span = max(float(spec.soft_max - spec.neutral), 0.0)
        lo = -1.0 if negative_span > 0.0 else 0.0
        hi = 1.0 if positive_span > 0.0 else 0.0
        lower.append(lo)
        upper.append(hi)
        meta[channel] = {
            "soft_min": int(spec.soft_min),
            "neutral": int(spec.neutral),
            "soft_max": int(spec.soft_max),
            "delta_lower": lo,
            "delta_upper": hi,
        }
    return np.asarray(lower, dtype=np.float32), np.asarray(upper, dtype=np.float32), meta


def _bound_stats(values: np.ndarray, lower: np.ndarray, upper: np.ndarray, channels: list[str], eps: float = 1e-5) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {"invalid_ratio": 0.0, "invalid_count": 0, "value_count": 0, "per_channel": {}}
    lower_2d = lower.reshape(1, -1)
    upper_2d = upper.reshape(1, -1)
    invalid_low = values < lower_2d - eps
    invalid_high = values > upper_2d + eps
    invalid = invalid_low | invalid_high
    per_channel: dict[str, dict[str, float]] = {}
    for idx, channel in enumerate(channels):
        col = values[:, idx]
        per_channel[channel] = {
            "min": float(np.min(col)),
            "p01": float(np.percentile(col, 1)),
            "p50": float(np.percentile(col, 50)),
            "p99": float(np.percentile(col, 99)),
            "max": float(np.max(col)),
            "invalid_low_ratio": float(np.mean(invalid_low[:, idx])),
            "invalid_high_ratio": float(np.mean(invalid_high[:, idx])),
        }
    return {
        "invalid_ratio": float(np.mean(invalid)),
        "invalid_count": int(np.sum(invalid)),
        "value_count": int(values.size),
        "per_channel": per_channel,
    }


def _eval_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_name: str,
    motor_channels: list[str] | None = None,
    bound_penalty: float = 0.0,
    channel_weight: torch.Tensor | None = None,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    total_bound_penalty = 0.0
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    lower_t: torch.Tensor | None = None
    upper_t: torch.Tensor | None = None
    if motor_channels is not None and float(bound_penalty) > 0:
        lower_np, upper_np, _bounds_meta = _motor_delta_bounds(motor_channels)
        lower_t = torch.from_numpy(lower_np).to(device)
        upper_t = torch.from_numpy(upper_np).to(device)
    with torch.no_grad():
        for x, y, weight in loader:
            x = x.to(device)
            y = y.to(device)
            weight = weight.to(device)
            pred = model(x)
            base_loss = _weighted_loss(pred, y, weight, loss_name, channel_weight=channel_weight)
            penalty = (
                _prediction_bound_penalty(pred, lower_t, upper_t)
                if lower_t is not None and upper_t is not None
                else pred.sum() * 0.0
            )
            loss = base_loss + float(bound_penalty) * penalty
            batch_weight = float(torch.sum(weight).detach().cpu())
            total_loss += float(loss.detach().cpu()) * batch_weight
            total_weight += batch_weight
            total_bound_penalty += float(penalty.detach().cpu()) * batch_weight
            preds.append(pred.detach().cpu().numpy().astype(np.float32))
            targets.append(y.detach().cpu().numpy().astype(np.float32))
    pred_np = np.concatenate(preds, axis=0) if preds else np.zeros((0, 0), dtype=np.float32)
    target_np = np.concatenate(targets, axis=0) if targets else np.zeros((0, 0), dtype=np.float32)
    abs_err = np.abs(pred_np - target_np)
    out: dict[str, Any] = {
        "loss": total_loss / max(total_weight, 1e-6),
        "mae": float(np.mean(abs_err)) if abs_err.size else 0.0,
        "mae_p95": float(np.percentile(abs_err, 95)) if abs_err.size else 0.0,
        "max_abs_err": float(np.max(abs_err)) if abs_err.size else 0.0,
        "pred_abs_p95": float(np.percentile(np.abs(pred_np), 95)) if pred_np.size else 0.0,
        "pred_abs_max": float(np.max(np.abs(pred_np))) if pred_np.size else 0.0,
        "target_abs_p95": float(np.percentile(np.abs(target_np), 95)) if target_np.size else 0.0,
        "bound_penalty": total_bound_penalty / max(total_weight, 1e-6),
    }
    if motor_channels is not None and pred_np.size:
        lower, upper, bounds_meta = _motor_delta_bounds(motor_channels)
        out["motor_delta_bounds"] = bounds_meta
        out["pred_bound_stats"] = _bound_stats(pred_np, lower, upper, motor_channels)
        out["target_bound_stats"] = _bound_stats(target_np, lower, upper, motor_channels)
    return out


def _log(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def _svg_curve(rows: list[dict[str, float]]) -> str:
    if not rows:
        return ""
    width, height, pad = 760, 240, 34
    epochs = np.asarray([r["epoch"] for r in rows], dtype=np.float32)
    train = np.asarray([r["train_loss"] for r in rows], dtype=np.float32)
    val = np.asarray([r["val_loss"] for r in rows], dtype=np.float32)
    y_min = float(min(train.min(), val.min()))
    y_max = float(max(train.max(), val.max()))
    if y_max <= y_min:
        y_max = y_min + 1.0

    def points(values: np.ndarray) -> str:
        pts = []
        for epoch, value in zip(epochs, values):
            x = pad + (width - 2 * pad) * (float(epoch) - float(epochs.min())) / max(float(epochs.max() - epochs.min()), 1.0)
            y = height - pad - (height - 2 * pad) * (float(value) - y_min) / (y_max - y_min)
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>'
        f'<polyline points="{points(train)}" fill="none" stroke="#2563eb" stroke-width="2"/>'
        f'<polyline points="{points(val)}" fill="none" stroke="#dc2626" stroke-width="2"/>'
        f'<text x="{pad}" y="22" font-size="13" fill="#1f2937">blue=train, red=val</text>'
        f'<text x="{pad}" y="{height-8}" font-size="12" fill="#667085">epoch {int(epochs.min())}-{int(epochs.max())}</text>'
        "</svg>"
    )


def _write_html(path: Path, summary: dict[str, Any], curve: list[dict[str, float]]) -> None:
    rows = "\n".join(
        "<tr>"
        f"<td>{int(r['epoch'])}</td>"
        f"<td>{r['train_loss']:.6f}</td>"
        f"<td>{r['val_loss']:.6f}</td>"
        f"<td>{r['val_mae']:.6f}</td>"
        "</tr>"
        for r in curve[-80:]
    )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>MLP Inverse Training Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #1f2937; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
    th, td {{ border: 1px solid #d1d5db; padding: 7px 9px; font-size: 13px; text-align: left; }}
    th {{ background: #f3f4f6; }}
    pre {{ background: #f8fafc; border: 1px solid #e5e7eb; padding: 16px; overflow: auto; }}
  </style>
</head>
<body>
  <h1>MLP Inverse Training Report</h1>
  <h2>Summary</h2>
  <pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>
  <h2>Loss Curve</h2>
  {_svg_curve(curve)}
  <h2>Recent Epochs</h2>
  <table><tr><th>epoch</th><th>train loss</th><th>val loss</th><th>val MAE</th></tr>{rows}</table>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def main() -> None:
    args = _parser().parse_args()
    device = _device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_dir = args.dataset_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training.log"
    log_path.write_text("", encoding="utf-8")

    manifest = dataset_dir / "manifest.jsonl"
    records = _read_jsonl(manifest)
    records = _select_balanced(records, int(args.max_clips), int(args.seed))
    splits = _split_records(records, float(args.train_fraction), float(args.val_fraction), int(args.seed))

    first_npz = np.load(PROJECT_ROOT / records[0]["pseudo_npz_path"], allow_pickle=False)
    bs_names = [str(x) for x in first_npz["bs_names"].tolist()]
    all_motor_channels = [str(x) for x in first_npz["motor_channels"].tolist()]
    drop_channels = set(_parse_list(args.drop_motor_channels))
    unknown_drop = sorted(drop_channels - set(all_motor_channels))
    if unknown_drop:
        raise ValueError(f"Unknown --drop-motor-channels entries: {unknown_drop}; available={all_motor_channels}")
    keep_motor_indices = np.asarray(
        [idx for idx, channel in enumerate(all_motor_channels) if channel not in drop_channels],
        dtype=np.int64,
    )
    motor_channels = [all_motor_channels[int(idx)] for idx in keep_motor_indices]
    if not motor_channels:
        raise ValueError("All motor channels were dropped.")

    split_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    label_repair_summary: dict[str, Any] = {}
    for split_name, rows in splits.items():
        x, y, w, repair_summary = _load_split(
            rows,
            args.frame_weight,
            float(args.speech_min_weight),
            bs_names,
            all_motor_channels,
            args.mouth_label_repair,
            float(args.mouth_repair_jaw_open_ref),
            float(args.mouth_repair_s19_gain),
            float(args.mouth_repair_s17_gain),
            float(args.mouth_repair_s18_gain),
            float(args.mouth_repair_mix),
            keep_motor_indices=keep_motor_indices,
        )
        split_data[split_name] = (x, y, w)
        label_repair_summary[split_name] = repair_summary
    x_train, y_train, w_train = split_data["train"]
    standardizer = _standardizer(x_train)
    split_data = {
        name: (_apply_standardizer(x, standardizer), y, w)
        for name, (x, y, w) in split_data.items()
    }

    input_dim = int(split_data["train"][0].shape[1])
    output_dim = int(split_data["train"][1].shape[1])
    model = build_model(args.arch, input_dim, output_dim, dropout=float(args.dropout)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    channel_loss_weights_np = _parse_channel_weights(args.channel_loss_weights, motor_channels)
    channel_loss_weights_t = torch.from_numpy(channel_loss_weights_np).to(device)

    loaders = {
        "train": _make_loader(*split_data["train"], int(args.batch_size), True, int(args.num_workers)),
        "val": _make_loader(*split_data["val"], int(args.batch_size), False, int(args.num_workers)),
        "test": _make_loader(*split_data["test"], int(args.batch_size), False, int(args.num_workers)),
    }

    forward_model_id = str(records[0]["forward_model_id"])

    run_config = {
        "dataset_dir": str(dataset_dir),
        "manifest": str(manifest),
        "forward_model_id": forward_model_id,
        "arch": args.arch,
        "hidden_sizes": ARCHITECTURES[args.arch],
        "input_dim": input_dim,
        "output_dim": output_dim,
        "bs_names": bs_names,
        "motor_channels": motor_channels,
        "all_pseudo_motor_channels": all_motor_channels,
        "drop_motor_channels": sorted(drop_channels),
        "mouth_label_repair": {
            "mode": args.mouth_label_repair,
            "jaw_open_ref": float(args.mouth_repair_jaw_open_ref),
            "s19_gain": float(args.mouth_repair_s19_gain),
            "s17_gain": float(args.mouth_repair_s17_gain),
            "s18_gain": float(args.mouth_repair_s18_gain),
            "mix": float(args.mouth_repair_mix),
            "split_summary": label_repair_summary,
        },
        "channel_loss_weights": {channel: float(weight) for channel, weight in zip(motor_channels, channel_loss_weights_np)},
        "device": str(device),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "dropout": float(args.dropout),
        "loss": args.loss,
        "frame_weight": args.frame_weight,
        "speech_min_weight": float(args.speech_min_weight),
        "bound_penalty": float(args.bound_penalty),
        "split_clip_counts": {name: len(rows) for name, rows in splits.items()},
        "split_frame_counts": {name: int(split_data[name][0].shape[0]) for name in splits},
    }
    _write_json(out_dir / "run_config.json", run_config)
    _log(log_path, "[config]")
    _log(log_path, json.dumps(run_config, ensure_ascii=False, indent=2))

    bound_lower_np, bound_upper_np, _bounds_meta = _motor_delta_bounds(motor_channels)
    bound_lower_t = torch.from_numpy(bound_lower_np).to(device)
    bound_upper_t = torch.from_numpy(bound_upper_np).to(device)

    curve: list[dict[str, float]] = []
    best_val = float("inf")
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    started = time.time()

    metrics_csv = out_dir / "metrics.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_mae", "val_mae_p95", "lr"])
        writer.writeheader()

        for epoch in range(1, int(args.epochs) + 1):
            model.train()
            train_loss_sum = 0.0
            train_weight_sum = 0.0
            for x, y, weight in loaders["train"]:
                x = x.to(device)
                y = y.to(device)
                weight = weight.to(device)
                optimizer.zero_grad(set_to_none=True)
                pred = model(x)
                loss = _weighted_loss(pred, y, weight, args.loss, channel_weight=channel_loss_weights_t)
                if float(args.bound_penalty) > 0:
                    loss = loss + float(args.bound_penalty) * _prediction_bound_penalty(
                        pred,
                        bound_lower_t,
                        bound_upper_t,
                    )
                loss.backward()
                if float(args.grad_clip) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                optimizer.step()
                batch_weight = float(torch.sum(weight).detach().cpu())
                train_loss_sum += float(loss.detach().cpu()) * batch_weight
                train_weight_sum += batch_weight
            train_loss = train_loss_sum / max(train_weight_sum, 1e-6)
            val_metrics = _eval_model(
                model,
                loaders["val"],
                device,
                args.loss,
                motor_channels=motor_channels,
                bound_penalty=float(args.bound_penalty),
                channel_weight=channel_loss_weights_t,
            )
            row = {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_metrics["loss"]),
                "val_mae": float(val_metrics["mae"]),
                "val_mae_p95": float(val_metrics["mae_p95"]),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            writer.writerow(row)
            f.flush()
            curve.append(row)

            if val_metrics["loss"] < best_val:
                best_val = float(val_metrics["loss"])
                best_epoch = epoch
                best_metrics = val_metrics
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "arch": args.arch,
                        "input_dim": input_dim,
                        "output_dim": output_dim,
                        "standardizer": standardizer,
                        "bs_names": bs_names,
                        "motor_channels": motor_channels,
                        "forward_model_id": forward_model_id,
                        "run_config": run_config,
                        "split_clip_ids": {name: [row["clip_id"] for row in rows] for name, rows in splits.items()},
                        "best_epoch": best_epoch,
                        "best_val_metrics": best_metrics,
                    },
                    out_dir / "checkpoint.pt",
                )

            if epoch == 1 or epoch % 10 == 0 or epoch == int(args.epochs):
                msg = (
                    f"epoch={epoch:04d} train_loss={train_loss:.6f} "
                    f"val_loss={val_metrics['loss']:.6f} val_mae={val_metrics['mae']:.6f} "
                    f"best_epoch={best_epoch}"
                )
                print(msg, flush=True)
                _log(log_path, msg)

            if epoch - best_epoch >= int(args.patience):
                _log(log_path, f"early_stop epoch={epoch} best_epoch={best_epoch}")
                break

    checkpoint = torch.load(out_dir / "checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = _eval_model(
        model,
        loaders["test"],
        device,
        args.loss,
        motor_channels=motor_channels,
        bound_penalty=float(args.bound_penalty),
        channel_weight=channel_loss_weights_t,
    )
    elapsed = time.time() - started

    summary = {
        "status": "ok",
        "out_dir": str(out_dir),
        "best_epoch": int(best_epoch),
        "elapsed_sec": elapsed,
        "run_config": run_config,
        "best_val_metrics": best_metrics,
        "test_metrics": test_metrics,
        "reasonableness": {
            "clip_level_split": True,
            "separate_forward_model_label": True,
            "input_is_reachable_robot_bs_delta": True,
            "output_tanh_motor_delta_range": "[-1, 1]",
            "prediction_bound_audit": "summary.test_metrics.pred_bound_stats reports invalid-side outputs against limits_manual feasible ranges",
            "recommended_next": "Train base separately for both forward_model_id; train wide only if base underfits.",
        },
    }
    _write_json(out_dir / "summary.json", summary)
    _write_html(out_dir / "training_report.html", summary, curve)
    _log(log_path, "[summary]")
    _log(log_path, json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
