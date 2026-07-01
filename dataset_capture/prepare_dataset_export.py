"""Prepare filtered dataset folders for training/export.

This script is intentionally conservative:
- it never deletes raw capture runs;
- it excludes anchor and anchor_transition rows from exported datasets;
- it keeps diagnostics summaries next to each exported region.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = ROOT / "dataset_capture" / "runs"
DIAGNOSTICS_ROOT = ROOT / "dataset_capture" / "diagnostics"


@dataclass(frozen=True)
class SourceRun:
    region: str
    run: str
    primary_mode: str
    min_quality_weight: float | None = None
    note: str = ""


PRESET_NEW_HW_20260627 = [
    SourceRun(
        "baseline_scan",
        "new_hw_full_20260627_01/new_hw_full_20260627_01_01_baseline_scan_800",
        "local_scan",
    ),
    SourceRun(
        "mouth_no_jaw",
        "new_hw_full_20260627_01/new_hw_full_20260627_01_02_mouth_no_jaw_600",
        "scan",
    ),
    SourceRun(
        "jaw",
        "new_hw_full_20260627_01/new_hw_full_20260627_01_03_jaw_600",
        "scan",
        min_quality_weight=0.9,
        note="first jaw run: drop rows with quality_weight < 0.9",
    ),
    SourceRun(
        "jaw",
        "new_hw_jaw_lower_upper_20260627_04/new_hw_jaw_lower_upper_20260627_04_01_jaw_300",
        "scan",
    ),
    SourceRun(
        "lower",
        "new_hw_jaw_lower_upper_20260627_04/new_hw_jaw_lower_upper_20260627_04_02_lower_1000",
        "random",
        note="first lower run is intentionally discarded",
    ),
    SourceRun(
        "brows",
        "new_hw_jaw_lower_upper_20260627_04/new_hw_jaw_lower_upper_20260627_04_03_brows_600",
        "scan",
    ),
    SourceRun(
        "eyelids",
        "new_hw_jaw_lower_upper_20260627_04/new_hw_jaw_lower_upper_20260627_04_04_eyelids_600",
        "random",
    ),
    SourceRun(
        "eyeballs",
        "new_hw_jaw_lower_upper_20260627_04/new_hw_jaw_lower_upper_20260627_04_05_eyeballs_600",
        "random",
    ),
    SourceRun(
        "upper",
        "new_hw_jaw_lower_upper_20260627_04/new_hw_jaw_lower_upper_20260627_04_06_upper_600",
        "random",
    ),
]

DISCARDED_RUNS = [
    {
        "run": "new_hw_full_20260627_01/new_hw_full_20260627_01_04_lower_1000",
        "reason": "first lower run explicitly discarded by user",
    }
]


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def _latest_diagnostic(prefix: str) -> Path | None:
    matches = sorted(DIAGNOSTICS_ROOT.glob(f"{prefix}_*"))
    return matches[-1] if matches else None


def _load_quality(run_name: str, n_rows: int) -> tuple[dict[str, np.ndarray], Path | None]:
    diag = _latest_diagnostic(f"anchor_drift_{run_name}")
    if diag is None or not (diag / "sample_quality.npz").exists():
        return {
            "sample_index": np.arange(n_rows, dtype=np.int32),
            "train_mask": np.ones(n_rows, dtype=bool),
            "quality_weight": np.ones(n_rows, dtype=np.float32),
        }, None

    quality = _load_npz(diag / "sample_quality.npz")
    required = {"sample_index", "train_mask", "quality_weight"}
    missing = required - set(quality)
    if missing:
        raise ValueError(f"{diag / 'sample_quality.npz'} missing keys: {sorted(missing)}")
    return quality, diag


def _aligned_quality_arrays(
    dataset: dict[str, np.ndarray], quality: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    sample_index = dataset["sample_index"].astype(np.int64)
    q_index = quality["sample_index"].astype(np.int64)
    if len(q_index) == len(sample_index) and np.array_equal(q_index, sample_index):
        return quality["train_mask"].astype(bool), quality["quality_weight"].astype(np.float32)

    lookup = {int(idx): pos for pos, idx in enumerate(q_index)}
    aligned = np.array([lookup[int(idx)] for idx in sample_index], dtype=np.int64)
    return (
        quality["train_mask"].astype(bool)[aligned],
        quality["quality_weight"].astype(np.float32)[aligned],
    )


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _copy_diagnostics(region_dir: Path, source: SourceRun, run_dir: Path, run_name: str) -> dict[str, str]:
    diagnostics_dir = region_dir / "diagnostics"
    copied: dict[str, str] = {}

    source_meta_dir = diagnostics_dir / "source_runs" / run_name
    for filename in ["metadata.json", "run_config.json", "commands.csv", "failures.csv"]:
        _copy_if_exists(run_dir / filename, source_meta_dir / filename)

    anchor_diag = _latest_diagnostic(f"anchor_drift_{run_name}")
    if anchor_diag is not None:
        target = diagnostics_dir / anchor_diag.name
        target.mkdir(parents=True, exist_ok=True)
        for filename in [
            "anchor_drift_summary.json",
            "anchor_drift.csv",
            "anchor_top_blend_deltas.csv",
            "sample_quality.csv",
            "sample_quality.npz",
        ]:
            _copy_if_exists(anchor_diag / filename, target / filename)
        copied["anchor_drift"] = str(anchor_diag.relative_to(ROOT))

    alignment_diag = _latest_diagnostic(f"alignment_{run_name}")
    if alignment_diag is not None:
        target = diagnostics_dir / alignment_diag.name
        target.mkdir(parents=True, exist_ok=True)
        for filename in ["summary.json", "alignment_contact_sheet.png"]:
            _copy_if_exists(alignment_diag / filename, target / filename)
        copied["alignment"] = str(alignment_diag.relative_to(ROOT))

    return copied


def _concat_arrays(chunks: list[np.ndarray]) -> np.ndarray:
    if not chunks:
        raise ValueError("no chunks to concatenate")
    if chunks[0].ndim == 0:
        return chunks[0]
    return np.concatenate(chunks, axis=0)


def _write_dataset_csv(path: Path, arrays: dict[str, np.ndarray]) -> None:
    channel_names = [str(x) for x in arrays["channel_names"].tolist()]
    fieldnames = [
        "sample_index",
        "source_run",
        "source_sample_index",
        "region",
        "sampling_mode",
        "moving_channels",
        "body_sample_index",
        "quality_weight",
        "detection_rate",
        "burst_blend_std_mean",
        "burst_blend_std_max",
        "burst_landmark_mean_l2_std",
        "burst_landmark_max_l2_std",
        *channel_names,
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        motor = arrays["motor"]
        n_rows = motor.shape[0]
        for i in range(n_rows):
            row: dict[str, Any] = {
                "sample_index": int(arrays["sample_index"][i]),
                "source_run": str(arrays["source_run"][i]),
                "source_sample_index": int(arrays["source_sample_index"][i]),
                "region": str(arrays["region"][i]),
                "sampling_mode": str(arrays["sampling_mode"][i]),
                "moving_channels": str(arrays["moving_channels"][i]),
                "body_sample_index": str(arrays["body_sample_index"][i]),
                "quality_weight": f"{float(arrays['quality_weight'][i]):.6f}",
                "detection_rate": f"{float(arrays['detection_rate'][i]):.6f}",
                "burst_blend_std_mean": f"{float(arrays['burst_blend_std_mean'][i]):.6f}",
                "burst_blend_std_max": f"{float(arrays['burst_blend_std_max'][i]):.6f}",
                "burst_landmark_mean_l2_std": f"{float(arrays['burst_landmark_mean_l2_std'][i]):.6f}",
                "burst_landmark_max_l2_std": f"{float(arrays['burst_landmark_max_l2_std'][i]):.6f}",
            }
            for j, channel_name in enumerate(channel_names):
                row[channel_name] = int(motor[i, j])
            writer.writerow(row)


def _prepare_region(region: str, sources: list[SourceRun], output_root: Path) -> dict[str, Any]:
    per_sample_chunks: dict[str, list[np.ndarray]] = {}
    static_arrays: dict[str, np.ndarray] = {}
    selected_quality: list[np.ndarray] = []
    source_run_chunks: list[np.ndarray] = []
    source_sample_index_chunks: list[np.ndarray] = []
    source_summaries: list[dict[str, Any]] = []
    diagnostics_to_copy: list[tuple[SourceRun, Path, str]] = []

    for source in sources:
        run_dir = RUNS_ROOT / source.run
        dataset_path = run_dir / "dataset.npz"
        if not dataset_path.exists():
            raise FileNotFoundError(dataset_path)
        data = _load_npz(dataset_path)
        n_rows = int(data["motor"].shape[0])
        run_name = run_dir.name
        quality, quality_dir = _load_quality(run_name, n_rows)
        train_mask, quality_weight = _aligned_quality_arrays(data, quality)

        sampling_mode = data["sampling_mode"].astype(str)
        mask = sampling_mode == source.primary_mode
        mask &= train_mask
        if source.min_quality_weight is not None:
            mask &= quality_weight >= source.min_quality_weight

        selected_indices = np.nonzero(mask)[0]
        if len(selected_indices) == 0:
            raise ValueError(f"{source.run} produced zero rows for region={region}")

        for key, value in data.items():
            if value.ndim >= 1 and value.shape[0] == n_rows:
                per_sample_chunks.setdefault(key, []).append(value[selected_indices])
            elif key not in static_arrays:
                static_arrays[key] = value

        selected_quality.append(quality_weight[selected_indices].astype(np.float32))
        source_run_chunks.append(np.array([run_name] * len(selected_indices)))
        source_sample_index_chunks.append(data["sample_index"][selected_indices].astype(np.int32))
        diagnostics_to_copy.append((source, run_dir, run_name))
        source_summaries.append(
            {
                "run": source.run,
                "run_name": run_name,
                "primary_mode": source.primary_mode,
                "raw_rows": n_rows,
                "selected_rows": int(len(selected_indices)),
                "min_quality_weight": source.min_quality_weight,
                "quality_source": None if quality_dir is None else str(quality_dir.relative_to(ROOT)),
                "note": source.note,
            }
        )

    arrays: dict[str, np.ndarray] = {}
    for key, chunks in per_sample_chunks.items():
        arrays[key] = _concat_arrays(chunks)
    for key, value in static_arrays.items():
        arrays[key] = value

    total = int(arrays["motor"].shape[0])
    arrays["source_sample_index"] = _concat_arrays(source_sample_index_chunks).astype(np.int32)
    arrays["source_run"] = _concat_arrays(source_run_chunks)
    arrays["quality_weight"] = _concat_arrays(selected_quality).astype(np.float32)
    arrays["train_mask"] = np.ones(total, dtype=bool)
    arrays["sample_index"] = np.arange(total, dtype=np.int32)

    region_dir = output_root / f"{region}_{total}"
    if region_dir.exists():
        shutil.rmtree(region_dir)
    region_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(region_dir / "dataset.npz", **arrays)
    _write_dataset_csv(region_dir / "dataset.csv", arrays)

    copied_diagnostics = []
    for source, run_dir, run_name in diagnostics_to_copy:
        copied_diagnostics.append(
            {
                "run_name": run_name,
                "diagnostics": _copy_diagnostics(region_dir, source, run_dir, run_name),
            }
        )

    manifest = {
        "region": region,
        "sample_count": total,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "filters": {
            "keep_primary_sampling_mode_only": True,
            "exclude_anchor_and_anchor_transition": True,
            "use_train_mask": True,
            "first_jaw_min_quality_weight": 0.9 if region == "jaw" else None,
        },
        "sources": source_summaries,
        "copied_diagnostics": copied_diagnostics,
    }
    (region_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def prepare(output_root: Path) -> dict[str, Any]:
    grouped: dict[str, list[SourceRun]] = {}
    for source in PRESET_NEW_HW_20260627:
        grouped.setdefault(source.region, []).append(source)

    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    region_manifests = []
    for region, sources in grouped.items():
        region_manifests.append(_prepare_region(region, sources, output_root))

    summary = {
        "name": output_root.name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Prepared new hardware dataset. First lower discarded; first jaw keeps quality_weight >= 0.9.",
        "regions": [
            {
                "region": item["region"],
                "sample_count": item["sample_count"],
                "folder": f"{item['region']}_{item['sample_count']}",
            }
            for item in region_manifests
        ],
        "discarded_runs": DISCARDED_RUNS,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_root / "README.md").write_text(
        "\n".join(
            [
                "# Prepared Dataset",
                "",
                "本目录为整理后的训练数据，不包含 raw run 的 samples 图片目录。",
                "",
                "- 第一次 lower run 已整体排除。",
                "- 第一次 jaw run 仅保留 `quality_weight >= 0.9` 的主体 scan 样本。",
                "- 所有导出数据均排除 anchor 和 anchor_transition，只保留对应任务的主体采样模式。",
                "- 每个任务目录下包含 `dataset.npz`、`dataset.csv`、`manifest.json` 和必要诊断文件。",
                "",
                "样本统计：",
                *[
                    f"- `{item['region']}_{item['sample_count']}`"
                    for item in region_manifests
                ],
                "",
            ]
        ),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dataset" / "robot_real_capture_trainset_new_hw_s15_neutral109_20260627",
    )
    args = parser.parse_args()
    summary = prepare(args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
