#!/usr/bin/env python3
"""顺序执行一组采集任务，并汇总质量日志。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .config import CHANNEL_NAMES, DIAGNOSTICS_ROOT, OUTPUT_ROOT
    from .storage import write_json
except ImportError:  # 兼容 python dataset_capture/campaign_collect.py 直接运行
    from config import CHANNEL_NAMES, DIAGNOSTICS_ROOT, OUTPUT_ROOT
    from storage import write_json


@dataclass(frozen=True)
class CampaignTask:
    label: str
    region: str
    samples: int
    sampling_mode: str = "random"
    local_scan_span: int | None = None
    max_step_delta: int | None = None
    stabilize_wait: float | None = None
    extreme_sample_probability: float | None = None
    include_edge_extremes: bool = False


DEFAULT_TASKS = [
    CampaignTask("baseline_scan_800", "baseline_scan", 800, "local_scan"),
    CampaignTask("mouth_no_jaw_600", "mouth_no_jaw", 600, "scan"),
    CampaignTask("jaw_600", "jaw", 600, "scan"),
    CampaignTask("lower_1000", "lower", 1000, "random"),
    CampaignTask("brows_600", "brows", 600, "scan"),
    CampaignTask("eyelids_600", "eyelids", 600, "random"),
    CampaignTask("eyeballs_600", "eyeballs", 600, "random"),
    CampaignTask("upper_600", "upper", 600, "random"),
]

JAW_LOWER_UPPER_TASKS = [
    CampaignTask("jaw_300", "jaw", 300, "scan"),
    CampaignTask("lower_1000", "lower", 1000, "random"),
    CampaignTask("brows_600", "brows", 600, "scan"),
    CampaignTask("eyelids_600", "eyelids", 600, "random"),
    CampaignTask("eyeballs_600", "eyeballs", 600, "random"),
    CampaignTask("upper_600", "upper", 600, "random"),
]

AUDIO_MOUTH_FOCUS_TASKS = [
    CampaignTask("baseline_scan_800", "baseline_scan", 800, "local_scan"),
    CampaignTask("mouth_no_jaw_800", "mouth_no_jaw", 800, "scan"),
    CampaignTask("jaw_500", "jaw", 500, "scan"),
    CampaignTask("lower_1000", "lower", 1000, "random"),
    CampaignTask("mouth_no_jaw_edge_500", "mouth_no_jaw", 500, "edge_scan", max_step_delta=6),
    CampaignTask("jaw_edge_250", "jaw", 250, "edge_scan", max_step_delta=6),
    CampaignTask("lower_edge_500", "lower", 500, "edge_scan", max_step_delta=6),
]

TASK_PRESETS = {
    "new_hardware_full_v1": DEFAULT_TASKS,
    "jaw_lower_upper_v1": JAW_LOWER_UPPER_TASKS,
    "audio_mouth_focus_v2": AUDIO_MOUTH_FOCUS_TASKS,
}


def _load_numpy():
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise RuntimeError("当前环境缺少 numpy，无法汇总采集结果。") from exc
    return np


def _run_command(command: list[str], cwd: Path, log_path: Path) -> None:
    stdout_encoding = sys.stdout.encoding or "utf-8"

    def safe_echo(text: str) -> None:
        safe_text = text.encode(stdout_encoding, errors="replace").decode(
            stdout_encoding,
            errors="replace",
        )
        print(safe_text, end="")

    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n```text\n")
        log.write("$ " + " ".join(command) + "\n")
        log.flush()

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="backslashreplace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            safe_echo(line)
            log.write(line)
            log.flush()
        return_code = process.wait()
        log.write(f"\n[returncode] {return_code}\n")
        log.write("```\n")

    if return_code != 0:
        raise RuntimeError(f"命令失败，returncode={return_code}: {' '.join(command)}")


def _find_run_dir(run_name: str, output_root: Path) -> Path:
    direct = output_root / run_name
    if direct.exists():
        return direct
    candidates = sorted(
        output_root.glob(f"{run_name}*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"找不到 run 目录: {run_name}")
    return candidates[0]


def _latest_alignment_dir(run_name: str, after_ts: float) -> Path:
    candidates = [
        path for path in DIAGNOSTICS_ROOT.glob(f"alignment_{run_name}_*")
        if path.is_dir() and path.stat().st_mtime >= after_ts
    ]
    if not candidates:
        candidates = [
            path for path in DIAGNOSTICS_ROOT.glob(f"alignment_{run_name}_*")
            if path.is_dir()
        ]
    if not candidates:
        raise FileNotFoundError(f"找不到 alignment 诊断目录: {run_name}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _summarize_run(run_dir: Path) -> dict[str, Any]:
    np = _load_numpy()
    data = np.load(run_dir / "dataset.npz", allow_pickle=True)
    commands = _read_csv_rows(run_dir / "commands.csv")
    failures = _read_csv_rows(run_dir / "failures.csv")
    body_commands = [
        row for row in commands
        if row["sampling_mode"] not in {"anchor", "anchor_transition"}
    ]
    anchors = [row for row in commands if row["sampling_mode"] == "anchor"]
    anchor_transitions = [
        row for row in commands if row["sampling_mode"] == "anchor_transition"
    ]
    failure_rows = [row for row in failures if row.get("reason")]

    body_ranges: dict[str, list[int]] = {}
    for channel in CHANNEL_NAMES:
        values = [int(row[channel]) for row in body_commands]
        body_ranges[channel] = [min(values), max(values)] if values else []

    moved_channels = sorted(
        {
            channel
            for row in body_commands
            for channel in row.get("moving_channels", "").split("|")
            if channel
        },
        key=lambda name: int(name[1:]),
    )
    fixed_channels = [
        channel for channel, value_range in body_ranges.items()
        if value_range and value_range[0] == value_range[1]
    ]

    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    quality_report = metadata.get("quality_report", {})
    quality_npz_path = (
        quality_report.get("training_filter", {}).get("npz_path")
        if isinstance(quality_report, dict)
        else None
    )
    sample_quality: dict[str, Any] = {}
    if quality_npz_path and Path(quality_npz_path).exists():
        quality_data = np.load(quality_npz_path, allow_pickle=True)
        if "quality_weight" in quality_data.files:
            quality_weight = quality_data["quality_weight"].astype(float)
            sample_quality = {
                "quality_weight_min": float(quality_weight.min()),
                "quality_weight_mean": float(quality_weight.mean()),
                "quality_weight_max": float(quality_weight.max()),
                "zero_weight_count": int((quality_weight <= 0).sum()),
                "downweighted_count": int(((quality_weight > 0) & (quality_weight < 1)).sum()),
            }
        if "burst_weight" in quality_data.files:
            burst_weight = quality_data["burst_weight"].astype(float)
            sample_quality.update(
                {
                    "burst_weight_min": float(burst_weight.min()),
                    "burst_weight_mean": float(burst_weight.mean()),
                    "burst_weight_max": float(burst_weight.max()),
                }
            )
    moving_count_distribution: dict[str, int] = {}
    moving_frequency = {channel: 0 for channel in CHANNEL_NAMES}
    for row in body_commands:
        moving = [channel for channel in row.get("moving_channels", "").split("|") if channel]
        moving_count_distribution[str(len(moving))] = (
            moving_count_distribution.get(str(len(moving)), 0) + 1
        )
        for channel in moving:
            moving_frequency[channel] += 1

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "status": metadata.get("status"),
        "dataset_shape": {
            "motor": list(data["motor"].shape),
            "blendshape": list(data["blendshape"].shape),
            "landmarks": list(data["landmarks"].shape),
        },
        "commands": len(commands),
        "body_commands": len(body_commands),
        "anchors": len(anchors),
        "anchor_transitions": len(anchor_transitions),
        "failures": len(failure_rows),
        "detection_min": float(data["detection_rate"].min()),
        "detection_mean": float(data["detection_rate"].mean()),
        "burst_stability": {
            "blend_std_mean_max": float(data["burst_blend_std_mean"].max())
            if "burst_blend_std_mean" in data.files
            else None,
            "blend_std_mean_mean": float(data["burst_blend_std_mean"].mean())
            if "burst_blend_std_mean" in data.files
            else None,
            "landmark_mean_l2_std_max": float(data["burst_landmark_mean_l2_std"].max())
            if "burst_landmark_mean_l2_std" in data.files
            else None,
            "landmark_mean_l2_std_mean": float(data["burst_landmark_mean_l2_std"].mean())
            if "burst_landmark_mean_l2_std" in data.files
            else None,
        },
        "inserted_transition_commands": metadata.get("inserted_transition_commands"),
        "moving_count_distribution": moving_count_distribution,
        "moving_channel_frequency": {
            channel: count for channel, count in moving_frequency.items() if count
        },
        "moved_channels": moved_channels,
        "fixed_channels": fixed_channels,
        "body_ranges": body_ranges,
        "eyelid_open_extreme": {
            "S9_high_side_max": body_ranges.get("S9", ["", ""])[1],
            "S10_low_side_min": body_ranges.get("S10", ["", ""])[0],
        },
        "quality_report": quality_report,
        "sample_quality": sample_quality,
    }


def _append_task_summary(log_path: Path, summary: dict[str, Any], alignment_dir: Path) -> None:
    quality = summary.get("quality_report", {}).get("quality", {})
    training_filter = summary.get("quality_report", {}).get("training_filter", {})
    burst = summary.get("burst_stability", {})
    sample_quality = summary.get("sample_quality", {})
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n### {summary['run_name']}\n\n")
        log.write(f"- 状态: `{summary['status']}`\n")
        log.write(
            f"- 样本: 主体 `{summary['body_commands']}`，"
            f"anchor_transition `{summary.get('anchor_transitions', 0)}`，"
            f"anchor `{summary['anchors']}`，"
            f"总计 `{summary['commands']}`\n"
        )
        log.write(
            f"- 维度: motor `{summary['dataset_shape']['motor']}`，"
            f"blendshape `{summary['dataset_shape']['blendshape']}`，"
            f"landmarks `{summary['dataset_shape']['landmarks']}`\n"
        )
        log.write(
            f"- 失败: `{summary['failures']}`，检测率 min/mean: "
            f"`{summary['detection_min']:.4f}` / `{summary['detection_mean']:.4f}`\n"
        )
        log.write(
            f"- Burst 稳定性: blend_std_mean mean/max "
            f"`{burst.get('blend_std_mean_mean')}` / `{burst.get('blend_std_mean_max')}`，"
            f"landmark_mean_l2_std mean/max "
            f"`{burst.get('landmark_mean_l2_std_mean')}` / `{burst.get('landmark_mean_l2_std_max')}`\n"
        )
        log.write(f"- 单/双通道分布: `{summary['moving_count_distribution']}`\n")
        log.write(f"- 未采集/固定通道: `{', '.join(summary['fixed_channels'])}`\n")
        log.write(
            "- 眼皮睁眼侧范围: "
            f"S9 高侧最大 `{summary['eyelid_open_extreme']['S9_high_side_max']}`，"
            f"S10 低侧最小 `{summary['eyelid_open_extreme']['S10_low_side_min']}`\n"
        )
        log.write(
            f"- Anchor 质量: `{quality.get('status')}`，"
            f"max_blend_mean_abs `{quality.get('max_blend_mean_abs')}`，"
            f"max_landmark_mean_l2 `{quality.get('max_landmark_mean_l2')}`，"
            f"min_detection_rate `{quality.get('min_detection_rate')}`\n"
        )
        log.write(
            f"- 训练过滤: trainable `{training_filter.get('trainable_samples')}`，"
            f"excluded `{training_filter.get('excluded_samples')}`，"
            f"warn_weighted `{training_filter.get('warn_weighted_samples')}`\n"
        )
        log.write(
            f"- 样本权重: min/mean/max `{sample_quality.get('quality_weight_min')}` / "
            f"`{sample_quality.get('quality_weight_mean')}` / "
            f"`{sample_quality.get('quality_weight_max')}`，"
            f"downweighted `{sample_quality.get('downweighted_count')}`，"
            f"zero `{sample_quality.get('zero_weight_count')}`\n"
        )
        log.write(f"- 对齐抽检目录: `{alignment_dir}`\n")
        log.write(f"- 对齐 contact sheet: `{alignment_dir / 'alignment_contact_sheet.png'}`\n")


def _build_collect_command(
    args: argparse.Namespace,
    task: CampaignTask,
    run_name: str,
    output_root: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).with_name("collect.py")),
        "--serial",
        "--port",
        args.port,
        "--allow-uncalibrated",
        "--region",
        task.region,
        "--sampling-mode",
        task.sampling_mode,
        "--samples",
        str(task.samples),
        "--burst-frames",
        str(args.burst_frames),
        "--camera-id",
        str(args.camera_id),
        "--camera-backend",
        args.camera_backend,
        "--confidence",
        str(args.confidence),
        "--save-sample-every",
        str(args.save_sample_every),
        "--name",
        run_name,
        "--output-root",
        str(output_root),
    ]
    max_step_delta = task.max_step_delta if task.max_step_delta is not None else args.max_step_delta
    stabilize_wait = task.stabilize_wait if task.stabilize_wait is not None else args.stabilize_wait
    extreme_probability = (
        task.extreme_sample_probability
        if task.extreme_sample_probability is not None
        else args.extreme_sample_probability
    )
    command.extend(["--max-step-delta", str(max_step_delta)])
    command.extend(["--stabilize-wait", str(stabilize_wait)])
    command.extend(["--extreme-sample-probability", str(extreme_probability)])
    if task.include_edge_extremes:
        command.append("--include-edge-extremes")
    if args.rest_every_samples != 300:
        command.extend(["--rest-every-samples", str(args.rest_every_samples)])
    if args.rest_seconds != 180:
        command.extend(["--rest-seconds", str(args.rest_seconds)])
    if task.local_scan_span is not None:
        command.extend(["--local-scan-span", str(task.local_scan_span)])
    elif task.sampling_mode in {"local_scan", "local_random"} and args.local_scan_span:
        command.extend(["--local-scan-span", str(args.local_scan_span)])
    return command


def _build_alignment_command(args: argparse.Namespace, run_name: str) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).with_name("alignment_check.py")),
        "--run",
        run_name,
        "--port",
        args.port,
        "--count",
        str(args.alignment_count),
        "--camera-id",
        str(args.camera_id),
        "--camera-backend",
        args.camera_backend,
    ]


def run_campaign(args: argparse.Namespace) -> Path:
    project_root = Path(__file__).resolve().parents[1]
    campaign_name = args.campaign_name or f"campaign_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    campaign_dir = DIAGNOSTICS_ROOT / campaign_name
    campaign_runs_root = args.run_output_root or (OUTPUT_ROOT / campaign_name)
    campaign_dir.mkdir(parents=True, exist_ok=True)
    campaign_runs_root.mkdir(parents=True, exist_ok=True)
    log_path = campaign_dir / "campaign_log.md"
    summary_path = campaign_dir / "campaign_summary.json"

    summaries: list[dict[str, Any]] = []
    log_path.write_text(
        f"# {campaign_name}\n\n"
        f"- started_at: `{datetime.now().isoformat(timespec='seconds')}`\n"
        f"- port: `{args.port}`\n"
        f"- camera: `{args.camera_id}` / `{args.camera_backend}`\n"
        f"- confidence: `{args.confidence}`\n"
        f"- preset: `{args.preset}`\n"
        f"- alignment_count: `{args.alignment_count}`\n"
        f"- run_output_root: `{campaign_runs_root}`\n\n",
        encoding="utf-8",
    )

    tasks = TASK_PRESETS[args.preset]
    for task_index, task in enumerate(tasks, start=1):
        run_name = f"{campaign_name}_{task_index:02d}_{task.label}"
        with log_path.open("a", encoding="utf-8") as log:
            log.write(
                f"\n## Task {task_index}: {task.label}\n\n"
                f"- region: `{task.region}`\n"
                f"- sampling_mode: `{task.sampling_mode}`\n"
                f"- samples: `{task.samples}`\n"
                f"- run_name: `{run_name}`\n"
            )

        _run_command(
            _build_collect_command(args, task, run_name, campaign_runs_root),
            project_root,
            log_path,
        )
        run_dir = _find_run_dir(run_name, campaign_runs_root)
        actual_run_name = run_dir.name

        alignment_started_at = time.time()
        _run_command(_build_alignment_command(args, str(run_dir)), project_root, log_path)
        alignment_dir = _latest_alignment_dir(actual_run_name, alignment_started_at)

        task_summary = _summarize_run(run_dir)
        task_summary["alignment_dir"] = str(alignment_dir)
        task_summary["alignment_contact_sheet"] = str(alignment_dir / "alignment_contact_sheet.png")
        summaries.append(task_summary)
        _append_task_summary(log_path, task_summary, alignment_dir)
        write_json(
            summary_path,
            {
                "campaign_name": campaign_name,
                "preset": args.preset,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "summaries": summaries,
            },
        )

    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n# Completed\n\n- finished_at: `{datetime.now().isoformat(timespec='seconds')}`\n")
        log.write(f"- summary_json: `{summary_path}`\n")

    return campaign_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="顺序执行新硬件分区采集任务，并生成 campaign 日志。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--campaign-name", default="", help="campaign 日志目录名")
    parser.add_argument(
        "--preset",
        choices=sorted(TASK_PRESETS),
        default="new_hardware_full_v1",
        help="采集任务预设",
    )
    parser.add_argument("--port", default="COM5", help="串口端口")
    parser.add_argument("--camera-id", type=int, default=0, help="OpenCV camera id")
    parser.add_argument("--camera-backend", default="dshow", choices=["auto", "dshow", "msmf"], help="OpenCV 相机后端")
    parser.add_argument("--confidence", type=float, default=0.85, help="MediaPipe 置信度")
    parser.add_argument("--burst-frames", type=int, default=5, help="每个姿态采集帧数")
    parser.add_argument("--save-sample-every", type=int, default=1, help="每隔多少个姿态保存抽检图")
    parser.add_argument("--alignment-count", type=int, default=10, help="每个 run 对齐抽检数量")
    parser.add_argument("--rest-every-samples", type=int, default=300, help="采集脚本每多少条命令休息")
    parser.add_argument("--rest-seconds", type=float, default=180, help="采集脚本每次休息秒数")
    parser.add_argument("--local-scan-span", type=int, default=0, help="局部采样总窗口宽度；0 表示按通道默认窗口")
    parser.add_argument("--local-scan-radius", dest="local_scan_span", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--max-step-delta", type=int, default=10, help="采集时单次转场最大步长")
    parser.add_argument("--stabilize-wait", type=float, default=1.2, help="每个姿态发送后等待稳定秒数")
    parser.add_argument("--extreme-sample-probability", type=float, default=0.08, help="边界敏感通道使用完整极限侧范围的概率")
    parser.add_argument("--run-output-root", type=Path, default=None, help="run 输出根目录；默认 runs/<campaign-name>")
    return parser


def main() -> int:
    parser = _build_arg_parser()
    args = parser.parse_args()
    try:
        campaign_dir = run_campaign(args)
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    print(f"campaign 完成: {campaign_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
