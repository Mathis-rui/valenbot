"""准备 MediaPipe blendshape -> Blender 渲染诊断包。

这个脚本在普通 Python 环境运行，不依赖 bpy。它会：

1. 从 dataset.npz 中抽取指定样本的 52 维 blendshape。
2. 重排为 Morpheus/render.blend 使用的 ARKit shape key 顺序。
3. 从 alignment_check 的 pair 图里截取当时采集的 original 图。
4. 生成 Blender 渲染命令；如果指定 --render 且 Blender 可用，则直接渲染。
5. 有渲染结果时拼接 original / Blender render / top blendshape；无渲染结果时生成待渲染预览。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps


MORPHEUS_BLENDSHAPE_ORDER = [
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
]


def str_list(arr: np.ndarray) -> list[str]:
    return [str(x) for x in arr.tolist()]


def resolve_run(run: str | Path) -> Path:
    p = Path(run)
    candidates = [
        p,
        Path("dataset/runs") / str(run),
        Path("dataset_capture/runs") / str(run),
    ]
    for candidate in candidates:
        if (candidate / "dataset.npz").exists():
            return candidate
    raise FileNotFoundError(f"找不到 run 的 dataset.npz：{run}")


def latest_alignment_dir(run_name: str) -> Path | None:
    roots = [Path("dataset/diagnostics"), Path("dataset_capture/diagnostics")]
    matches: list[Path] = []
    for root in roots:
        if root.exists():
            matches.extend(sorted(root.glob(f"alignment_{run_name}_*")))
    return matches[-1] if matches else None


def load_alignment(alignment_dir: Path | None) -> dict[str, Any] | None:
    if alignment_dir is None:
        return None
    summary_path = alignment_dir / "summary.json"
    if not summary_path.exists():
        return None
    return json.loads(summary_path.read_text(encoding="utf-8"))


def select_indices(
    data: np.lib.npyio.NpzFile,
    alignment: dict[str, Any] | None,
    count: int,
    seed: int,
) -> list[int]:
    if alignment and alignment.get("sample_indices"):
        return [int(x) for x in alignment["sample_indices"][:count]]

    sample_index = np.asarray(data["sample_index"], dtype=np.int32)
    sampling_mode = str_list(data["sampling_mode"]) if "sampling_mode" in data.files else [""] * len(sample_index)
    candidates = [int(i) for i, mode in zip(sample_index, sampling_mode) if mode != "anchor"]
    rng = np.random.default_rng(seed)
    if len(candidates) <= count:
        return candidates
    return sorted(int(x) for x in rng.choice(candidates, size=count, replace=False).tolist())


def sample_to_row(data: np.lib.npyio.NpzFile) -> dict[int, int]:
    return {int(v): i for i, v in enumerate(np.asarray(data["sample_index"], dtype=np.int32).tolist())}


def local_pair_path(alignment_dir: Path | None, sample_idx: int) -> Path | None:
    if alignment_dir is None:
        return None
    candidate = alignment_dir / "pairs" / f"sample_{sample_idx:05d}_pair.png"
    return candidate if candidate.exists() else None


def save_original_from_pair(pair_path: Path | None, output_path: Path) -> bool:
    if pair_path is None or not pair_path.exists():
        return False
    img = Image.open(pair_path).convert("RGB")
    width, height = img.size
    left = img.crop((0, 0, width // 2, height))
    left.save(output_path)
    return True


def top_blendshapes(row: np.ndarray, names: list[str], top_k: int) -> list[dict[str, float]]:
    pairs = sorted(zip(names, row.tolist()), key=lambda item: float(item[1]), reverse=True)
    return [{"name": name, "value": float(value)} for name, value in pairs[:top_k]]


def reorder_blendshape(blend: np.ndarray, names: list[str], strict: bool = False) -> tuple[np.ndarray, list[str]]:
    index = {name: i for i, name in enumerate(names)}
    missing = [name for name in MORPHEUS_BLENDSHAPE_ORDER if name not in index]
    if missing and strict:
        raise ValueError(f"dataset.npz 缺少这些 blendshape：{missing}")
    columns = []
    for name in MORPHEUS_BLENDSHAPE_ORDER:
        if name in index:
            columns.append(blend[:, index[name]])
        else:
            columns.append(np.zeros((len(blend),), dtype=np.float32))
    return np.stack(columns, axis=1).astype(np.float32), missing


def write_text_list(path: Path, items: list[str]) -> None:
    path.write_text("\n".join(items) + "\n", encoding="utf-8")


def default_font(size: int) -> ImageFont.ImageFont:
    for candidate in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def fit_image(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    out = Image.new("RGB", size, (245, 245, 245))
    img = img.convert("RGB")
    img.thumbnail(size, Image.Resampling.LANCZOS)
    x = (size[0] - img.width) // 2
    y = (size[1] - img.height) // 2
    out.paste(img, (x, y))
    return out


def enhance_render_for_sheet(img: Image.Image) -> Image.Image:
    """只增强 contact sheet 里的 Blender 渲染列，原始 render PNG 不改。"""

    img = img.convert("RGB")
    img = ImageOps.autocontrast(img, cutoff=0.25)
    img = ImageEnhance.Contrast(img).enhance(1.28)
    img = ImageEnhance.Sharpness(img).enhance(1.08)
    return img


def make_contact_sheet(output_dir: Path, rows: list[dict[str, Any]], rendered_dir: Path) -> Path:
    font = default_font(18)
    small_font = default_font(14)
    cell_w, cell_h = 360, 260
    text_w = 420
    header_h = 36
    row_h = cell_h + header_h
    sheet = Image.new("RGB", (cell_w * 2 + text_w, row_h * len(rows)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)

    for i, row in enumerate(rows):
        y0 = i * row_h
        draw.text((8, y0 + 8), f"{row['run_name']} sample {row['sample_index']:05d}", fill=(255, 255, 255), font=font)

        original_path = output_dir / "original" / f"sample_{row['sample_index']:05d}_original.png"
        if original_path.exists():
            original = fit_image(Image.open(original_path), (cell_w, cell_h))
        else:
            original = Image.new("RGB", (cell_w, cell_h), (70, 70, 70))
            ImageDraw.Draw(original).text((20, 20), "no original image", fill=(255, 255, 255), font=font)

        render_path = rendered_dir / f"render_{i:04d}.png"
        if render_path.exists():
            rendered = fit_image(enhance_render_for_sheet(Image.open(render_path)), (cell_w, cell_h))
        else:
            rendered = Image.new("RGB", (cell_w, cell_h), (55, 55, 55))
            ImageDraw.Draw(rendered).text((20, 20), "pending Blender render", fill=(255, 255, 255), font=font)

        sheet.paste(original, (0, y0 + header_h))
        sheet.paste(rendered, (cell_w, y0 + header_h))

        text_x = cell_w * 2 + 12
        text_y = y0 + header_h + 12
        draw.text((text_x, text_y), "top blendshape", fill=(255, 255, 255), font=font)
        for j, item in enumerate(row["top_blendshapes"]):
            draw.text(
                (text_x, text_y + 28 + j * 20),
                f"{item['name']}: {item['value']:.3f}",
                fill=(230, 230, 230),
                font=small_font,
            )

    path = output_dir / "blendshape_render_contact_sheet.png"
    sheet.save(path)
    return path


def write_blender_command(output_dir: Path, args: argparse.Namespace, npy_path: Path, rendered_dir: Path) -> list[str]:
    script_path = Path("dataset_capture/blender_render_arkit.py").resolve()
    blend_file = args.blend_file.resolve()
    blender_exe = args.blender_exe
    if blender_exe is None:
        blender_exe = shutil.which("blender")
    if blender_exe is None and args.morpheus_root:
        app_exe = args.morpheus_root / "blender" / "Blender.app" / "Contents" / "MacOS" / "Blender"
        if platform.system() == "Darwin" and app_exe.exists():
            blender_exe = str(app_exe.resolve())
        else:
            blender_exe = str((args.morpheus_root / "blender" / "blender").resolve())

    command = [
        blender_exe or "blender",
        "--background",
        str(blend_file),
        "--python",
        str(script_path),
        "--",
        "--input-npy",
        str(npy_path.resolve()),
        "--output-dir",
        str(rendered_dir.resolve()),
        "--engine",
        args.render_engine,
        "--samples",
        str(args.cycles_samples),
    ]
    shell_text = " ".join(f'"{part}"' if " " in part else part for part in command)
    (output_dir / "run_blender_render.sh").write_text("#!/usr/bin/env bash\nset -e\n" + shell_text + "\n", encoding="utf-8")
    (output_dir / "run_blender_render.txt").write_text(shell_text + "\n", encoding="utf-8")
    return command


def can_execute_blender(exe: str | None) -> tuple[bool, str]:
    if not exe:
        return False, "未找到 blender 可执行文件"
    path = Path(exe)
    if not path.exists() and shutil.which(exe) is None:
        return False, f"blender 不存在：{exe}"
    if platform.system() == "Darwin" and path.exists():
        try:
            head = path.read_bytes()[:4]
        except OSError:
            head = b""
        if head == b"\x7fELF":
            return False, "当前 blender 是 Linux ELF，不能在 macOS 直接运行"
    return True, "ok"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="准备 MediaPipe blendshape 的 Blender 渲染诊断包")
    parser.add_argument("--run", required=True, help="run 名称或路径")
    parser.add_argument("--alignment-dir", type=Path, help="alignment_check 输出目录；省略时自动找最新匹配目录")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, help="诊断输出目录")
    parser.add_argument("--morpheus-root", type=Path, default=Path("Morpheus-Software"))
    parser.add_argument("--blend-file", type=Path, default=Path("Morpheus-Software/render.blend"))
    parser.add_argument("--blender-exe", help="Blender 可执行文件；macOS 可填 /Applications/Blender.app/Contents/MacOS/Blender")
    parser.add_argument(
        "--render-engine",
        choices=["cycles_cpu", "workbench"],
        default="cycles_cpu",
        help="Blender 渲染后端；macOS 推荐默认 cycles_cpu",
    )
    parser.add_argument("--cycles-samples", type=int, default=32, help="cycles_cpu 渲染采样数")
    parser.add_argument("--render", action="store_true", help="如果 Blender 可运行，直接执行渲染")
    parser.add_argument("--strict-blendshape-names", action="store_true", help="blendshape 名称缺失时直接报错；默认缺失项补 0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = resolve_run(args.run)
    run_name = run_dir.name
    alignment_dir = args.alignment_dir or latest_alignment_dir(run_name)
    alignment = load_alignment(alignment_dir)
    output_dir = args.output_dir or (Path("dataset/diagnostics") / f"blendshape_render_probe_{run_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    original_dir = output_dir / "original"
    rendered_dir = output_dir / "rendered"
    original_dir.mkdir(exist_ok=True)
    rendered_dir.mkdir(exist_ok=True)

    data = np.load(run_dir / "dataset.npz", allow_pickle=True)
    names = str_list(data["blendshape_names"])
    blend = np.asarray(data["blendshape"], dtype=np.float32)
    row_by_sample = sample_to_row(data)
    sample_indices = select_indices(data, alignment, args.count, args.seed)

    rows: list[dict[str, Any]] = []
    selected_blend: list[np.ndarray] = []
    for order, sample_idx in enumerate(sample_indices):
        if sample_idx not in row_by_sample:
            raise ValueError(f"sample_index {sample_idx} 不在 {run_dir / 'dataset.npz'} 中")
        row_idx = row_by_sample[sample_idx]
        selected_blend.append(blend[row_idx])
        pair_path = local_pair_path(alignment_dir, sample_idx)
        original_path = original_dir / f"sample_{sample_idx:05d}_original.png"
        original_available = save_original_from_pair(pair_path, original_path)
        rows.append(
            {
                "order": order,
                "run_name": run_name,
                "sample_index": int(sample_idx),
                "row_index": int(row_idx),
                "pair_path": str(pair_path) if pair_path else None,
                "original_path": str(original_path) if original_available else None,
                "top_blendshapes": top_blendshapes(blend[row_idx], names, args.top_k),
            }
        )

    selected = np.stack(selected_blend, axis=0)
    selected_morpheus, missing_for_morpheus = reorder_blendshape(
        selected,
        names,
        strict=args.strict_blendshape_names,
    )
    npy_path = output_dir / "blendshape_morpheus.npy"
    np.save(npy_path, selected_morpheus)
    np.save(output_dir / "blendshape_dataset_order.npy", selected)
    write_text_list(output_dir / "blendshape_names_dataset_order.txt", names)
    write_text_list(output_dir / "blendshape_names_morpheus_order.txt", MORPHEUS_BLENDSHAPE_ORDER)
    (output_dir / "blendshape_name_mapping.json").write_text(
        json.dumps(
            {
                "dataset_names": names,
                "morpheus_order": MORPHEUS_BLENDSHAPE_ORDER,
                "missing_in_dataset_filled_zero": missing_for_morpheus,
                "extra_in_dataset_not_rendered": [name for name in names if name not in MORPHEUS_BLENDSHAPE_ORDER],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "selection.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    with (output_dir / "selection.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["order", "run_name", "sample_index", "row_index", "original_path", "pair_path", "top_blendshapes"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "top_blendshapes": json.dumps(row["top_blendshapes"], ensure_ascii=False)})

    command = write_blender_command(output_dir, args, npy_path, rendered_dir)
    render_status = {"attempted": False, "ok": False, "reason": "", "command": command}

    if args.render:
        ok, reason = can_execute_blender(command[0])
        render_status.update({"attempted": True, "reason": reason})
        log_path = output_dir / "blender_render.log"
        render_status["log_path"] = str(log_path)
        if ok:
            try:
                result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                log_path.write_text(result.stdout, encoding="utf-8")
                render_status.update({"ok": True, "reason": "渲染完成"})
            except subprocess.CalledProcessError as exc:
                log_path.write_text(exc.stdout or "", encoding="utf-8")
                render_status.update({"ok": False, "reason": repr(exc)})
            except Exception as exc:  # noqa: BLE001
                render_status.update({"ok": False, "reason": repr(exc)})

    contact_sheet = make_contact_sheet(output_dir, rows, rendered_dir)
    render_status["contact_sheet"] = str(contact_sheet)
    (output_dir / "render_status.json").write_text(json.dumps(render_status, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"输出目录: {output_dir}")
    print(f"Blender 输入: {npy_path}")
    print(f"对照图: {contact_sheet}")
    if not render_status["ok"]:
        print(f"尚未完成 Blender 渲染: {render_status['reason'] or '未请求 --render'}")
        print(f"渲染命令已写入: {output_dir / 'run_blender_render.txt'}")


if __name__ == "__main__":
    main()
