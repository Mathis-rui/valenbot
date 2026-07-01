"""Blender 内部脚本：把 ARKit 52 blendshape 数组渲染成图片。

用法示例：

blender --background Morpheus-Software/render.blend \
  --python dataset_capture/blender_render_arkit.py -- \
  --input-npy dataset/diagnostics/blendshape_render_probe_x/blendshape_morpheus.npy \
  --output-dir dataset/diagnostics/blendshape_render_probe_x/rendered

默认使用 CPU/Cycles 低采样渲染。当前 macOS 环境下 Workbench 后台渲染容易 abort，
所以 Workbench 只保留为显式调试选项。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

import bpy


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


def _argv_after_double_dash() -> list[str]:
    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1 :]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blender ARKit blendshape 渲染脚本")
    parser.add_argument("--input-npy", required=True, type=Path, help="Morpheus 顺序的 (N, 52) blendshape .npy")
    parser.add_argument("--output-dir", required=True, type=Path, help="渲染图片输出目录")
    parser.add_argument("--object-name", default="face", help="带 ARKit shape keys 的 mesh object 名称")
    parser.add_argument("--camera-name", default="Camera", help="相机 object 名称")
    parser.add_argument("--resolution-x", type=int, default=512)
    parser.add_argument("--resolution-y", type=int, default=768)
    parser.add_argument("--camera-scale", type=float, default=2.0)
    parser.add_argument("--prefix", default="render")
    parser.add_argument("--engine", choices=["cycles_cpu", "workbench"], default="cycles_cpu")
    parser.add_argument("--samples", type=int, default=32, help="cycles_cpu 渲染采样数")
    return parser.parse_args(_argv_after_double_dash())


def configure_scene(args: argparse.Namespace, obj: bpy.types.Object) -> None:
    scene = bpy.context.scene
    if args.engine == "workbench":
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "MATCAP"
        scene.display.render_aa = "FXAA"
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = max(1, int(args.samples))
        if hasattr(scene.cycles, "use_denoising"):
            scene.cycles.use_denoising = True

    scene.render.resolution_x = args.resolution_x
    scene.render.resolution_y = args.resolution_y
    scene.render.fps = 30
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.exposure = -1.15
    scene.view_settings.gamma = 1.0

    cam = bpy.data.objects.get(args.camera_name)
    if cam is not None:
        cam.scale = [args.camera_scale, args.camera_scale, args.camera_scale]
        scene.camera = cam

    if args.engine == "cycles_cpu":
        configure_diagnostic_look(obj)


def make_material(name: str, color: tuple[float, float, float, float], roughness: float = 0.8) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.use_nodes = True
    bsdf = next((node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = roughness
        if "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.2
    return mat


def configure_diagnostic_look(obj: bpy.types.Object) -> None:
    """给诊断渲染加固定灰模材质和侧光，便于看清眼睑/嘴形轮廓。"""

    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("diagnostic_world")
    scene.world.color = (0.22, 0.22, 0.22)

    face_mat = make_material("diagnostic_face_clay", (0.24, 0.24, 0.235, 1.0))
    obj.data.materials.clear()
    obj.data.materials.append(face_mat)

    backdrop = bpy.data.objects.get("Cube")
    if backdrop is not None and hasattr(backdrop.data, "materials"):
        back_mat = make_material("diagnostic_backdrop_gray", (0.56, 0.56, 0.54, 1.0), roughness=1.0)
        backdrop.data.materials.clear()
        backdrop.data.materials.append(back_mat)

    light = bpy.data.objects.get("diagnostic_key_light")
    if light is None:
        light_data = bpy.data.lights.new("diagnostic_key_light", type="AREA")
        light = bpy.data.objects.new("diagnostic_key_light", light_data)
        bpy.context.collection.objects.link(light)
    light.location = (-0.18, -0.42, 0.62)
    light.rotation_euler = (1.05, -0.20, -0.08)
    light.data.energy = 72
    light.data.size = 0.75

    fill = bpy.data.objects.get("diagnostic_fill_light")
    if fill is None:
        fill_data = bpy.data.lights.new("diagnostic_fill_light", type="AREA")
        fill = bpy.data.objects.new("diagnostic_fill_light", fill_data)
        bpy.context.collection.objects.link(fill)
    fill.location = (0.36, -0.50, 0.30)
    fill.rotation_euler = (1.25, 0.25, 0.10)
    fill.data.energy = 9
    fill.data.size = 1.0


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bs = np.load(args.input_npy).astype(np.float32)
    if bs.ndim != 2 or bs.shape[1] != 52:
        raise ValueError(f"--input-npy 必须是 (N, 52)，实际是 {bs.shape}")

    obj = bpy.data.objects.get(args.object_name)
    if obj is None or obj.data.shape_keys is None:
        raise ValueError(f"找不到带 shape keys 的对象：{args.object_name}")

    keys = obj.data.shape_keys.key_blocks
    missing = [name for name in MORPHEUS_BLENDSHAPE_ORDER if name not in keys]
    if missing:
        raise ValueError(f"Blender 文件缺少这些 ARKit shape keys：{missing}")

    configure_scene(args, obj)

    for i, row in enumerate(bs):
        for name, value in zip(MORPHEUS_BLENDSHAPE_ORDER, row):
            keys[name].value = float(value)
        bpy.context.scene.render.filepath = str(args.output_dir / f"{args.prefix}_{i:04d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
