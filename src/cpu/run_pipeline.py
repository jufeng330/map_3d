#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


STEP_COMMANDS = {
    1: ("COLMAP重建", ["bash", "01_colman_v2.sh"]),
    2: ("3DGS训练", [sys.executable, "02_train_gsplat_v3.py"]),
    3: ("YOLO检测", ["bash", "03_rec_building_yolo.sh"]),
    4: ("SAM分割", [sys.executable, "04_rec_building_segmentation.py"]),
    5: ("矢量生成", [sys.executable, "05_generate_vectors.py"]),
    6: ("高斯实例分组", [sys.executable, "06_gaussian_grouping_v2.py"]),
    7: ("Mesh提取", [sys.executable, "07_extract_mesh.py"]),
}


STEP_REQUIREMENTS = {
    1: [],
    2: [
        ("COLMAP cameras.bin", lambda env: Path(env["COLMAP_SPARSE_DIR"]) / "cameras.bin", 1),
        ("COLMAP images.bin", lambda env: Path(env["COLMAP_SPARSE_DIR"]) / "images.bin", 1),
        ("COLMAP points3D.bin", lambda env: Path(env["COLMAP_SPARSE_DIR"]) / "points3D.bin", 1),
    ],
    3: [
        ("YOLO 模型文件", lambda env: Path(env["YOLO_MODEL_PATH"]), 0),
    ],
    4: [
        ("YOLO 标签目录", lambda env: Path(env["DETECTION_LABELS_DIR"]), 3),
    ],
    5: [
        ("分割输出目录", lambda env: Path(env["SEGMENTATION_DIR"]), 4),
    ],
    6: [
        ("3DGS 点云目录", lambda env: Path(env["OUTPUT_DIR"]) / "3dgs", 2),
        ("COLMAP sparse目录", lambda env: Path(env["COLMAP_SPARSE_DIR"]), 1),
        ("分割输出目录", lambda env: Path(env["SEGMENTATION_DIR"]), 4),
    ],
    7: [
        ("3DGS 点云目录", lambda env: Path(env["OUTPUT_DIR"]) / "3dgs", 2),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一执行 CPU 3D 地图处理流水线")
    parser.add_argument("--image-dir", required=True, help="输入图片目录")
    parser.add_argument(
        "--project-dir",
        help="运行输出目录根路径，默认使用 <image-dir>/../uav3d_cpu_project",
    )
    parser.add_argument("--start-step", type=int, default=1, help="起始步骤，范围 1-7")
    parser.add_argument("--end-step", type=int, default=7, help="结束步骤，范围 1-7")
    parser.add_argument(
        "--yolo-model-path",
        help="YOLO 模型文件路径，默认使用当前目录下的 yolov8x.pt",
    )
    return parser.parse_args()


def build_env(args: argparse.Namespace, script_dir: Path) -> dict[str, str]:
    image_dir = Path(args.image_dir).expanduser().resolve()
    if not image_dir.exists():
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")
    if not image_dir.is_dir():
        raise NotADirectoryError(f"图片目录不是文件夹: {image_dir}")

    project_dir = (
        Path(args.project_dir).expanduser().resolve()
        if args.project_dir
        else (image_dir.parent / "uav3d_cpu_project").resolve()
    )
    output_dir = project_dir / "output"
    colmap_dir = project_dir / "colmap"
    detection_dir = output_dir / "detection"
    segmentation_dir = output_dir / "segmentation"
    vector_dir = output_dir / "vectors"
    grouping_dir = output_dir / "grouping"
    mesh_dir = output_dir / "mesh"
    yolo_run_name = "predict"
    model_path = (
        Path(args.yolo_model_path).expanduser().resolve()
        if args.yolo_model_path
        else (script_dir / "yolov8x.pt").resolve()
    )

    project_dir.mkdir(parents=True, exist_ok=True)
    colmap_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    detection_dir.mkdir(parents=True, exist_ok=True)
    segmentation_dir.mkdir(parents=True, exist_ok=True)
    vector_dir.mkdir(parents=True, exist_ok=True)
    grouping_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "PIPELINE_SCRIPT_DIR": str(script_dir),
            "PROJECT_DIR": str(project_dir),
            "IMAGE_DIR": str(image_dir),
            "COLMAP_DIR": str(colmap_dir),
            "COLMAP_SPARSE_DIR": str(colmap_dir / "sparse" / "0"),
            "OUTPUT_DIR": str(output_dir),
            "DETECTION_DIR": str(detection_dir),
            "YOLO_RUN_NAME": yolo_run_name,
            "DETECTION_LABELS_DIR": str(detection_dir / yolo_run_name / "labels"),
            "SEGMENTATION_DIR": str(segmentation_dir),
            "VECTOR_DIR": str(vector_dir),
            "GROUPING_DIR": str(grouping_dir),
            "MESH_DIR": str(mesh_dir),
            "YOLO_MODEL_PATH": str(model_path),
        }
    )
    return env


def validate_step_range(start_step: int, end_step: int) -> None:
    if start_step not in STEP_COMMANDS:
        raise ValueError("start-step 必须在 1 到 7 之间")
    if end_step not in STEP_COMMANDS:
        raise ValueError("end-step 必须在 1 到 7 之间")
    if start_step > end_step:
        raise ValueError("start-step 不能大于 end-step")


def _path_has_content(path: Path) -> bool:
    if path.is_file():
        return True
    if not path.is_dir():
        return False
    return any(path.iterdir())


def preflight_step_dependencies(start_step: int, end_step: int, env: dict[str, str]) -> None:
    missing: list[str] = []
    for step in range(start_step, end_step + 1):
        for description, resolver, producer_step in STEP_REQUIREMENTS[step]:
            if producer_step >= start_step and producer_step < step:
                continue

            required_path = resolver(env)
            if not _path_has_content(required_path):
                missing.append(f"- Step {step} 缺少 {description}: {required_path}")

    if missing:
        joined = "\n".join(dict.fromkeys(missing))
        raise FileNotFoundError(
            "所选步骤范围缺少前置产物，请先运行更早步骤或确认 project-dir 下已有结果：\n"
            f"{joined}"
        )


def main() -> int:
    args = parse_args()
    validate_step_range(args.start_step, args.end_step)

    script_dir = Path(__file__).resolve().parent
    env = build_env(args, script_dir)
    preflight_step_dependencies(args.start_step, args.end_step, env)

    print("=" * 72)
    print("CPU 地图处理流水线")
    print("=" * 72)
    print(f"图片目录: {env['IMAGE_DIR']}")
    print(f"工程目录: {env['PROJECT_DIR']}")
    print(f"执行步骤: {args.start_step} -> {args.end_step}")
    print("输出结构:")
    print(f"  COLMAP: {env['COLMAP_DIR']}")
    print(f"  输出根目录: {env['OUTPUT_DIR']}")
    print(f"  YOLO检测: {env['DETECTION_DIR']}")
    print(f"  SAM分割: {env['SEGMENTATION_DIR']}")
    print(f"  矢量结果: {env['VECTOR_DIR']}")
    print(f"  高斯分组: {env['GROUPING_DIR']}")
    print(f"  Mesh结果: {env['MESH_DIR']}")
    print("=" * 72)

    for step in range(args.start_step, args.end_step + 1):
        step_name, command = STEP_COMMANDS[step]
        print(f"\n>>> Step {step}: {step_name}")
        print(f"命令: {' '.join(command)}")
        subprocess.run(command, cwd=script_dir, env=env, check=True)

    print("\n✅ 流水线执行完成")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n❌ 流水线执行失败: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
