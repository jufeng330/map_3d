#!/usr/bin/env python3

"""
GPU 版本 3D Gaussian Splatting 训练脚本。

实现方式：直接调用成熟的 graphdeco-inria/gaussian-splatting 官方训练流程，
并复用当前项目已有的 COLMAP 稀疏重建与影像数据。
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path("/mnt/github/map_data_processing")
GS_REPO_DIR = REPO_ROOT / "gaussian-splatting"
IMAGES_DIR = Path(os.environ.get("UAV_IMAGE_DIR", str(REPO_ROOT / "data" / "images")))
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "uav3d_gpu_project" / "output"
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)))
COLMAP_SPARSE_DIR = Path(os.environ.get("COLMAP_SPARSE_DIR", str(OUTPUT_ROOT / "colmap" / "sparse" / "0")))

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", str(OUTPUT_ROOT.parent)))
DATASET_DIR = Path(os.environ.get("DATASET_DIR", str(PROJECT_DIR / "data" / "gs_dataset")))
MODEL_DIR = Path(os.environ.get("GAUSSIAN_DIR", str(OUTPUT_ROOT / "3dgs")))


def ensure_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} 不存在: {path}")


def replace_link(target: Path, source: Path) -> None:
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    target.symlink_to(source)


def prepare_dataset_layout() -> None:
    """准备 gaussian-splatting 所需目录结构：images + sparse/0。"""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "sparse").mkdir(parents=True, exist_ok=True)

    replace_link(DATASET_DIR / "images", IMAGES_DIR)
    replace_link(DATASET_DIR / "sparse" / "0", COLMAP_SPARSE_DIR)


def run_training(iterations: int, python_exec: str) -> None:
    """调用官方 train.py 进行 GPU 训练。"""
    train_script = GS_REPO_DIR / "train.py"
    ensure_exists(train_script, "gaussian-splatting train.py")

    cmd = [
        python_exec,
        str(train_script),
        "-s",
        str(DATASET_DIR),
        "-m",
        str(MODEL_DIR),
        "--iterations",
        str(iterations),
        "--save_iterations",
        str(iterations),
        "--test_iterations",
        str(iterations),
    ]

    print("执行训练命令:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(GS_REPO_DIR))


def find_output_ply(iterations: int) -> Path:
    """定位训练结果 point_cloud.ply。"""
    exact = MODEL_DIR / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
    if exact.exists():
        return exact

    candidates = sorted((MODEL_DIR / "point_cloud").glob("iteration_*/point_cloud.ply"))
    if not candidates:
        raise FileNotFoundError(f"未找到训练输出 point_cloud.ply: {MODEL_DIR}")
    return candidates[-1]


def export_latest_point_cloud(src_ply: Path) -> Path:
    """导出统一产物路径，方便后续流程使用。"""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dst_ply = MODEL_DIR / "point_cloud.ply"
    shutil.copy2(src_ply, dst_ply)
    return dst_ply


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run official gaussian-splatting training on GPU"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=7000,
        help="训练迭代次数（默认 7000）",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="用于调用 gaussian-splatting/train.py 的 Python 解释器",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU 序号（通过 CUDA_VISIBLE_DEVICES 生效）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  3DGS GPU训练（官方 gaussian-splatting 实现）")
    print("=" * 60)

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA 设备，无法执行 GPU 版本训练")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    ensure_exists(GS_REPO_DIR, "gaussian-splatting 目录")
    ensure_exists(IMAGES_DIR, "影像目录")
    ensure_exists(COLMAP_SPARSE_DIR, "COLMAP sparse/0 目录")

    print(f"使用 GPU: {args.gpu_id}")
    print(f"数据目录: {DATASET_DIR}")
    print(f"输出目录: {MODEL_DIR}")

    prepare_dataset_layout()
    run_training(args.iterations, args.python)

    src_ply = find_output_ply(args.iterations)
    final_ply = export_latest_point_cloud(src_ply)

    print("\n训练完成")
    print(f"- 官方输出: {src_ply}")
    print(f"- 统一输出: {final_ply}")


if __name__ == "__main__":
    main()
