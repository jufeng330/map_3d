#!/usr/bin/env python3
# run_sam_cpu.py

import os
import sys
import torch
import cv2
import numpy as np
from pathlib import Path

# 优先GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_IMAGE_DIR = "/mnt/github/map_data_processing/data/images"
DEFAULT_OUTPUT_ROOT = "/mnt/github/map_data_processing/data/uav3d_gpu_project/output"

IMAGE_DIR = Path(os.environ.get("UAV_IMAGE_DIR", DEFAULT_IMAGE_DIR))
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_ROOT))
OUTPUT_DIR = Path(os.environ.get("SEGMENTATION_DIR", str(OUTPUT_ROOT / "segmentation")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_sam_model():
    """加载SAM模型（GPU优先）"""
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam2_dir = Path.home() / "sam2"
        checkpoint = sam2_dir / "checkpoints" / "sam2.1_hiera_tiny.pt"
        config = "configs/sam2.1/sam2.1_hiera_t.yaml"

        if checkpoint.exists():
            model = build_sam2(config, str(checkpoint), device=device)
            predictor = SAM2ImagePredictor(model)
            print(f"✓ SAMv2加载成功 ({device})")
            return predictor
        else:
            print(f"✗ 模型文件不存在: {checkpoint}")
            return None
    except ImportError:
        print("✗ SAMv2未安装")
        return None

def segment_image(predictor, image_path, output_path):
    """分割单张图像"""
    image = cv2.imread(str(image_path))
    if image is None:
        return False

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    # 使用图像中心作为提示点
    h, w = image.shape[:2]
    center_point = np.array([[w//2, h//2]])
    center_label = np.array([1])

    masks, scores, _ = predictor.predict(
        point_coords=center_point,
        point_labels=center_label,
        multimask_output=True
    )

    # 选择最佳掩码
    best_mask = masks[scores.argmax()]

    # 保存
    cv2.imwrite(str(output_path), (best_mask * 255).astype(np.uint8))
    return True

# 主流程
if __name__ == "__main__":
    print("=" * 50)
    print("  SAM目标对象分割 (GPU模式)")
    print("=" * 50)

    predictor = load_sam_model()
    if predictor is None:
        print("无法加载SAM模型，退出")
        sys.exit(1)

    # 处理图像
    image_files = list(IMAGE_DIR.glob("*.JPG")) + list(IMAGE_DIR.glob("*.png"))
    print(f"找到 {len(image_files)} 张图像")

    for i, img_file in enumerate(image_files):
        output_file = OUTPUT_DIR / f"{img_file.stem}_mask.png"
        if segment_image(predictor, img_file, output_file):
            print(f"  [{i+1}/{len(image_files)}] {img_file.name}")

    print(f"\n✓ 分割完成，输出: {OUTPUT_DIR}")
    if not IMAGE_DIR.exists():
        print(f"错误: 输入影像目录不存在: {IMAGE_DIR}")
        sys.exit(1)
