#!/usr/bin/env python3
# run_sam_vr.py - 目标对象分割模块 V2
#
# 修复内容:
# 1. 读取YOLO检测结果作为SAM的输入提示(替代图像中心点)
# 2. 支持每张图像多个目标实例分割
# 3. 输出每个检测框对应的独立掩码
#
# 输入:
#   - 影像数据目录
#   - YOLO检测结果目录 (*.txt文件)
# 输出:
#   - 分割掩码 (每个检测框一个掩码)
#   - 合并掩码 (可选)
#
# 技术方案对齐:
#   - SAM提示: YOLO检测框 → ✅ 正确
#   - 分割目标: YOLO检测到的物理对象实例 → ✅ 正确

import os
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

# 配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 路径配置
DEFAULT_IMAGE_DIR = "/mnt/github/map_data_processing/data/images"
DEFAULT_OUTPUT_ROOT = "/mnt/github/map_data_processing/data/uav3d_gpu_project/output"

IMAGE_DIR = Path(os.environ.get("UAV_IMAGE_DIR", DEFAULT_IMAGE_DIR))
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_ROOT))
DETECTION_DIR = Path(os.environ.get("DETECTION_LABEL_DIR", str(OUTPUT_ROOT / "detection" / "predict" / "labels")))
OUTPUT_DIR = Path(os.environ.get("SEGMENTATION_DIR", str(OUTPUT_ROOT / "segmentation_vr")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# COCO类别映射 (YOLO输出类别ID)
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
    5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
    10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
    14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
    20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
    25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
    30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat',
    35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket',
    39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife',
    44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich',
    49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza',
    54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant',
    59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop',
    64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
    69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
    74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier',
    79: 'toothbrush'
}

# 目标类别过滤配置。
# 若使用自定义模型并希望仅保留特定物理对象，可通过 TARGET_CLASS_IDS 传入类别ID列表。


def parse_class_ids(value: str) -> List[int]:
    class_ids: List[int] = []
    for token in value.split(','):
        token = token.strip()
        if not token:
            continue
        try:
            class_ids.append(int(token))
        except ValueError:
            continue
    return class_ids


TARGET_CLASS_IDS = parse_class_ids(os.environ.get("TARGET_CLASS_IDS", os.environ.get("BUILDING_CLASS_IDS", "")))
ACCEPT_ALL_CLASSES = os.environ.get("ACCEPT_ALL_CLASSES", "false").lower() in {"1", "true", "yes", "on"}


def load_sam_model():
    """
    加载SAMv2模型

    Returns:
        SAM2ImagePredictor: SAM预测器实例
    """
    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam2_dir = Path.home() / "sam2"

        # 尝试不同的模型配置
        model_configs = [
            ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
            ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
            ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
            ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
            ("sam2_hiera_large.pt", "configs/sam2/sam2_hiera_l.yaml"),
            ("sam2_hiera_base_plus.pt", "configs/sam2/sam2_hiera_b+.yaml"),
            ("sam2_hiera_small.pt", "configs/sam2/sam2_hiera_s.yaml"),
            ("sam2_hiera_tiny.pt", "configs/sam2/sam2_hiera_t.yaml"),
        ]

        for checkpoint_name, config_path in model_configs:
            checkpoint = sam2_dir / "checkpoints" / checkpoint_name
            if checkpoint.exists():
                print(f"加载SAMv2模型: {checkpoint_name}")
                model = build_sam2(config_path, str(checkpoint), device=DEVICE)
                predictor = SAM2ImagePredictor(model)
                print(f"✓ SAMv2加载成功 (设备: {DEVICE})")
                return predictor

        print("✗ 未找到SAMv2模型文件")
        print(f"  请下载模型到: {sam2_dir / 'checkpoints'}/")
        return None

    except ImportError as e:
        print(f"✗ SAMv2未安装: {e}")
        print("  安装命令: pip install sam2")
        return None
    except Exception as e:
        print(f"✗ SAMv2加载失败: {e}")
        return None


def read_yolo_detection(txt_path: Path, image_width: int, image_height: int,
                        min_confidence: float = 0.25) -> List[dict]:
    """
    读取YOLO检测结果文件

    YOLO格式: class_id x_center y_center width height (归一化坐标)

    Args:
        txt_path: YOLO检测结果文件路径
        image_width: 图像宽度
        image_height: 图像高度
        min_confidence: 最小置信度阈值 (如果检测结果包含置信度)

    Returns:
        List[dict]: 检测框列表 [{'class_id': int, 'class_name': str, 'bbox': [x1,y1,x2,y2], 'confidence': float}]
    """
    if not txt_path.exists():
        return []

    detections = []

    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) >= 5:
                # 格式: class_id x_center y_center width height [confidence]
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

                # 置信度 (可选)
                confidence = float(parts[5]) if len(parts) > 5 else 1.0

                # 过滤低置信度
                if confidence < min_confidence:
                    continue

                # 过滤非目标类别
                if not ACCEPT_ALL_CLASSES and TARGET_CLASS_IDS and class_id not in TARGET_CLASS_IDS:
                    continue

                # 转换为像素坐标 (YOLO归一化坐标 → 像素坐标)
                x1 = int((x_center - width / 2) * image_width)
                y1 = int((y_center - height / 2) * image_height)
                x2 = int((x_center + width / 2) * image_width)
                y2 = int((y_center + height / 2) * image_height)

                # 边界检查
                x1 = max(0, min(x1, image_width - 1))
                y1 = max(0, min(y1, image_height - 1))
                x2 = max(0, min(x2, image_width - 1))
                y2 = max(0, min(y2, image_height - 1))

                class_name = COCO_CLASSES.get(class_id, f"class_{class_id}")

                detections.append({
                    'class_id': class_id,
                    'class_name': class_name,
                    'bbox': [x1, y1, x2, y2],
                    'confidence': confidence
                })

    return detections


def segment_with_box(predictor, image: np.ndarray, bbox: List[int]) -> Optional[np.ndarray]:
    """
    使用检测框作为提示进行分割

    Args:
        predictor: SAM预测器
        image: RGB图像
        bbox: [x1, y1, x2, y2] 检测框

    Returns:
        np.ndarray: 分割掩码 (最佳质量), 或 None
    """
    try:
        # 设置图像
        predictor.set_image(image)

        # 转换为numpy数组
        box = np.array(bbox)

        # 使用框提示进行预测
        masks, scores, logits = predictor.predict(
            box=box,
            multimask_output=True
        )

        # 选择得分最高的掩码
        best_idx = np.argmax(scores)
        best_mask = masks[best_idx]
        best_score = scores[best_idx]

        return best_mask, best_score

    except Exception as e:
        print(f"    分割失败: {e}")
        return None, 0.0


def segment_with_points(predictor, image: np.ndarray, bbox: List[int]) -> Optional[np.ndarray]:
    """
    使用检测框中心点作为提示进行分割 (备选方案)

    Args:
        predictor: SAM预测器
        image: RGB图像
        bbox: [x1, y1, x2, y2] 检测框

    Returns:
        np.ndarray: 分割掩码, 或 None
    """
    try:
        predictor.set_image(image)

        # 使用框的中心点
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        point_coords = np.array([[center_x, center_y]])
        point_labels = np.array([1])  # 1表示前景点

        masks, scores, logits = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True
        )

        best_idx = np.argmax(scores)
        return masks[best_idx], scores[best_idx]

    except Exception as e:
        print(f"    点提示分割失败: {e}")
        return None, 0.0


def process_image(predictor, image_path: Path, detection_dir: Path,
                  output_dir: Path, save_individual: bool = True) -> dict:
    """
    处理单张图像

    Args:
        predictor: SAM预测器
        image_path: 图像路径
        detection_dir: YOLO检测结果目录
        output_dir: 输出目录
        save_individual: 是否保存单独的掩码文件

    Returns:
        dict: 处理结果统计
    """
    # 读取图像
    image = cv2.imread(str(image_path))
    if image is None:
        return {'error': f"无法读取图像: {image_path}"}

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    # 查找对应的检测结果文件
    det_file = detection_dir / f"{image_path.stem}.txt"

    if not det_file.exists():
        return {'warning': f"未找到检测结果(视为无目标): {det_file}"}

    # 读取检测结果
    detections = read_yolo_detection(det_file, w, h)

    if not detections:
        return {'warning': f"检测结果为空: {det_file}"}

    # 存储所有掩码
    all_masks = []
    combined_mask = np.zeros((h, w), dtype=np.uint8)

    # 对每个检测框进行分割
    for i, det in enumerate(detections):
        bbox = det['bbox']
        class_name = det['class_name']
        confidence = det['confidence']

        # 首先尝试框提示
        mask, score = segment_with_box(predictor, image_rgb, bbox)

        # 如果框提示失败，尝试点提示
        if mask is None:
            mask, score = segment_with_points(predictor, image_rgb, bbox)

        if mask is not None:
            mask = np.asarray(mask).astype(bool)

            # 保存单独的掩码
            if save_individual:
                mask_filename = f"{image_path.stem}_det{i}_{class_name}_conf{confidence:.2f}_mask.png"
                mask_path = output_dir / mask_filename
                cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))

            # 存储掩码信息
            all_masks.append({
                'mask': mask,
                'bbox': bbox,
                'class_name': class_name,
                'confidence': confidence,
                'sam_score': float(score)
            })

            # 合并到总掩码 (使用不同的标签值)
            combined_mask[mask] = min(len(all_masks), 255)

    # 保存合并掩码
    if len(all_masks) > 0:
        combined_path = output_dir / f"{image_path.stem}_combined_mask.png"
        cv2.imwrite(str(combined_path), combined_mask)

    return {
        'image': image_path.name,
        'detections': len(detections),
        'segmented': len(all_masks),
        'masks': all_masks
    }


def main():
    """主函数"""
    print("=" * 60)
    print("  目标对象分割模块 V2")
    print("  修复: 使用YOLO检测框作为SAM提示")
    print("=" * 60)

    # 检查输入目录
    if not IMAGE_DIR.exists():
        print(f"✗ 图像目录不存在: {IMAGE_DIR}")
        sys.exit(1)

    if not DETECTION_DIR.exists():
        print(f"✗ 检测结果目录不存在: {DETECTION_DIR}")
        print(f"  请先运行: 03_rec_building_yolo.sh")
        sys.exit(1)

    if ACCEPT_ALL_CLASSES:
        print("  类别过滤: 关闭 (接受全部检测类别)")
    else:
        if TARGET_CLASS_IDS:
            print(f"  类别过滤: 仅保留类别ID {TARGET_CLASS_IDS}")
        else:
            print("  类别过滤: 未配置 TARGET_CLASS_IDS，按全部类别处理")

    # 加载SAM模型
    print("\n[1/3] 加载SAMv2模型...")
    predictor = load_sam_model()
    if predictor is None:
        print("无法加载SAM模型，退出")
        sys.exit(1)

    # 获取图像列表
    print("\n[2/3] 查找图像文件...")
    image_extensions = ['*.JPG', '*.jpg', '*.PNG', '*.png']
    image_files = []
    for ext in image_extensions:
        image_files.extend(IMAGE_DIR.glob(ext))

    print(f"  找到 {len(image_files)} 张图像")

    # 处理图像
    print("\n[3/3] 执行分割...")
    results = []
    total_detections = 0
    total_segmented = 0

    for i, img_file in enumerate(image_files):
        print(f"  [{i+1}/{len(image_files)}] {img_file.name}...", end=" ")

        result = process_image(predictor, img_file, DETECTION_DIR, OUTPUT_DIR)

        if 'error' in result:
            print(f"错误: {result['error']}")
        elif 'warning' in result:
            print(f"警告: {result['warning']}")
        else:
            print(f"检测{result['detections']}个 → 分割{result['segmented']}个")
            total_detections += result['detections']
            total_segmented += result['segmented']

        results.append(result)

    # 输出统计
    print("\n" + "=" * 60)
    print("  处理完成!")
    print("=" * 60)
    print(f"  输入图像: {len(image_files)} 张")
    print(f"  检测框总数: {total_detections}")
    print(f"  分割掩码数: {total_segmented}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("=" * 60)

    # 保存处理日志
    import json
    log_path = OUTPUT_DIR / "segmentation_log.json"
    with open(log_path, 'w', encoding='utf-8') as f:
        # 移除numpy数组无法序列化的问题
        serializable_results = []
        for r in results:
            sr = {k: v for k, v in r.items() if k != 'masks'}
            if 'masks' in r:
                sr['mask_count'] = len(r['masks'])
            serializable_results.append(sr)
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)
    print(f"  日志文件: {log_path}")


if __name__ == "__main__":
    main()
