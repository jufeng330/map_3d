#!/bin/bash
# run_yolo_cpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH="${YOLO_MODEL_PATH:-$SCRIPT_DIR/yolov8x.pt}"
YOLO_RUN_NAME="${YOLO_RUN_NAME:-predict}"

PROJECT_DIR="${PROJECT_DIR:-/mnt/github/map_data_processing/data/uav3d_cpu_project}"
IMAGE_DIR="${IMAGE_DIR:-/mnt/github/map_data_processing/data/data/images}"
OUTPUT_DIR="${DETECTION_DIR:-$PROJECT_DIR/output/detection}"

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "  YOLO楼宇检测 (CPU模式)"
echo "=========================================="

# 使用预训练模型
yolo detect predict \
    model="$MODEL_PATH" \
    source="$IMAGE_DIR" \
    project="$OUTPUT_DIR" \
    name="$YOLO_RUN_NAME" \
    save=True \
    save_txt=True \
    exist_ok=True \
    device=cpu \
    workers=$(nproc)

echo ""
echo "验证输出..."
ls -la "$OUTPUT_DIR/$YOLO_RUN_NAME/" | head -5
echo ""
echo "✓ YOLO检测完成"
