#!/bin/bash
# run_yolo_gpu.sh
PROJECT_DIR="/mnt/github/map_data_processing/data/uav3d_gpu_project"
IMAGE_DIR="${UAV_IMAGE_DIR:-/mnt/github/map_data_processing/data/images}"
OUTPUT_DIR=$PROJECT_DIR/output/detection

if [ ! -d "$IMAGE_DIR" ]; then
    echo "错误: 输入影像目录不存在: $IMAGE_DIR"
    exit 1
fi

mkdir -p $OUTPUT_DIR

echo "=========================================="
echo "  YOLO楼宇检测 (GPU模式)"
echo "=========================================="

# 使用预训练模型
yolo detect predict \
    model=yolov8x.pt \
    source=$IMAGE_DIR \
    project=$OUTPUT_DIR \
    name=predict \
    save=True \
    save_txt=True \
    device=0 \
    workers=$(nproc)

echo ""
echo "验证输出..."
ls -la $OUTPUT_DIR/predict/ | head -5
echo ""
echo "✓ YOLO检测完成"
