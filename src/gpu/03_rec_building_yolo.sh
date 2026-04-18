#!/bin/bash
# run_yolo_gpu.sh
DEFAULT_IMAGE_DIR="/mnt/github/map_data_processing/data/images"
DEFAULT_OUTPUT_ROOT="/mnt/github/map_data_processing/data/uav3d_gpu_project/output"

IMAGE_DIR="${UAV_IMAGE_DIR:-$DEFAULT_IMAGE_DIR}"
OUTPUT_ROOT="${OUTPUT_DIR:-$DEFAULT_OUTPUT_ROOT}"
DETECTION_DIR="${DETECTION_DIR:-$OUTPUT_ROOT/detection}"
YOLO_MODEL="${YOLO_MODEL:-yolov8x.pt}"
YOLO_CLASSES="${YOLO_CLASSES:-}"

if [ ! -d "$IMAGE_DIR" ]; then
    echo "错误: 输入影像目录不存在: $IMAGE_DIR"
    exit 1
fi

mkdir -p "$DETECTION_DIR"

echo "=========================================="
echo "  YOLO目标检测 (GPU模式)"
echo "=========================================="

if [[ "$YOLO_MODEL" == "yolov8x.pt" && -z "$YOLO_CLASSES" ]]; then
    echo "提示: 当前使用通用COCO模型(yolov8x.pt)且未限制类别，输出为通用物理对象检测。"
    echo "      如需特定对象语义，请设置 YOLO_MODEL 或 YOLO_CLASSES。"
fi

# 使用预训练模型
yolo_cmd=(
    yolo
    detect
    predict
    model="$YOLO_MODEL"
    source="$IMAGE_DIR"
    project="$DETECTION_DIR"
    name=predict
    save=True
    save_txt=True
    save_conf=True
    device=0
    workers="$(nproc)"
)

if [[ -n "$YOLO_CLASSES" ]]; then
    yolo_cmd+=(classes="$YOLO_CLASSES")
fi

"${yolo_cmd[@]}"

echo ""
echo "验证输出..."
ls -la "$DETECTION_DIR/predict/" | head -5
echo ""
echo "✓ YOLO检测完成"
