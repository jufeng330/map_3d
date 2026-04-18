#!/bin/bash
# COLMAP GPU模式 - 航拍数据重建

set -euo pipefail

DEFAULT_IMAGE_DIR="/mnt/github/map_data_processing/data/images"
DEFAULT_OUTPUT_DIR="/mnt/github/map_data_processing/data/uav3d_gpu_project/output"

IMAGE_DIR="${UAV_IMAGE_DIR:-$DEFAULT_IMAGE_DIR}"
OUTPUT_ROOT="${OUTPUT_DIR:-$DEFAULT_OUTPUT_DIR}"
COLMAP_DIR="${COLMAP_DIR:-$OUTPUT_ROOT/colmap}"
COLMAP_CLEAN="${COLMAP_CLEAN:-1}"

if [ ! -d "$IMAGE_DIR" ]; then
    echo "错误: 输入影像目录不存在: $IMAGE_DIR"
    exit 1
fi

if ! command -v colmap >/dev/null 2>&1; then
    echo "错误: 未找到 colmap 命令，请先安装 COLMAP"
    exit 1
fi

# 创建必要的输出目录
mkdir -p $COLMAP_DIR/{database,sparse}
mkdir -p $COLMAP_DIR/sparse/0

# 默认清理旧的 COLMAP 数据，避免跨数据集残留图像条目污染重建。
if [[ "$COLMAP_CLEAN" == "1" || "$COLMAP_CLEAN" == "true" || "$COLMAP_CLEAN" == "yes" ]]; then
    rm -f "$COLMAP_DIR/database/database.db"
    rm -rf "$COLMAP_DIR/sparse"/*
    mkdir -p "$COLMAP_DIR/sparse/0"
fi

echo "=========================================="
echo "  COLMAP GPU模式"
echo "=========================================="

FEATURE_HELP="$(colmap feature_extractor -h 2>&1 || true)"
MATCHER_HELP="$(colmap sequential_matcher -h 2>&1 || true)"

if [[ "$FEATURE_HELP" == *"--FeatureExtraction.use_gpu"* ]]; then
    FEAT_GPU_FLAG="--FeatureExtraction.use_gpu"
    FEAT_GPU_INDEX_FLAG="--FeatureExtraction.gpu_index"
    FEAT_THREADS_FLAG="--FeatureExtraction.num_threads"
else
    FEAT_GPU_FLAG="--SiftExtraction.use_gpu"
    FEAT_GPU_INDEX_FLAG="--SiftExtraction.gpu_index"
    FEAT_THREADS_FLAG="--SiftExtraction.num_threads"
fi

if [[ "$MATCHER_HELP" == *"--FeatureMatching.use_gpu"* ]]; then
    MATCH_GPU_FLAG="--FeatureMatching.use_gpu"
    MATCH_GPU_INDEX_FLAG="--FeatureMatching.gpu_index"
    MATCH_THREADS_FLAG="--FeatureMatching.num_threads"
else
    MATCH_GPU_FLAG="--SiftMatching.use_gpu"
    MATCH_GPU_INDEX_FLAG="--SiftMatching.gpu_index"
    MATCH_THREADS_FLAG="--SiftMatching.num_threads"
fi

# 1. 特征提取（GPU）
echo "[1/4] 特征提取（GPU）"
colmap feature_extractor \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_PINHOLE \
    $FEAT_GPU_FLAG 1 \
    $FEAT_GPU_INDEX_FLAG 0 \
    $FEAT_THREADS_FLAG $(nproc) \
    --SiftExtraction.max_image_size 3200 \
    --SiftExtraction.first_octave 0

# 2. 顺序匹配（航拍小数据专用）
echo "[2/4] 顺序匹配（航拍小数据专用）"
colmap sequential_matcher \
    --database_path $COLMAP_DIR/database/database.db \
    $MATCH_GPU_FLAG 1 \
    $MATCH_GPU_INDEX_FLAG 0 \
    $MATCH_THREADS_FLAG $(nproc)

# 3. 稀疏重建
echo "[3/4] 稀疏重建"
colmap mapper \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --output_path $COLMAP_DIR/sparse \
    --Mapper.num_threads $(nproc) \
    --Mapper.init_min_num_inliers 4 \
    --Mapper.min_num_matches 4

# 4. 转BIN格式
echo "[4/4] 转BIN格式"
colmap model_converter \
    --input_path $COLMAP_DIR/sparse/0 \
    --output_path $COLMAP_DIR/sparse/0 \
    --output_type BIN

# 验证输出
echo ""
echo "验证输出..."
ls -lh $COLMAP_DIR/sparse/0/
echo ""
echo "✓ COLMAP GPU模式完成"
