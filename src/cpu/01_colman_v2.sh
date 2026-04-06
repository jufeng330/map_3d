#!/bin/bash
# COLMAP 低内存模式 - 航拍数据重建

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/mnt/github/map_data_processing/data/uav3d_cpu_project}"
IMAGE_DIR="${IMAGE_DIR:-/mnt/github/map_data_processing/data/data/images}"
COLMAP_DIR="${COLMAP_DIR:-$PROJECT_DIR/colmap}"

# 创建必要的输出目录
mkdir -p $COLMAP_DIR/{database,sparse}
mkdir -p $COLMAP_DIR/sparse/0

echo "=========================================="
echo "  COLMAP 低内存模式 (CPU)"
echo "=========================================="

# 1. 特征提取（低内存模式）
echo "[1/4] 特征提取（低内存模式）"
colmap feature_extractor \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_PINHOLE \
    --SiftExtraction.use_gpu 0 \
    --SiftExtraction.num_threads 2 \
    --SiftExtraction.max_image_size 1000 \
    --SiftExtraction.first_octave 0

# 2. 顺序匹配（航拍小数据专用）
echo "[2/4] 顺序匹配（航拍小数据专用）"
colmap sequential_matcher \
    --database_path $COLMAP_DIR/database/database.db \
    --SiftMatching.use_gpu 0 \
    --SiftMatching.num_threads 2

# 3. 稀疏重建
echo "[3/4] 稀疏重建"
colmap mapper \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --output_path $COLMAP_DIR/sparse \
    --Mapper.num_threads 2 \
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
echo "✓ COLMAP 低内存模式完成"
