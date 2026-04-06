#!/bin/bash
# run_colmap_cpu.sh

PROJECT_DIR="/mnt/github/map_data_processing/data"
IMAGE_DIR=$PROJECT_DIR/data/images
COLMAP_DIR=$PROJECT_DIR/data/colmap

mkdir -p $COLMAP_DIR/{database,sparse}

echo "=========================================="
echo "  COLMAP 相机位姿估计 (CPU模式)"
echo "=========================================="
PROJECT_DIR=/mnt/github/map_data_processing/data
# 1. 特征提取（CPU模式）
echo "[1/3] 特征提取..."
colmap feature_extractor \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --ImageReader.camera_model OPENCV \
    --SiftExtraction.use_gpu 0 \
    --SiftExtraction.num_threads $(nproc)

# 2. 特征匹配（CPU模式）
echo "[2/3] 特征匹配..."
colmap exhaustive_matcher \
    --database_path $COLMAP_DIR/database/database.db \
    --SiftMatching.use_gpu 0 \
    --SiftMatching.num_threads $(nproc)

# 3. 稀疏重建
echo "[3/3] 稀疏重建..."
colmap mapper \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --output_path $COLMAP_DIR/sparse \
    --Mapper.num_threads $(nproc)

# 验证输出
echo ""
echo "验证输出..."
ls -la $COLMAP_DIR/sparse/0/
echo ""
echo "✓ COLMAP完成"
