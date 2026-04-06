#!/bin/bash
# 安装SAMv2（如未安装）

SAM2_DIR="${HOME}/sam2"

if python3 -c "import sam2" 2>/dev/null; then
    echo "✓ SAMv2已安装，跳过"
elif [ -d "$SAM2_DIR" ]; then
    echo "✓ SAMv2目录已存在，跳过克隆"
else
    echo "克隆并安装SAMv2..."
    cd ~
    git clone https://github.com/facebookresearch/sam2.git
    cd sam2 && pip install -e .

    # 下载预训练模型
    mkdir -p checkpoints
    wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
        -P ./checkpoints/
fi
