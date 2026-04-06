# 无人机影像三维重建系统部署方案（CPU版）

---

**文档编号**：DEPLOY-PLAN-2026-002
**版本**：V1.0
**编制日期**：2026年3月
**适用环境**：仅CPU设备（无GPU）

---

## 重要说明

> **本方案专为无GPU环境设计，核心变化如下：**
> - **三维重建**：3DGS不支持CPU，改用**WebODM**作为主方案
> - **深度学习**：使用CPU版本的PyTorch和ONNX Runtime加速
> - **处理速度**：CPU环境处理较慢，建议分批次处理或使用云GPU服务

---

## 目录

1. [环境准备](#一环境准备)
2. [基础依赖安装](#二基础依赖安装)
3. [核心组件部署](#三核心组件部署)
4. [验证工具部署](#四验证工具部署)
5. [完整处理流程](#五完整处理流程)
6. [验证测试](#六验证测试)
7. [性能优化建议](#七性能优化建议)
8. [常见问题处理](#八常见问题处理)

---

## 一、环境准备

### 1.1 硬件要求（CPU版）

| 配置项 | 最低要求 | 推荐配置 | 说明 |
|--------|----------|----------|------|
| CPU | 8核 | 16核以上 | 多线程并行处理 |
| 内存 | 32GB | 64GB+ | WebODM内存需求较高 |
| 存储 | 500GB SSD | 2TB NVMe SSD | 大量中间数据 |
| GPU | **不需要** | - | 本方案纯CPU运行 |

### 1.2 操作系统要求

```bash
# 推荐系统：Ubuntu 22.04 LTS
# 查看系统版本
lsb_release -a

# 查看CPU信息
lscpu | grep -E "^CPU\(s\)|Model name|Thread|Core"

# 查看内存
free -h

# 更新系统
sudo apt update && sudo apt upgrade -y
```

### 1.3 检查CPU指令集支持

```bash
# 检查CPU支持的指令集（用于ONNX加速）
lscpu | grep -i flags

# 检查是否支持AVX2（推荐）
cat /proc/cpuinfo | grep -o 'avx2' | head -1

# 检查是否支持AVX512（更佳）
cat /proc/cpuinfo | grep -o 'avx512' | head -1
```

---

## 二、基础依赖安装

### 2.1 Python环境配置

```bash
# 安装Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3

# 配置环境变量
echo 'export PATH="$HOME/miniconda3/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc

# 创建项目环境
conda create -n uav3d_cpu python=3.10 -y
conda activate uav3d_cpu

# 验证Python版本
python --version
# 预期输出：Python 3.10.x
```

**参考地址**：https://docs.conda.io/en/latest/miniconda.html

### 2.2 PyTorch CPU版本安装

```bash
# 安装PyTorch CPU版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 验证安装（确认使用CPU）
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
# 预期输出：
# PyTorch: 2.x.x+cpu
# CUDA available: False
```

**参考地址**：https://pytorch.org/get-started/locally/

### 2.3 ONNX Runtime安装（CPU推理加速）

```bash
# 安装ONNX Runtime（CPU优化版本）
pip install onnxruntime

# 验证安装
python -c "import onnxruntime as ort; print(f'ONNX Runtime: {ort.__version__}')"
# 预期输出：ONNX Runtime: 1.x.x
```

**参考地址**：https://onnxruntime.ai/

### 2.4 OpenVINO安装（Intel CPU优化，可选）

```bash
# 如果使用Intel CPU，推荐安装OpenVINO加速
pip install openvino

# 验证安装
python -c "import openvino as ov; print(f'OpenVINO: {ov.__version__}')"
```

**参考地址**：https://docs.openvino.ai/

### 2.5 Docker安装（WebODM依赖）

```bash
# 安装Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER

# 使当前会话生效
newgrp docker

# 验证Docker
docker --version
# 预期输出：Docker version 24.x.x

# 启动Docker服务
sudo systemctl start docker
sudo systemctl enable docker
```

**参考地址**：https://docs.docker.com/engine/install/

---

## 三、核心组件部署

### 3.1 WebODM 安装（主方案 - CPU支持）

> **重要**：WebODM是本方案的核心三维重建工具，完全支持CPU运行。

```bash
# 克隆WebODM
git clone https://github.com/OpenDroneMap/WebODM.git
cd WebODM

# 启动WebODM（CPU模式）
./webodm.sh start

# 等待服务启动（首次启动需要下载Docker镜像，约5-10分钟）

# 验证服务
curl http://localhost:8000
# 或浏览器访问: http://localhost:8000
# 默认账号: admin / admin
```

**GitHub地址**：https://github.com/OpenDroneMap/WebODM
**文档地址**：https://docs.opendronemap.org/

**CPU优化配置**：
```bash
# 创建自定义处理选项
cat > ~/webodm_options.json << 'EOF'
{
    "cpus": 8,
    "memory": 16000,
    "resize-to": 2048,
    "feature-type": "sift",
    "feature-quality": "high",
    "matching-type": "exhaustive",
    "matcher-k": 8,
    "use-hybrid-bundle-adjustment": true,
    "optimize-disk-space": true,
    "pc-quality": "high",
    "pc-filter": 2,
    "mesh-octree-depth": 11,
    "fast-orthophoto": false
}
EOF

# 使用自定义配置启动任务（在Web界面或API中指定）
```

### 3.2 ODM 命令行工具（纯CPU运行）

```bash
# 拉取ODM Docker镜像
docker pull opendronemap/odm:latest

# 验证镜像
docker images | grep opendronemap
# 预期输出：opendronemap/odm latest xxxxx

# 快速测试
docker run -ti --rm \
    -v $(pwd)/test_images:/code/images \
    opendronemap/odm:latest \
    --help
```

**GitHub地址**：https://github.com/OpenDroneMap/ODM

### 3.3 YOLOv8 CPU安装（楼宇检测）

```bash
# 安装ultralytics
pip install ultralytics

# 验证CPU运行模式
python << 'EOF'
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
print("YOLOv8 CPU mode ready")
EOF

# 预期输出：YOLOv8 CPU mode ready
```

**GitHub地址**：https://github.com/ultralytics/ultralytics

**CPU优化推理**：
```bash
# 下载预训练模型
yolo export model=yolov8x.pt format=onnx simplify=True

# 使用ONNX Runtime加速推理
python << 'EOF'
import onnxruntime as ort
import numpy as np
session = ort.InferenceSession('yolov8x.onnx', providers=['CPUExecutionProvider'])
print(f"ONNX model loaded: {session.get_providers()}")
EOF
```

### 3.4 SAMv2 CPU安装（楼宇分割）

```bash
# 克隆仓库
git clone https://github.com/facebookresearch/sam2.git
cd sam2

# 安装依赖
pip install -e .

# 下载大型模型（CPU需要较小模型）
mkdir -p checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
    -P ./checkpoints/

# 或使用更小的模型
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
    -P ./checkpoints/

# 验证CPU运行
python << 'EOF'
import torch
print(f"Device: {'cpu' if not torch.cuda.is_available() else 'cuda'}")
from sam2.build_sam import build_sam2
model = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", "checkpoints/sam2.1_hiera_tiny.pt", device="cpu")
print("SAMv2 CPU mode ready")
EOF
```

**GitHub地址**：https://github.com/facebookresearch/sam2

### 3.5 COLMAP 安装（相机位姿估计）

```bash
# 方式1：Conda安装（推荐）
conda install -c conda-forge colmap -y

# 方式2：系统安装
sudo apt install -y colmap

# 验证安装
colmap --version
# 预期输出：COLMAP 3.x.x

# COLMAP支持纯CPU运行，使用SIFT CPU模式
colmap feature_extractor \
    --database_path database.db \
    --image_path ./images \
    --SiftExtraction.use_gpu 0  # 使用CPU
```

**GitHub地址**：https://github.com/colmap/colmap

### 3.6 OpenSfM 安装（备选SFM工具，CPU优化）

```bash
# OpenSfM是纯Python实现的SFM，完全支持CPU
git clone https://github.com/mapillary/OpenSfM.git
cd OpenSfM

# 安装依赖
pip install -r requirements.txt

# 安装OpenSfM
python setup.py build

# 验证
bin/opensfm --help
```

**GitHub地址**：https://github.com/mapillary/OpenSfM

### 3.7 矢量处理工具安装

```bash
# GeoPandas
pip install geopandas shapely fiona pyproj

# OpenCV
pip install opencv-python-headless  # 无GUI版本，服务器推荐

# GDAL
sudo apt install -y gdal-bin python3-gdal
# 或: conda install -c conda-forge gdal

# 验证
python << 'EOF'
import geopandas as gpd
import cv2
from osgeo import gdal
print(f"GeoPandas: {gpd.__version__}")
print(f"OpenCV: {cv2.__version__}")
print(f"GDAL: {gdal.__version__}")
print("All vector tools installed!")
EOF
```

---

## 四、验证工具部署

### 4.1 CloudCompare 安装（点云验证）

```bash
# 安装
sudo apt install -y cloudcompare

# 验证
CloudCompare.CloudCompare -version
# 预期输出：CloudCompare version x.x.x
```

**GitHub地址**：https://github.com/CloudCompare/CloudCompare

### 4.2 MeshLab 安装（Mesh验证）

```bash
# 安装
sudo apt install -y meshlab

# 验证
meshlabserver -h
```

**GitHub地址**：https://github.com/cnr-isti-vclab/meshlab

### 4.3 QGIS 安装（矢量验证）

```bash
# 安装
sudo apt install -y qgis

# 验证
qgis --version
```

**GitHub地址**：https://github.com/qgis/QGIS

### 4.4 potree 安装（Web端点云可视化）

```bash
# Potree是Web端点云查看器，无需GPU
git clone https://github.com/potree/potree.git
cd potree
npm install
npm start

# 浏览器访问: http://localhost:3000
```

**GitHub地址**：https://github.com/potree/potree

---

## 五、完整处理流程

### 5.1 数据准备

```bash
# 创建项目目录
mkdir -p ~/uav3d_cpu_project/{data,output,logs}
mkdir -p ~/uav3d_cpu_project/data/{images,results}

# 准备影像数据
# cp /path/to/your/images/* ~/uav3d_cpu_project/data/images/

# 检查影像
ls ~/uav3d_cpu_project/data/images/ | wc -l
```

### 5.2 WebODM三维重建（主流程）

```bash
#!/bin/bash
# run_webodm_reconstruction.sh

PROJECT_DIR=~/uav3d_cpu_project
IMAGE_DIR=$PROJECT_DIR/data/images
OUTPUT_DIR=$PROJECT_DIR/output/webodm

# 方式1：使用WebODM Web界面
echo "=========================================="
echo "  方式1：WebODM Web界面"
echo "  1. 浏览器访问: http://localhost:8000"
echo "  2. 登录: admin / admin"
echo "  3. 创建项目并上传影像"
echo "  4. 选择处理选项并运行"
echo "=========================================="

# 方式2：使用ODM命令行（推荐用于自动化）
mkdir -p $OUTPUT_DIR

docker run -ti --rm \
    -v $IMAGE_DIR:/code/images \
    -v $OUTPUT_DIR:/code/odm_texturing \
    -v $OUTPUT_DIR:/code/odm_orthophoto \
    --cpus="8" \
    --memory="16g" \
    opendronemap/odm:latest \
    --project-path /code \
    --resize-to 2048 \
    --feature-quality high \
    --pc-quality high \
    --mesh-octree-depth 11 \
    --verbose

# 验证输出
echo "验证输出文件..."
ls -la $OUTPUT_DIR/

# 预期输出文件：
# odm_textured_model.obj - Mesh模型
# odm_orthophoto.tif - 正射影像
# entwine_pointcloud/ - 点云数据
```

### 5.3 COLMAP相机位姿估计（备选方案）

```bash
#!/bin/bash
# run_colmap_cpu.sh

PROJECT_DIR=~/uav3d_cpu_project
IMAGE_DIR=$PROJECT_DIR/data/images
COLMAP_DIR=$PROJECT_DIR/output/colmap

mkdir -p $COLMAP_DIR/{database,sparse,dense}

# 1. 特征提取（CPU模式）
colmap feature_extractor \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --ImageReader.camera_model OPENCV \
    --ImageReader.single_camera 1 \
    --SiftExtraction.use_gpu 0 \
    --SiftExtraction.num_threads 8

echo "特征提取完成"

# 2. 特征匹配（CPU模式）
colmap exhaustive_matcher \
    --database_path $COLMAP_DIR/database/database.db \
    --SiftMatching.use_gpu 0 \
    --SiftMatching.num_threads 8

echo "特征匹配完成"

# 3. 稀疏重建
colmap mapper \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --output_path $COLMAP_DIR/sparse \
    --Mapper.num_threads 8

echo "稀疏重建完成"

# 验证输出
ls $COLMAP_DIR/sparse/0/
# 预期输出：cameras.bin images.bin points3D.bin
```

### 5.4 YOLOv8楼宇检测（CPU模式）

```bash
#!/bin/bash
# run_yolo_cpu.sh

PROJECT_DIR=~/uav3d_cpu_project
IMAGE_DIR=$PROJECT_DIR/data/images
OUTPUT_DIR=$PROJECT_DIR/output/detection

mkdir -p $OUTPUT_DIR

# 使用预训练模型检测
yolo detect predict \
    model=yolov8x.pt \
    source=$IMAGE_DIR \
    project=$OUTPUT_DIR \
    name=predict \
    save=True \
    save_txt=True \
    device=cpu \
    workers=8

# 验证输出
ls $OUTPUT_DIR/predict/
# 预期输出：检测结果图像和txt标注文件

echo "楼宇检测完成"
```

### 5.5 SAM楼宇分割（CPU模式）

```python
#!/usr/bin/env python
# run_sam_cpu.py

import os
import torch
import cv2
import numpy as np
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# 配置
IMAGE_DIR = os.path.expanduser("~/uav3d_cpu_project/data/images")
DET_DIR = os.path.expanduser("~/uav3d_cpu_project/output/detection/predict/labels")
OUTPUT_DIR = os.path.expanduser("~/uav3d_cpu_project/output/segmentation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 加载模型（CPU模式）
print("Loading SAM model on CPU...")
checkpoint = "/path/to/sam2/checkpoints/sam2.1_hiera_tiny.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
model = build_sam2(model_cfg, checkpoint, device="cpu")
predictor = SAM2ImagePredictor(model)
print("Model loaded on CPU")

# 处理函数
def process_image(image_path, detection_boxes, output_path):
    """处理单张图像"""
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    predictor.set_image(image_rgb)

    all_masks = []
    for box in detection_boxes:
        # box格式: [x1, y1, x2, y2]
        masks, scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=np.array(box),
            multimask_output=False
        )
        all_masks.append(masks[0])

    # 合并所有掩码
    if all_masks:
        combined_mask = np.zeros_like(all_masks[0], dtype=np.uint8)
        for mask in all_masks:
            combined_mask = np.maximum(combined_mask, mask.astype(np.uint8) * 255)

        cv2.imwrite(output_path, combined_mask)
        print(f"Saved: {output_path}")
        return True
    return False

# 批处理
image_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]

for img_file in image_files:
    image_path = os.path.join(IMAGE_DIR, img_file)
    label_file = os.path.join(DET_DIR, img_file.replace('.jpg', '.txt').replace('.png', '.txt'))
    output_path = os.path.join(OUTPUT_DIR, img_file.replace('.jpg', '_mask.png'))

    if os.path.exists(label_file):
        # 读取检测框
        boxes = []
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                # YOLO格式转换
                boxes.append([float(x) for x in parts[1:5]])

        if boxes:
            process_image(image_path, boxes, output_path)

print("Segmentation completed!")
```

### 5.6 矢量数据生成

```python
#!/usr/bin/env python
# generate_vectors_cpu.py

import os
import cv2
import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon, shape
from shapely.validation import make_valid

# 配置
MASK_DIR = os.path.expanduser("~/uav3d_cpu_project/output/segmentation")
OUTPUT_DIR = os.path.expanduser("~/uav3d_cpu_project/output/vectors")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 投影信息（需要根据实际GPS信息设置）
# 这里使用WGS84作为示例
crs = "EPSG:4326"

def mask_to_polygon(mask_path):
    """将分割掩码转换为多边形"""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None

    # 二值化
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons = []
    for contour in contours:
        if len(contour) >= 3:  # 至少3个点才能构成多边形
            coords = contour.squeeze().tolist()
            if len(coords) >= 3:
                try:
                    poly = Polygon(coords)
                    if poly.is_valid and poly.area > 10:  # 过滤太小的区域
                        polygons.append(poly)
                except:
                    continue

    return polygons

# 批量处理
all_polygons = []
mask_files = [f for f in os.listdir(MASK_DIR) if f.endswith('_mask.png')]

for mask_file in mask_files:
    mask_path = os.path.join(MASK_DIR, mask_file)
    polygons = mask_to_polygon(mask_path)

    if polygons:
        for poly in polygons:
            all_polygons.append({
                'geometry': poly,
                'source': mask_file,
                'area': poly.area
            })

# 创建GeoDataFrame
if all_polygons:
    gdf = gpd.GeoDataFrame(all_polygons, crs=crs)

    # 修复无效几何
    gdf['geometry'] = gdf.geometry.apply(lambda g: make_valid(g) if not g.is_valid else g)

    # 保存
    output_path = os.path.join(OUTPUT_DIR, 'buildings.shp')
    gdf.to_file(output_path)
    print(f"矢量数据已保存: {output_path}")
    print(f"共 {len(gdf)} 个要素")
else:
    print("未找到有效的多边形")
```

---

## 六、验证测试

### 6.1 全流程验证脚本

```bash
#!/bin/bash
# verify_cpu_pipeline.sh

PROJECT_DIR=${1:-"~/uav3d_cpu_project"}
REPORT_DIR="$PROJECT_DIR/verification_report"
mkdir -p $REPORT_DIR

echo "=========================================="
echo "  CPU版三维重建验证报告"
echo "  时间: $(date)"
echo "  CPU: $(lscpu | grep 'Model name' | cut -d: -f2)"
echo "  内存: $(free -h | grep Mem | awk '{print $2}')"
echo "=========================================="

# 1. 验证WebODM输出
echo ""
echo "[1/4] 验证WebODM三维重建结果..."
WEBODM_DIR="$PROJECT_DIR/output/webodm"
if [ -d "$WEBODM_DIR" ]; then
    if [ -f "$WEBODM_DIR/odm_textured_model.obj" ]; then
        echo "  ✓ Mesh模型: $WEBODM_DIR/odm_textured_model.obj"
        # 统计OBJ文件大小
        SIZE=$(stat -c%s "$WEBODM_DIR/odm_textured_model.obj" | numfmt --to=iec)
        echo "    文件大小: $SIZE"
    fi
    if [ -f "$WEBODM_DIR/odm_orthophoto.tif" ]; then
        echo "  ✓ 正射影像: $WEBODM_DIR/odm_orthophoto.tif"
    fi
    if [ -d "$WEBODM_DIR/entwine_pointcloud" ]; then
        echo "  ✓ 点云数据: $WEBODM_DIR/entwine_pointcloud/"
    fi
else
    echo "  ✗ WebODM输出目录不存在"
fi

# 2. 验证COLMAP输出
echo ""
echo "[2/4] 验证COLMAP结果..."
COLMAP_DIR="$PROJECT_DIR/output/colmap"
if [ -d "$COLMAP_DIR/sparse/0" ]; then
    if [ -f "$COLMAP_DIR/sparse/0/cameras.bin" ]; then
        echo "  ✓ cameras.bin 存在"
    fi
    if [ -f "$COLMAP_DIR/sparse/0/images.bin" ]; then
        echo "  ✓ images.bin 存在"
    fi
    if [ -f "$COLMAP_DIR/sparse/0/points3D.bin" ]; then
        echo "  ✓ points3D.bin 存在"
    fi
else
    echo "  ✗ COLMAP输出目录不存在"
fi

# 3. 验证检测结果
echo ""
echo "[3/4] 验证楼宇检测结果..."
DET_DIR="$PROJECT_DIR/output/detection/predict"
if [ -d "$DET_DIR" ]; then
    IMG_COUNT=$(find $DET_DIR -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
    TXT_COUNT=$(find $DET_DIR -name "*.txt" 2>/dev/null | wc -l)
    echo "  ✓ 检测图像: $IMG_COUNT 张"
    echo "  ✓ 标注文件: $TXT_COUNT 个"
else
    echo "  ✗ 检测输出目录不存在"
fi

# 4. 验证矢量数据
echo ""
echo "[4/4] 验证矢量数据..."
VEC_DIR="$PROJECT_DIR/output/vectors"
if [ -d "$VEC_DIR" ]; then
    SHP_COUNT=$(find $VEC_DIR -name "*.shp" 2>/dev/null | wc -l)
    if [ $SHP_COUNT -gt 0 ]; then
        echo "  ✓ 矢量文件: $SHP_COUNT 个"
        # 使用ogrinfo验证
        for shp in $(find $VEC_DIR -name "*.shp"); do
            FEATURES=$(ogrinfo -al -so $shp | grep "Feature Count" | cut -d: -f2)
            echo "    $(basename $shp): $FEATURES 个要素"
        done
    else
        echo "  ✗ 未找到矢量文件"
    fi
else
    echo "  ✗ 矢量输出目录不存在"
fi

echo ""
echo "=========================================="
echo "  验证完成!"
echo "  报告目录: $REPORT_DIR"
echo "=========================================="
```

### 6.2 性能基准测试

```bash
#!/bin/bash
# benchmark_cpu.sh

echo "=========================================="
echo "  CPU性能基准测试"
echo "=========================================="

# 1. PyTorch CPU性能
python << 'EOF'
import torch
import time

print("\n[PyTorch CPU Benchmark]")
x = torch.randn(1000, 1000)
start = time.time()
for _ in range(100):
    y = torch.mm(x, x)
elapsed = time.time() - start
print(f"  1000x1000 矩阵乘法 x100: {elapsed:.2f}秒")
print(f"  平均每次: {elapsed/100*1000:.2f}毫秒")
EOF

# 2. ONNX Runtime性能
python << 'EOF'
import onnxruntime as ort
import numpy as np
import time

print("\n[ONNX Runtime CPU Benchmark]")
x = np.random.randn(1, 3, 640, 640).astype(np.float32)
session = ort.InferenceSession("yolov8n.onnx", providers=['CPUExecutionProvider'])
start = time.time()
for _ in range(10):
    outputs = session.run(None, {'images': x})
elapsed = time.time() - start
print(f"  640x640 推理 x10: {elapsed:.2f}秒")
print(f"  平均每次: {elapsed/10*1000:.0f}毫秒")
EOF

# 3. 系统资源使用
echo ""
echo "[系统资源]"
echo "  CPU核心: $(nproc)"
echo "  总内存: $(free -h | grep Mem | awk '{print $2}')"
echo "  可用内存: $(free -h | grep Mem | awk '{print $7}')"
```

---

## 七、性能优化建议

### 7.1 WebODM CPU优化参数

```bash
# 创建优化配置文件
cat > ~/webodm_cpu_optimized.json << 'EOF'
{
    "cpus": 16,
    "memory": 32000,
    "resize-to": 2048,
    "feature-type": "sift",
    "feature-quality": "medium",
    "matching-type": "sequential",
    "matcher-k": 4,
    "use-hybrid-bundle-adjustment": true,
    "optimize-disk-space": true,
    "pc-quality": "medium",
    "pc-skip-merging": false,
    "mesh-octree-depth": 10,
    "mesh-samples": 1.0,
    "mesh-resolution": 0,
    "fast-orthophoto": false,
    "orthophoto-resolution": 5.0,
    "orthophoto-kmz": false,
    "orthophoto-png": false,
    "dem-resolution": 5.0,
    "dem-decimation": 1,
    "verbose": true
}
EOF
```

### 7.2 内存优化策略

```bash
# 增加系统swap空间（处理大数据时）
sudo fallocate -l 64G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# 永久生效
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# 检查swap
free -h
```

### 7.3 分块处理大数据

```bash
#!/bin/bash
# process_large_data.sh
# 大型数据集分块处理

IMAGE_DIR=~/uav3d_cpu_project/data/images
BLOCK_SIZE=200  # 每块200张图像

# 统计图像数量
TOTAL_IMAGES=$(ls $IMAGE_DIR/*.jpg 2>/dev/null | wc -l)
BLOCKS=$(( (TOTAL_IMAGES + BLOCK_SIZE - 1) / BLOCK_SIZE ))

echo "总图像数: $TOTAL_IMAGES"
echo "分块数: $BLOCKS"

# 创建图像分块
for i in $(seq 1 $BLOCKS); do
    START=$(( (i-1) * BLOCK_SIZE ))
    END=$(( i * BLOCK_SIZE ))

    mkdir -p ~/uav3d_cpu_project/data/block_$i
    ls $IMAGE_DIR/*.jpg | head -n $END | tail -n $BLOCK_SIZE > /tmp/block_images.txt

    while read img; do
        cp "$img" ~/uav3d_cpu_project/data/block_$i/
    done < /tmp/block_images.txt

    echo "块 $i: $(ls ~/uav3d_cpu_project/data/block_$i/*.jpg | wc -l) 张图像"
done

# 逐块处理
for i in $(seq 1 $BLOCKS); do
    echo "处理块 $i..."
    docker run -ti --rm \
        -v ~/uav3d_cpu_project/data/block_$i:/code/images \
        -v ~/uav3d_cpu_project/output/block_$i:/code/output \
        --cpus="8" \
        --memory="16g" \
        opendronemap/odm:latest \
        --project-path /code \
        --resize-to 2048
done
```

---

## 八、常见问题处理

### 8.1 内存不足

```bash
# 问题描述：WebODM/ODM处理时报内存不足错误

# 解决方案1：增加Docker内存限制
docker update --memory="32g" --memory-swap="64g" webodm_webapp

# 解决方案2：降低处理分辨率
# 在WebODM Web界面或命令行中设置:
# --resize-to 1024  # 将图像缩小到1024像素

# 解决方案3：分块处理
# 使用上面的 process_large_data.sh 脚本
```

### 8.2 处理速度慢

```bash
# 问题描述：CPU处理速度太慢，超过预期时间

# 解决方案1：优化参数（牺牲部分质量）
docker run ... opendronemap/odm:latest \
    --resize-to 1024 \
    --feature-quality low \
    --fast-orthophoto true

# 解决方案2：使用多核并行
# 确保充分利用所有CPU核心
COLMAP_PARALLEL=1 ODM_PARALLEL=1

# 解决方案3：转换为ONNX加速推理
yolo export model=yolov8x.pt format=onnx simplify=True
# 使用ONNX Runtime替代PyTorch推理
```

### 8.3 Docker权限问题

```bash
# 问题描述：无法连接Docker daemon

# 解决方案：
sudo systemctl start docker
sudo systemctl enable docker

# 将用户添加到docker组
sudo usermod -aG docker $USER
newgrp docker  # 或重新登录

# 验证
docker ps
```

### 8.4 点云/重建失败

```bash
# 问题描述：WebODM重建失败

# 解决方案1：检查影像质量
# 确保重叠率足够（航向≥80%，旁向≥70%）

# 解决方案2：检查错误日志
docker logs webodm_webapp

# 解决方案3：使用OpenSfM替代
git clone https://github.com/mapillary/OpenSfM.git
# 按OpenSfM文档重新处理
```

---

## 附录：GitHub项目索引（CPU版）

| 项目 | 地址 | CPU支持 | 说明 |
|------|------|---------|------|
| **WebODM** | https://github.com/OpenDroneMap/WebODM | ✅ 完全支持 | 主方案 |
| **ODM** | https://github.com/OpenDroneMap/ODM | ✅ 完全支持 | 命令行工具 |
| **COLMAP** | https://github.com/colmap/colmap | ✅ 完全支持 | 位姿估计 |
| **OpenSfM** | https://github.com/mapillary/OpenSfM | ✅ 完全支持 | 备选SFM |
| **YOLOv8** | https://github.com/ultralytics/ultralytics | ✅ 完全支持 | 楼宇检测 |
| **SAMv2** | https://github.com/facebookresearch/sam2 | ✅ 完全支持 | 实例分割 |
| **CloudCompare** | https://github.com/CloudCompare/CloudCompare | ✅ 完全支持 | 点云查看 |
| **MeshLab** | https://github.com/cnr-isti-vclab/meshlab | ✅ 完全支持 | Mesh处理 |
| **QGIS** | https://github.com/qgis/QGIS | ✅ 完全支持 | GIS验证 |
| **GeoPandas** | https://github.com/geopandas/geopandas | ✅ 完全支持 | 矢量处理 |
| **Potree** | https://github.com/potree/potree | ✅ 完全支持 | Web点云可视化 |
| ~~3DGS~~ | - | ❌ 不支持 | 需要GPU |

---

## 一键部署脚本（CPU版）

```bash
#!/bin/bash
# quick_setup_cpu.sh - CPU版一键部署脚本

set -e

echo "=========================================="
echo "  UAV 3D Reconstruction Setup (CPU)"
echo "=========================================="

# 1. 系统依赖
echo "[1/5] Installing system dependencies..."
sudo apt update
sudo apt install -y git cmake build-essential docker.io gdal-bin

# 2. Python环境
echo "[2/5] Setting up Python environment..."
if [ ! -d "$HOME/miniconda3" ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
fi
export PATH="$HOME/miniconda3/bin:$PATH"
conda create -n uav3d_cpu python=3.10 -y
conda activate uav3d_cpu

# 3. PyTorch CPU
echo "[3/5] Installing PyTorch CPU..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 4. 核心组件
echo "[4/5] Installing core components..."
pip install ultralytics onnxruntime geopandas opencv-python-headless
conda install -c conda-forge colmap -y

# 5. WebODM
echo "[5/5] Setting up WebODM..."
sudo systemctl start docker
sudo usermod -aG docker $USER 2>/dev/null || true
git clone https://github.com/OpenDroneMap/WebODM.git ~/WebODM || true

echo ""
echo "=========================================="
echo "  Setup Complete!"
echo ""
echo "  激活环境: conda activate uav3d_cpu"
echo "  启动WebODM: cd ~/WebODM && ./webodm.sh start"
echo "  访问地址: http://localhost:8000"
echo "=========================================="
```

---

## 性能对比表

| 处理阶段 | GPU (RTX 3090) | CPU (16核) | 比率 |
|----------|----------------|------------|------|
| COLMAP位姿估计 | 5分钟/100张 | 15分钟/100张 | 3x |
| WebODM重建 | 30分钟/平方公里 | 2小时/平方公里 | 4x |
| YOLO检测 | 0.5秒/张 | 2秒/张 | 4x |
| SAM分割 | 0.5秒/张 | 3秒/张 | 6x |
| **总流程** | ~1小时 | ~4小时 | 4x |

> **建议**：对于大规模数据（>10平方公里），建议使用云GPU服务临时租用GPU资源，可节省大量时间。

---

*文档编制完成*
*编制日期：2026年3月30日*
*版本：V1.0 (CPU版)*
