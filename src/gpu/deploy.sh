#!/bin/bash
# deploy.sh - 无人机影像三维重建系统一键安装脚本 (CPU版)
# 支持检测已安装组件并跳过

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 日志函数
log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_ok() { echo -e "${GREEN}[OK]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 项目目录
PROJECT_DIR="${PROJECT_DIR:-$HOME/uav3d_cpu_project}"
LOG_FILE="$PROJECT_DIR/deploy.log"

# 初始化
init() {
    mkdir -p "$PROJECT_DIR"/{data,output,models,logs}
    mkdir -p "$PROJECT_DIR"/data/{images,colmap,results}
    mkdir -p "$PROJECT_DIR"/output/{3dgs,detection,segmentation,vectors}

    exec > >(tee -a "$LOG_FILE") 2>&1

    echo ""
    echo "=========================================="
    echo "  无人机影像三维重建系统 - 一键安装"
    echo "  版本: CPU v2.0"
    echo "  时间: $(date)"
    echo "  日志: $LOG_FILE"
    echo "=========================================="
    echo ""
}

# 检测系统环境
check_system() {
    log_info "检测系统环境..."

    # 操作系统
    if [ -f /etc/os-release ]; then
        OS=$(grep PRETTY_NAME /etc/os-release | cut -d'"' -f2)
        echo "  操作系统: $OS"
    fi

    # CPU
    CPU_CORES=$(nproc)
    CPU_MODEL=$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)
    echo "  CPU核心: $CPU_CORES"
    echo "  CPU型号: $CPU_MODEL"

    # 内存
    MEM_TOTAL=$(free -h | grep Mem | awk '{print $2}')
    MEM_AVAIL=$(free -h | grep Mem | awk '{print $7}')
    echo "  总内存: $MEM_TOTAL"
    echo "  可用内存: $MEM_AVAIL"

    log_ok "系统环境检测完成"
}

# 检测Python
check_python() {
    log_info "检测Python环境..."

    # 检测系统Python
    if command -v python3 &>/dev/null; then
        PYTHON_VER=$(python3 --version 2>&1)
        PYTHON_PATH=$(which python3)
        echo "  系统Python: $PYTHON_VER"
        echo "  路径: $PYTHON_PATH"
        PYTHON_OK=1
    else
        log_error "未检测到Python3，请先安装Python"
        PYTHON_OK=0
        return 1
    fi

    # 检测Conda（可选）
    if command -v conda &>/dev/null; then
        CONDA_VER=$(conda --version 2>&1)
        echo "  Conda: $CONDA_VER"
        HAS_CONDA=1
    else
        echo "  Conda: 未安装（可选）"
        HAS_CONDA=0
    fi

    log_ok "Python环境检测完成"
    return 0
}

# 检测Docker
check_docker() {
    log_info "检测Docker环境..."

    if command -v docker &>/dev/null; then
        DOCKER_VER=$(docker --version 2>&1)
        echo "  Docker: $DOCKER_VER"

        # 检测Docker服务
        if docker info &>/dev/null; then
            echo "  Docker服务: 运行中"
            DOCKER_OK=1
        else
            log_warn "Docker服务未运行，尝试启动..."
            sudo systemctl start docker 2>/dev/null || true
            if docker info &>/dev/null; then
                echo "  Docker服务: 已启动"
                DOCKER_OK=1
            else
                log_warn "Docker服务启动失败，WebODM将不可用"
                DOCKER_OK=0
            fi
        fi
    else
        log_warn "Docker未安装，WebODM将不可用"
        DOCKER_OK=0
    fi

    log_ok "Docker环境检测完成"
}

# 安装Python包（带检测）
install_python_packages() {
    log_info "安装Python依赖包..."

    # PyTorch CPU
    if python3 -c "import torch" 2>/dev/null; then
        TORCH_VER=$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null)
        echo "  ✓ PyTorch已安装: $TORCH_VER"
    else
        echo "  安装PyTorch CPU版本..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu -q
        TORCH_VER=$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null)
        echo "  ✓ PyTorch安装完成: $TORCH_VER"
    fi

    # gsplat
    if python3 -c "import gsplat" 2>/dev/null; then
        GSPLAT_VER=$(python3 -c "import gsplat; print(gsplat.__version__)" 2>/dev/null || echo "installed")
        echo "  ✓ gsplat已安装: $GSPLAT_VER"
    else
        echo "  安装gsplat (3DGS核心)..."
        pip install gsplat -q
        echo "  ✓ gsplat安装完成"
    fi

    # ultralytics (YOLOv8)
    if python3 -c "import ultralytics" 2>/dev/null; then
        YOLO_VER=$(python3 -c "import ultralytics; print(ultralytics.__version__)" 2>/dev/null)
        echo "  ✓ ultralytics已安装: $YOLO_VER"
    else
        echo "  安装ultralytics (YOLOv8)..."
        pip install ultralytics -q
        echo "  ✓ ultralytics安装完成"
    fi

    # OpenCV
    if python3 -c "import cv2" 2>/dev/null; then
        CV_VER=$(python3 -c "import cv2; print(cv2.__version__)" 2>/dev/null)
        echo "  ✓ OpenCV已安装: $CV_VER"
    else
        echo "  安装OpenCV..."
        pip install opencv-python-headless -q
        echo "  ✓ OpenCV安装完成"
    fi

    # GeoPandas
    if python3 -c "import geopandas" 2>/dev/null; then
        GPD_VER=$(python3 -c "import geopandas; print(geopandas.__version__)" 2>/dev/null)
        echo "  ✓ GeoPandas已安装: $GPD_VER"
    else
        echo "  安装GeoPandas..."
        pip install geopandas shapely fiona pyproj -q
        echo "  ✓ GeoPandas安装完成"
    fi

    # trimesh
    if python3 -c "import trimesh" 2>/dev/null; then
        echo "  ✓ trimesh已安装"
    else
        echo "  安装trimesh..."
        pip install trimesh plyfile -q
        echo "  ✓ trimesh安装完成"
    fi

    # ONNX Runtime
    if python3 -c "import onnxruntime" 2>/dev/null; then
        ONNX_VER=$(python3 -c "import onnxruntime; print(onnxruntime.__version__)" 2>/dev/null)
        echo "  ✓ ONNX Runtime已安装: $ONNX_VER"
    else
        echo "  安装ONNX Runtime..."
        pip install onnxruntime -q
        echo "  ✓ ONNX Runtime安装完成"
    fi

    log_ok "Python依赖包安装完成"
}

# 安装COLMAP
install_colmap() {
    log_info "检测COLMAP..."

    if command -v colmap &>/dev/null; then
        COLMAP_VER=$(colmap --version 2>&1 | head -1 || echo "installed")
        echo "  ✓ COLMAP已安装: $COLMAP_VER"
        return 0
    fi

    echo "  安装COLMAP..."

    if [ "$HAS_CONDA" = "1" ]; then
        conda install -c conda-forge colmap -y -q
    else
        sudo apt install -y colmap
    fi

    if command -v colmap &>/dev/null; then
        echo "  ✓ COLMAP安装完成"
    else
        log_error "COLMAP安装失败"
        return 1
    fi
}

# 安装SAMv2
install_sam2() {
    log_info "检测SAMv2..."

    SAM2_DIR="${HOME}/sam2"

    if python3 -c "import sam2" 2>/dev/null; then
        echo "  ✓ SAMv2已安装"
        return 0
    fi

    if [ -d "$SAM2_DIR" ]; then
        echo "  ✓ SAMv2目录已存在"
        cd "$SAM2_DIR"
        pip install -e . -q 2>/dev/null || true
    else
        echo "  克隆SAMv2..."
        cd ~
        git clone https://github.com/facebookresearch/sam2.git -q
        cd sam2
        pip install -e . -q

        # 下载模型
        echo "  下载预训练模型..."
        mkdir -p checkpoints
        wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
            -P ./checkpoints/ 2>/dev/null || echo "    模型下载失败，请手动下载"

        echo "  ✓ SAMv2安装完成"
    fi
}

# 安装WebODM
install_webodm() {
    log_info "检测WebODM..."

    WEBODM_DIR="${HOME}/WebODM"

    if [ -d "$WEBODM_DIR" ]; then
        echo "  ✓ WebODM已存在: $WEBODM_DIR"
        return 0
    fi

    if [ "$DOCKER_OK" = "1" ]; then
        echo "  克隆WebODM..."
        cd ~
        git clone https://github.com/OpenDroneMap/WebODM.git -q
        echo "  ✓ WebODM克隆完成"
        echo "  启动命令: cd ~/WebODM && ./webodm.sh start"
    else
        log_warn "Docker不可用，跳过WebODM安装"
    fi
}

# 下载YOLO模型
download_yolo_models() {
    log_info "下载YOLO预训练模型..."

    MODEL_DIR="$PROJECT_DIR/models"
    mkdir -p "$MODEL_DIR"

    if [ -f "$MODEL_DIR/yolov8x.pt" ]; then
        echo "  ✓ yolov8x.pt已存在"
    else
        cd "$MODEL_DIR"
        wget -q https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8x.pt 2>/dev/null || \
        python3 -c "from ultralytics import YOLO; YOLO('yolov8x.pt')" 2>/dev/null
        echo "  ✓ yolov8x.pt下载完成"
    fi
}

# 验证安装
verify_installation() {
    log_info "验证安装..."

    echo ""
    echo "  [Python包验证]"

    python3 << 'PYEOF'
import sys
packages = {
    'torch': 'PyTorch',
    'gsplat': 'gsplat',
    'ultralytics': 'YOLOv8',
    'cv2': 'OpenCV',
    'geopandas': 'GeoPandas',
    'onnxruntime': 'ONNX Runtime',
    'trimesh': 'trimesh',
    'plyfile': 'plyfile'
}

for pkg, name in packages.items():
    try:
        if pkg == 'cv2':
            import cv2
            print(f"    ✓ {name}: {cv2.__version__}")
        else:
            mod = __import__(pkg)
            ver = getattr(mod, '__version__', 'installed')
            print(f"    ✓ {name}: {ver}")
    except ImportError:
        print(f"    ✗ {name}: 未安装")
PYEOF

    echo ""
    echo "  [系统工具验证]"
    command -v colmap &>/dev/null && echo "    ✓ COLMAP: $(colmap --version 2>&1 | head -1)" || echo "    ✗ COLMAP"
    command -v docker &>/dev/null && echo "    ✓ Docker: $(docker --version)" || echo "    ✗ Docker"

    echo ""
    log_ok "验证完成"
}

# 生成脚本
generate_scripts() {
    log_info "生成处理脚本..."

    SCRIPT_DIR="$PROJECT_DIR/scripts"
    mkdir -p "$SCRIPT_DIR"

    # COLMAP脚本
    cat > "$SCRIPT_DIR/run_colmap.sh" << 'EOF'
#!/bin/bash
PROJECT_DIR=${1:-"$HOME/uav3d_cpu_project"}
IMAGE_DIR="$PROJECT_DIR/data/images"
COLMAP_DIR="$PROJECT_DIR/data/colmap"

mkdir -p $COLMAP_DIR/{database,sparse}

colmap feature_extractor \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --ImageReader.camera_model OPENCV \
    --SiftExtraction.use_gpu 0 \
    --SiftExtraction.num_threads $(nproc)

colmap exhaustive_matcher \
    --database_path $COLMAP_DIR/database/database.db \
    --SiftMatching.use_gpu 0

colmap mapper \
    --database_path $COLMAP_DIR/database/database.db \
    --image_path $IMAGE_DIR \
    --output_path $COLMAP_DIR/sparse

echo "COLMAP完成: $COLMAP_DIR/sparse/0/"
EOF
    chmod +x "$SCRIPT_DIR/run_colmap.sh"

    # YOLO脚本
    cat > "$SCRIPT_DIR/run_yolo.sh" << 'EOF'
#!/bin/bash
PROJECT_DIR=${1:-"$HOME/uav3d_cpu_project"}
IMAGE_DIR="$PROJECT_DIR/data/images"
OUTPUT_DIR="$PROJECT_DIR/output/detection"

mkdir -p $OUTPUT_DIR

yolo detect predict \
    model=yolov8x.pt \
    source=$IMAGE_DIR \
    project=$OUTPUT_DIR \
    name=predict \
    save=True \
    save_txt=True \
    device=cpu

echo "YOLO检测完成: $OUTPUT_DIR/predict/"
EOF
    chmod +x "$SCRIPT_DIR/run_yolo.sh"

    # 验证脚本
    cat > "$SCRIPT_DIR/verify.sh" << 'EOF'
#!/bin/bash
PROJECT_DIR=${1:-"$HOME/uav3d_cpu_project"}

echo "验证输出文件..."
echo ""
echo "COLMAP:"
ls -la $PROJECT_DIR/data/colmap/sparse/0/ 2>/dev/null || echo "  未找到"
echo ""
echo "3DGS:"
find $PROJECT_DIR/output/3dgs -name "*.ply" 2>/dev/null | head -3
echo ""
echo "检测:"
ls $PROJECT_DIR/output/detection/predict/*.txt 2>/dev/null | wc -l
echo ""
echo "矢量:"
find $PROJECT_DIR/output/vectors -name "*.shp" 2>/dev/null
EOF
    chmod +x "$SCRIPT_DIR/verify.sh"

    echo "  ✓ 脚本已生成: $SCRIPT_DIR/"
}

# 打印总结
print_summary() {
    echo ""
    echo "=========================================="
    echo "  安装完成!"
    echo "=========================================="
    echo ""
    echo "项目目录: $PROJECT_DIR"
    echo ""
    echo "快速开始:"
    echo "  1. 准备影像数据:"
    echo "     cp /path/to/your/images/* $PROJECT_DIR/data/images/"
    echo ""
    echo "  2. 运行COLMAP位姿估计:"
    echo "     $PROJECT_DIR/scripts/run_colmap.sh"
    echo ""
    echo "  3. 运行目标检测:"
    echo "     $PROJECT_DIR/scripts/run_yolo.sh"
    echo ""
    echo "  4. 验证结果:"
    echo "     $PROJECT_DIR/scripts/verify.sh"
    echo ""
    echo "WebODM (备选三维重建):"
    echo "  cd ~/WebODM && ./webodm.sh start"
    echo "  浏览器访问: http://localhost:8000"
    echo ""
    echo "日志文件: $LOG_FILE"
    echo "=========================================="
}

# 主函数
main() {
    init
    check_system
    check_python
    check_docker
    install_python_packages
    install_colmap
    install_sam2
    install_webodm
    download_yolo_models
    verify_installation
    generate_scripts
    print_summary
}

# 执行
main "$@"
