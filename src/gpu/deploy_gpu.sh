#!/bin/bash

#===============================================================================
# 无人机影像三维重建系统 - GPU服务器部署脚本
#
# 文档编号：DEPLOY-GPU-2026-001
# 版本：V1.1
# 编制日期：2026年4月
#
# 功能：在NVIDIA GPU服务器上自动化部署完整的三维重建系统
# 部署目录：/mnt/github/map_data_processing
#===============================================================================

# 不使用 set -e，改为手动错误处理
# set -e 会导致 confirm_continue 函数返回1时脚本退出

#===============================
# 全局配置
#===============================
DEPLOY_DIR="/mnt/github/map_data_processing"
REPO_DIR="${DEPLOY_DIR}/repos"
MODEL_DIR="${DEPLOY_DIR}/models"
LOG_DIR="${DEPLOY_DIR}/logs"
ENV_NAME="uav3d"
PYTHON_VERSION="3.10"
CUDA_VERSION="11.8"
MINICONDA_VERSION="latest"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

#===============================
# 工具函数
#===============================

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

check_command() {
    command -v "$1" >/dev/null 2>&1
}

check_file() {
    [ -f "$1" ]
}

check_dir() {
    [ -d "$1" ]
}

# 检测软件是否已安装
is_installed() {
    local cmd="$1"
    local check_cmd="$2"

    if check_command "$cmd"; then
        log_info "$cmd 已安装: $($check_cmd 2>/dev/null | head -1 || echo '已安装')"
        return 0
    else
        return 1
    fi
}

# 检测Python包是否已安装（静默模式，不打印日志）
is_pip_installed() {
    local package="$1"
    pip show "$package" >/dev/null 2>&1
}

# 检测Python包并打印日志
is_pip_installed_verbose() {
    local package="$1"
    if pip show "$package" >/dev/null 2>&1; then
        local version=$(pip show "$package" 2>/dev/null | grep "Version:" | awk '{print $2}')
        log_info "Python包 $package 已安装: $version"
        return 0
    else
        return 1
    fi
}

# 检测conda环境中的包
is_conda_installed() {
    local package="$1"
    if conda list "$package" 2>/dev/null | grep -q "^$package "; then
        log_info "Conda包 $package 已安装"
        return 0
    else
        return 1
    fi
}

# 检测系统包是否已安装
is_apt_installed() {
    local package="$1"
    dpkg -l "$package" 2>/dev/null | grep -q "^ii"
}

# 等待用户确认
confirm_continue() {
    local prompt_msg="$1"
    read -p "$prompt_msg (y/n): " choice
    case "$choice" in
        y|Y|yes|YES )
            return 0
            ;;
        * )
            log_warn "用户取消操作"
            return 1
            ;;
    esac
}

# 错误处理
error_exit() {
    log_error "$1"
    exit 1
}

# 激活conda环境
activate_conda_env() {
    # 尝试多种方式激活环境
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
    fi

    # 设置PATH
    export PATH="$HOME/miniconda3/bin:$HOME/anaconda3/bin:$PATH"

    # 激活环境
    conda activate "$ENV_NAME" 2>/dev/null || {
        log_warn "无法激活conda环境 $ENV_NAME，尝试使用PATH"
        if [ -d "$HOME/miniconda3/envs/$ENV_NAME/bin" ]; then
            export PATH="$HOME/miniconda3/envs/$ENV_NAME/bin:$PATH"
        fi
    }
}

#===============================
# 系统检测
#===============================

check_system() {
    log_step "检测系统环境..."

    # 检测操作系统
    if [ -f /etc/os-release ]; then
        . /etc/os-release
        log_info "操作系统: $PRETTY_NAME"

        if [[ "$ID" != "ubuntu" ]] && [[ "$ID" != "debian" ]]; then
            log_warn "建议使用 Ubuntu 22.04 LTS，当前系统可能存在兼容性问题"
        fi
    else
        log_error "无法检测操作系统"
        exit 1
    fi

    # 检测是否为root用户
    if [ "$EUID" -eq 0 ]; then
        log_warn "检测到以root用户运行，建议使用普通用户"
    fi
}

check_gpu() {
    log_step "检测GPU环境..."

    if check_command nvidia-smi; then
        log_info "NVIDIA驱动已安装"
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

        # 检测GPU数量
        local gpu_count=$(nvidia-smi -L 2>/dev/null | wc -l)
        log_info "检测到 $gpu_count 个GPU设备"

        # 检测显存是否足够（建议24GB+）
        local vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
        if [ -n "$vram" ] && [ "$vram" -lt 20000 ]; then
            log_warn "显存低于20GB，3DGS训练可能遇到内存问题"
        fi

        return 0
    else
        log_error "未检测到NVIDIA GPU或驱动未安装"
        log_warn "请先安装NVIDIA驱动: sudo apt install -y nvidia-driver-535"
        return 1
    fi
}

check_cuda() {
    log_step "检测CUDA环境..."

    if check_command nvcc; then
        local cuda_ver=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1)
        log_info "CUDA版本: $cuda_ver"

        if [[ "$cuda_ver" == "11.8"* ]] || [[ "$cuda_ver" == "12."* ]]; then
            log_info "CUDA版本符合要求"
            return 0
        else
            log_warn "CUDA版本不是11.8或12.x，可能存在兼容性问题"
            return 0
        fi
    else
        log_warn "未检测到CUDA，将尝试安装"
        return 1
    fi
}

#===============================
# 基础环境安装
#===============================

install_system_deps() {
    log_step "安装系统依赖..."

    local deps=(
        git
        cmake
        build-essential
        wget
        curl
        ca-certificates
        gnupg
        lsb-release
        software-properties-common
        libgl1-mesa-glx
        libglib2.0-0
        libsm6
        libxext6
        libxrender-dev
        libgomp1
    )

    # COLMAP依赖
    local colmap_deps=(
        libboost-program-options-dev
        libboost-filesystem-dev
        libboost-graph-dev
        libboost-system-dev
        libboost-test-dev
        libeigen3-dev
        libsuitesparse-dev
        libcgal-dev
        libfreeimage-dev
        libmetis-dev
        libgoogle-glog-dev
        libgflags-dev
        libglew-dev
        libflann-dev
    )

    # GIS工具依赖（可选）
    local gis_deps=(
        gdal-bin
        python3-gdal
        libgdal-dev
    )

    log_info "更新系统包索引..."
    sudo apt update

    # 检查并安装基础依赖
    for dep in "${deps[@]}"; do
        if ! is_apt_installed "$dep"; then
            log_info "安装 $dep..."
            sudo apt install -y "$dep" || log_warn "安装 $dep 失败，继续..."
        else
            log_info "$dep 已安装"
        fi
    done

    # 安装COLMAP编译依赖
    for dep in "${colmap_deps[@]}"; do
        if ! is_apt_installed "$dep"; then
            log_info "安装 $dep..."
            sudo apt install -y "$dep" || log_warn "安装 $dep 失败，继续..."
        else
            log_info "$dep 已安装"
        fi
    done

    # 安装验证工具（可选）
    log_info "检查验证工具..."
    for dep in "${gis_deps[@]}"; do
        if ! is_apt_installed "$dep"; then
            log_info "安装 $dep..."
            sudo apt install -y "$dep" 2>/dev/null || log_warn "无法安装 $dep，跳过"
        else
            log_info "$dep 已安装"
        fi
    done

    # 安装可选的可视化工具
    if ! is_apt_installed "cloudcompare"; then
        sudo apt install -y cloudcompare 2>/dev/null || log_warn "cloudcompare 安装失败，跳过"
    fi
    if ! is_apt_installed "meshlab"; then
        sudo apt install -y meshlab 2>/dev/null || log_warn "meshlab 安装失败，跳过"
    fi

    log_info "系统依赖安装完成"
}

install_nvidia_driver() {
    log_step "检查NVIDIA驱动..."

    if check_command nvidia-smi; then
        log_info "NVIDIA驱动已安装，跳过"
        return 0
    fi

    log_info "安装NVIDIA驱动..."
    sudo apt install -y nvidia-driver-535 || {
        log_error "NVIDIA驱动安装失败"
        return 1
    }

    log_warn "NVIDIA驱动安装完成，需要重启系统才能生效"
    if confirm_continue "是否立即重启系统？"; then
        sudo reboot
    else
        log_warn "请稍后手动重启系统: sudo reboot"
        exit 0
    fi
}

install_cuda() {
    log_step "安装CUDA $CUDA_VERSION..."

    if check_command nvcc; then
        local current_version=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1)
        if [[ "$current_version" == "$CUDA_VERSION"* ]]; then
            log_info "CUDA $CUDA_VERSION 已安装，跳过"
            return 0
        fi
    fi

    # 安装CUDA 11.8
    log_info "添加CUDA仓库..."

    # 下载pin文件
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin -O /tmp/cuda-ubuntu2204.pin || {
        log_error "下载CUDA pin文件失败"
        return 1
    }
    sudo mv /tmp/cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600

    # 添加CUDA仓库（不使用已废弃的apt-key）
    # 使用新的方式添加GPG密钥
    sudo install -m 0755 -d /etc/apt/keyrings
    wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/3bf863cc.pub -O /tmp/cuda_pubkey.pub || {
        # 备用方式
        curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/3bf863cc.pub | sudo gpg --dearmor -o /etc/apt/keyrings/cuda-archive-keyring.gpg
    }

    if [ -f /tmp/cuda_pubkey.pub ]; then
        sudo gpg --dearmor -o /etc/apt/keyrings/cuda-archive-keyring.gpg < /tmp/cuda_pubkey.pub
    fi

    # 添加仓库源
    echo "deb [signed-by=/etc/apt/keyrings/cuda-archive-keyring.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/ /" | \
        sudo tee /etc/apt/sources.list.d/cuda.list

    sudo apt update

    log_info "安装CUDA包..."
    sudo apt install -y cuda-11-8 cuda-11-8-dev || {
        log_error "CUDA安装失败"
        return 1
    }

    # 配置环境变量
    if ! grep -q "cuda-11.8" ~/.bashrc; then
        log_info "配置CUDA环境变量..."
        echo '' >> ~/.bashrc
        echo '# CUDA 11.8' >> ~/.bashrc
        echo 'export PATH=/usr/local/cuda-11.8/bin:$PATH' >> ~/.bashrc
        echo 'export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
    fi

    # 立即生效
    export PATH=/usr/local/cuda-11.8/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH

    # 安装cuDNN
    log_info "安装cuDNN..."
    sudo apt install -y cudnn8-cuda11 2>/dev/null || log_warn "cuDNN安装可能需要手动处理"

    log_info "CUDA安装完成"
}

install_miniconda() {
    log_step "安装Miniconda..."

    # 检测conda是否已安装
    if check_command conda; then
        log_info "Conda已安装: $(conda --version)"
        return 0
    fi

    # 检查现有安装
    if [ -d "$HOME/miniconda3" ]; then
        log_info "Miniconda目录已存在，配置环境变量..."
        export PATH="$HOME/miniconda3/bin:$PATH"
        if check_command conda; then
            return 0
        fi
    fi

    log_info "下载Miniconda安装包..."
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-${MINICONDA_VERSION}-Linux-x86_64.sh -O /tmp/miniconda.sh || {
        log_error "Miniconda下载失败"
        return 1
    }

    log_info "安装Miniconda..."
    bash /tmp/miniconda.sh -b -p $HOME/miniconda3

    # 配置环境变量
    export PATH="$HOME/miniconda3/bin:$PATH"

    # 初始化conda
    $HOME/miniconda3/bin/conda init bash

    # 清理
    rm -f /tmp/miniconda.sh

    log_info "Miniconda安装完成: $(conda --version)"
}

create_conda_env() {
    log_step "创建Python环境..."

    # 确保conda可用
    if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    fi
    export PATH="$HOME/miniconda3/bin:$PATH"

    # 检查环境是否已存在
    if conda env list 2>/dev/null | grep -q "^${ENV_NAME} "; then
        log_info "Conda环境 '$ENV_NAME' 已存在"

        if confirm_continue "是否删除并重新创建环境？"; then
            log_info "删除现有环境..."
            conda deactivate 2>/dev/null || true
            conda env remove -n $ENV_NAME -y
        else
            log_info "使用现有环境"
            activate_conda_env
            return 0
        fi
    fi

    log_info "创建Python $PYTHON_VERSION 环境（使用 conda-forge，避免 defaults ToS 阻塞）..."
    if ! conda create --override-channels -c conda-forge -n "$ENV_NAME" "python=$PYTHON_VERSION" -y; then
        log_warn "使用 conda-forge 创建环境失败，尝试自动接受 defaults 频道 ToS 后重试..."

        if conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 && \
           conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1; then
            conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" -y || {
                log_error "创建conda环境失败"
                return 1
            }
        else
            log_error "创建conda环境失败（conda-forge失败，且无法自动处理defaults频道ToS）"
            return 1
        fi
    fi

    activate_conda_env
    log_info "Python环境创建完成: $(python --version)"
}

install_pytorch() {
    log_step "安装PyTorch..."

    activate_conda_env

    if is_pip_installed_verbose "torch"; then
        # 检查CUDA支持
        local cuda_available=$(python -c "import torch; print(torch.cuda.is_available())" 2>/dev/null)
        if [ "$cuda_available" = "True" ]; then
            log_info "PyTorch已正确安装并支持CUDA"
            return 0
        else
            log_warn "PyTorch已安装但不支持CUDA，将重新安装"
            pip uninstall -y torch torchvision torchaudio
        fi
    fi

    log_info "安装PyTorch (CUDA $CUDA_VERSION)..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 || {
        log_error "PyTorch安装失败"
        return 1
    }

    # 验证安装
    python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
    log_info "PyTorch安装完成"
}

#===============================
# 核心组件安装
#===============================

install_colmap() {
    log_step "安装COLMAP..."

    activate_conda_env

    if is_conda_installed "colmap"; then
        return 0
    fi

    log_info "通过Conda安装COLMAP..."
    conda install --override-channels -c conda-forge colmap -y || {
        log_warn "Conda安装COLMAP失败，尝试其他方式..."
        # 如果conda安装失败，检查系统是否已有
        if check_command colmap; then
            log_info "系统中已有COLMAP"
        else
            log_warn "COLMAP安装失败，请手动安装"
        fi
    }

    # 验证
    if check_command colmap; then
        colmap help >/dev/null 2>&1 || log_warn "COLMAP命令检测失败，但可能已安装"
        log_info "COLMAP安装完成"
    else
        log_warn "COLMAP可能未正确安装，请检查"
    fi
}

install_3dgs() {
    log_step "安装3DGS (Gaussian Splatting)..."

    activate_conda_env

    local repo_path="${REPO_DIR}/gaussian-splatting"

    # 检查是否已安装CUDA扩展
    if python -c "from diff_gaussian_rasterization import GaussianRasterizationSettings; print('OK')" 2>/dev/null; then
        log_info "3DGS CUDA扩展已安装"
        return 0
    fi

    log_info "克隆3DGS仓库..."
    mkdir -p $REPO_DIR

    if [ ! -d "$repo_path" ]; then
        git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git "$repo_path" || {
            log_error "克隆3DGS仓库失败"
            return 1
        }
    else
        log_info "仓库已存在，更新..."
        cd "$repo_path"
        git pull || log_warn "更新失败，使用现有代码"
    fi

    cd "$repo_path"

    log_info "安装Python依赖..."
    pip install -r requirements.txt || log_warn "部分依赖安装失败，继续..."

    log_info "编译CUDA扩展（可能需要较长时间）..."

    # 确保CUDA环境变量正确
    if [ -d "/usr/local/cuda-11.8" ]; then
        export PATH=/usr/local/cuda-11.8/bin:$PATH
        export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH
    fi

    pip install submodules/diff-gaussian-rasterization || {
        log_error "编译diff-gaussian-rasterization失败"
        return 1
    }
    pip install submodules/simple-knn || {
        log_error "编译simple-knn失败"
        return 1
    }

    # 验证
    python -c "from diff_gaussian_rasterization import GaussianRasterizationSettings; print('3DGS安装成功')"
    log_info "3DGS安装完成"
}

install_gsplat() {
    log_step "安装gsplat..."

    activate_conda_env

    if is_pip_installed_verbose "gsplat"; then
        return 0
    fi

    pip install gsplat || {
        log_error "gsplat安装失败"
        return 1
    }

    python -c "import gsplat; print(f'gsplat version: {gsplat.__version__}')"
    log_info "gsplat安装完成"
}

install_sugar() {
    log_step "安装SuGaR..."

    activate_conda_env

    local repo_path="${REPO_DIR}/SuGaR"

    if python -c "from sugar_scene.gaussian_model import GaussianModel" 2>/dev/null; then
        log_info "SuGaR已安装"
        return 0
    fi

    log_info "克隆SuGaR仓库..."
    mkdir -p $REPO_DIR

    if [ ! -d "$repo_path" ]; then
        git clone https://github.com/Anttwo/SuGaR.git "$repo_path" || {
            log_warn "克隆SuGaR仓库失败，跳过"
            return 0
        }
    else
        cd "$repo_path"
        git pull || log_warn "更新失败，使用现有代码"
    fi

    cd "$repo_path"

    log_info "安装依赖..."
    pip install -r requirements.txt 2>/dev/null || log_warn "部分依赖安装失败"

    log_info "安装pytorch3d..."
    pip install git+https://github.com/facebookresearch/pytorch3d.git@stable 2>/dev/null || {
        log_warn "pytorch3d安装失败，尝试fvcore方式..."
        pip install fvcore iopath
        pip install --no-index --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git@stable 2>/dev/null || \
            log_warn "pytorch3d安装失败，SuGaR可能无法正常使用"
    }

    # 验证
    if python -c "from sugar_scene.gaussian_model import GaussianModel" 2>/dev/null; then
        log_info "SuGaR安装完成"
    else
        log_warn "SuGaR安装可能不完整"
    fi
}

install_gaussian_grouping() {
    log_step "安装gaussian-grouping..."

    activate_conda_env

    local repo_path="${REPO_DIR}/gaussian-grouping"

    if [ -d "$repo_path" ] && [ -f "$repo_path/train.py" ]; then
        log_info "gaussian-grouping已存在"
        return 0
    fi

    log_info "克隆gaussian-grouping仓库..."
    mkdir -p $REPO_DIR

    if [ ! -d "$repo_path" ]; then
        git clone https://github.com/lkeab/gaussian-grouping.git "$repo_path" || {
            log_warn "克隆gaussian-grouping仓库失败，跳过"
            return 0
        }
    else
        cd "$repo_path"
        git pull || log_warn "更新失败，使用现有代码"
    fi

    cd "$repo_path"
    pip install -r requirements.txt 2>/dev/null || log_warn "部分依赖安装失败"

    log_info "gaussian-grouping安装完成"
}

install_tsgaussian() {
    log_step "安装TSGaussian..."

    activate_conda_env

    local repo_path="${REPO_DIR}/TSGaussian"

    if [ -d "$repo_path" ] && [ -f "$repo_path/train.py" ]; then
        log_info "TSGaussian已存在"
        return 0
    fi

    log_info "克隆TSGaussian仓库..."
    mkdir -p $REPO_DIR

    if [ ! -d "$repo_path" ]; then
        git clone https://github.com/leon2000-ai/TSGaussian.git "$repo_path" || {
            log_warn "克隆TSGaussian仓库失败，跳过"
            return 0
        }
    else
        cd "$repo_path"
        git pull || log_warn "更新失败，使用现有代码"
    fi

    cd "$repo_path"

    if [ -f "requirements.txt" ]; then
        pip install -r requirements.txt 2>/dev/null || log_warn "部分依赖安装失败"
    fi

    log_info "TSGaussian安装完成"
}

install_yolo_world() {
    log_step "安装YOLO-World..."

    activate_conda_env

    local repo_path="${REPO_DIR}/YOLO-World"

    if [ -d "$repo_path" ] && [ -f "$repo_path/demo.py" ]; then
        log_info "YOLO-World已存在"
        return 0
    fi

    log_info "克隆YOLO-World仓库..."
    mkdir -p $REPO_DIR

    if [ ! -d "$repo_path" ]; then
        git clone https://github.com/AILab-CVC/YOLO-World.git "$repo_path" || {
            log_warn "克隆YOLO-World仓库失败，跳过"
            return 0
        }
    else
        cd "$repo_path"
        git pull || log_warn "更新失败，使用现有代码"
    fi

    cd "$repo_path"
    pip install -r requirements.txt 2>/dev/null || log_warn "部分依赖安装失败"

    # 下载预训练权重（可选）
    mkdir -p weights
    log_info "下载预训练权重（可选，可能需要较长时间）..."
    pip install huggingface_hub -q
    python -c "from huggingface_hub import hf_hub_download; hf_hub_download('AILab-CVC/YOLO-World', 'yolo_world_v2_xv2l.model', local_dir='./weights')" 2>/dev/null || \
        log_warn "权重下载失败，请手动下载"

    log_info "YOLO-World安装完成"
}

install_yolov8() {
    log_step "安装YOLOv8..."

    activate_conda_env

    if is_pip_installed_verbose "ultralytics"; then
        yolo version 2>/dev/null || true
        return 0
    fi

    pip install ultralytics || {
        log_error "YOLOv8安装失败"
        return 1
    }

    # 验证
    yolo version
    log_info "YOLOv8安装完成"
}

install_sam2() {
    log_step "安装SAMv2..."

    activate_conda_env

    local repo_path="${REPO_DIR}/sam2"
    local home_sam2_path="${HOME}/sam2"

    if python -c "from sam2.build_sam import build_sam2" 2>/dev/null; then
        log_info "SAMv2已安装"
        return 0
    fi

    log_info "克隆SAMv2仓库..."
    mkdir -p $REPO_DIR

    if [ ! -d "$repo_path" ]; then
        git clone https://github.com/facebookresearch/sam2.git "$repo_path" || {
            log_error "克隆SAMv2仓库失败"
            return 1
        }
    else
        cd "$repo_path"
        git pull || log_warn "更新失败，使用现有代码"
    fi

    cd "$repo_path"

    log_info "安装SAMv2..."
    pip install -e . || {
        log_error "SAMv2安装失败"
        return 1
    }

    # 下载预训练模型
    log_info "下载SAMv2预训练模型..."
    mkdir -p checkpoints
    wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -P ./checkpoints/ 2>/dev/null || \
        log_warn "large模型下载失败，尝试下载tiny模型"

    if [ ! -f "./checkpoints/sam2.1_hiera_large.pt" ]; then
        wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -P ./checkpoints/ 2>/dev/null || \
            log_warn "tiny模型下载失败，请手动下载SAM2检查点"
    fi

    # 与业务脚本兼容：脚本默认从 ~/sam2/checkpoints 读取模型
    if [ ! -e "$home_sam2_path" ]; then
        ln -s "$repo_path" "$home_sam2_path" 2>/dev/null || true
    fi

    mkdir -p "$home_sam2_path/checkpoints"
    if [ -f "./checkpoints/sam2.1_hiera_large.pt" ] && [ ! -f "$home_sam2_path/checkpoints/sam2.1_hiera_large.pt" ]; then
        cp "./checkpoints/sam2.1_hiera_large.pt" "$home_sam2_path/checkpoints/"
    fi
    if [ -f "./checkpoints/sam2.1_hiera_tiny.pt" ] && [ ! -f "$home_sam2_path/checkpoints/sam2.1_hiera_tiny.pt" ]; then
        cp "./checkpoints/sam2.1_hiera_tiny.pt" "$home_sam2_path/checkpoints/"
    fi

    # 验证
    python -c "from sam2.build_sam import build_sam2; print('SAMv2安装成功')"
    log_info "SAMv2安装完成"
}

install_webodm() {
    log_step "安装WebODM (备选方案)..."

    # WebODM需要Docker
    if ! check_command docker; then
        log_info "安装Docker..."
        curl -fsSL https://get.docker.com | sudo sh || {
            log_warn "Docker安装失败，跳过WebODM"
            return 0
        }
        sudo usermod -aG docker $USER
        log_warn "Docker组已添加，可能需要重新登录或执行: newgrp docker"
    fi

    local repo_path="${REPO_DIR}/WebODM"

    if [ -d "$repo_path" ]; then
        log_info "WebODM已存在"
        return 0
    fi

    log_info "克隆WebODM仓库..."
    mkdir -p $REPO_DIR
    git clone https://github.com/OpenDroneMap/WebODM.git "$repo_path" || {
        log_warn "克隆WebODM仓库失败，跳过"
        return 0
    }

    log_info "WebODM安装完成"
    log_info "启动WebODM: cd $repo_path && ./webodm.sh start"
}

#===============================
# Python库安装
#===============================

install_python_libs() {
    log_step "安装Python库..."

    activate_conda_env

    # 矢量处理库
    log_info "安装矢量处理库..."
    pip install geopandas shapely fiona pyproj 2>/dev/null || log_warn "部分矢量处理库安装失败"

    # 图像处理库
    log_info "安装图像处理库..."
    pip install opencv-python pillow imageio scikit-image 2>/dev/null || log_warn "部分图像处理库安装失败"

    # 3D处理库
    log_info "安装3D处理库..."
    pip install trimesh plyfile pyvista open3d 2>/dev/null || log_warn "部分3D处理库安装失败"

    # 科学计算库（通常已安装）
    log_info "安装科学计算库..."
    pip install numpy scipy pandas matplotlib 2>/dev/null || log_warn "部分科学计算库安装失败"

    # 其他工具
    log_info "安装其他工具..."
    pip install tqdm ipython jupyter omegaconf hydra-core 2>/dev/null || log_warn "部分工具安装失败"

    # 验证
    local check_libs=(
        "geopandas"
        "cv2:opencv-python"
        "trimesh"
        "numpy"
    )

    log_info "验证Python库安装..."
    for lib in "${check_libs[@]}"; do
        local import_name="${lib%%:*}"
        local display_name="${lib##*:}"
        [ "$import_name" = "$display_name" ] && display_name="$import_name"

        if python -c "import $import_name" 2>/dev/null; then
            log_info "$display_name ✓"
        else
            log_warn "$display_name ✗"
        fi
    done

    log_info "Python库安装完成"
}

#===============================
# 目录结构创建
#===============================

create_directories() {
    log_step "创建项目目录结构..."

    mkdir -p "$DEPLOY_DIR"/{data,output,models,logs,scripts}
    mkdir -p "$DEPLOY_DIR"/data/{images,colmap,results}
    mkdir -p "$DEPLOY_DIR"/output/{3dgs,mesh,detection,segmentation,vectors,verification}
    mkdir -p "$REPO_DIR"
    mkdir -p "$MODEL_DIR"
    mkdir -p "$LOG_DIR"

    log_info "目录结构创建完成:"
    if check_command tree; then
        tree -L 2 "$DEPLOY_DIR" 2>/dev/null || ls -la "$DEPLOY_DIR"
    else
        ls -la "$DEPLOY_DIR"
    fi
}

#===============================
# 验证安装
#===============================

verify_installation() {
    log_step "验证安装..."

    activate_conda_env

    local report_file="${LOG_DIR}/verification_report.txt"
    mkdir -p "$LOG_DIR"

    {
        echo "=========================================="
        echo "  无人机影像三维重建系统 - 安装验证报告"
        echo "  时间: $(date)"
        echo "=========================================="
        echo ""

        # 系统验证
        echo "[系统环境]"
        echo "操作系统: $(lsb_release -d 2>/dev/null | cut -f2 || echo '未知')"
        if check_command nvidia-smi; then
            echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
            echo "Driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
        else
            echo "GPU: 未检测到"
        fi
        echo ""

        # CUDA验证
        echo "[CUDA环境]"
        if check_command nvcc; then
            nvcc --version | grep "release"
        else
            echo "CUDA: 未安装"
        fi
        echo ""

        # Python验证
        echo "[Python环境]"
        echo "Python: $(python --version 2>&1)"
        echo "Conda环境: $ENV_NAME"
        echo ""

        # PyTorch验证
        echo "[PyTorch]"
        python -c "import torch; print(f'版本: {torch.__version__}'); print(f'CUDA支持: {torch.cuda.is_available()}'); print(f'GPU数量: {torch.cuda.device_count()}')" 2>/dev/null || echo "PyTorch: 未正确安装"
        echo ""

        # 核心组件验证
        echo "[核心组件]"

        echo -n "COLMAP: "
        if check_command colmap; then
            colmap help >/dev/null 2>&1 && echo "已安装"
        else
            echo "未安装"
        fi

        echo -n "3DGS: "
        python -c "from diff_gaussian_rasterization import GaussianRasterizationSettings; print('已安装')" 2>/dev/null || echo "未安装"

        echo -n "gsplat: "
        python -c "import gsplat; print(f'v{gsplat.__version__}')" 2>/dev/null || echo "未安装"

        echo -n "SuGaR: "
        python -c "from sugar_scene.gaussian_model import GaussianModel; print('已安装')" 2>/dev/null || echo "未安装"

        echo -n "YOLOv8: "
        yolo version 2>/dev/null || echo "未安装"

        echo -n "SAMv2: "
        python -c "from sam2.build_sam import build_sam2; print('已安装')" 2>/dev/null || echo "未安装"

        echo -n "GeoPandas: "
        python -c "import geopandas; print(f'v{geopandas.__version__}')" 2>/dev/null || echo "未安装"

        echo -n "OpenCV: "
        python -c "import cv2; print(f'v{cv2.__version__}')" 2>/dev/null || echo "未安装"

        echo ""
        echo "=========================================="
        echo "  验证完成"
        echo "=========================================="
    } | tee "$report_file"

    log_info "验证报告已保存: $report_file"
}

#===============================
# 生成配置文件
#===============================

generate_config() {
    log_step "生成配置文件..."

    local config_file="${DEPLOY_DIR}/config.env"

    cat > "$config_file" << EOF
# 无人机影像三维重建系统配置文件
# 生成时间: $(date)

# 项目目录
export PROJECT_DIR="${DEPLOY_DIR}"
export REPO_DIR="${REPO_DIR}"
export MODEL_DIR="${MODEL_DIR}"
export LOG_DIR="${LOG_DIR}"

# Conda环境
export CONDA_ENV="${ENV_NAME}"

# 数据目录
export DATA_DIR="\${PROJECT_DIR}/data"
export OUTPUT_DIR="\${PROJECT_DIR}/output"
export IMAGE_DIR="\${DATA_DIR}/images"
export COLMAP_DIR="\${DATA_DIR}/colmap"

# 模型路径
export SAM_CHECKPOINT="\${REPO_DIR}/sam2/checkpoints/sam2.1_hiera_large.pt"
export YOLO_WORLD_WEIGHTS="\${REPO_DIR}/YOLO-World/weights"

# CUDA路径
export PATH=/usr/local/cuda-11.8/bin:\$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:\$LD_LIBRARY_PATH

# 启动命令
# source ~/.bashrc
# conda activate ${ENV_NAME}
EOF

    log_info "配置文件已生成: $config_file"
}

#===============================
# 主安装流程
#===============================

main() {
    clear

    echo "=========================================="
    echo "  无人机影像三维重建系统 - GPU部署脚本"
    echo "  版本: V1.1"
    echo "  部署目录: $DEPLOY_DIR"
    echo "=========================================="
    echo ""

    # 创建目录
    create_directories

    # 系统检测
    check_system

    if ! check_gpu; then
        if ! confirm_continue "GPU检测失败，是否继续安装？"; then
            exit 1
        fi
    fi

    # 基础环境
    install_system_deps

    if ! install_nvidia_driver; then
        log_warn "NVIDIA驱动安装跳过或失败"
    fi

    if ! install_cuda; then
        log_warn "CUDA安装跳过或失败"
    fi

    if ! install_miniconda; then
        error_exit "Miniconda安装失败，无法继续"
    fi

    if ! create_conda_env; then
        error_exit "Python环境创建失败，无法继续"
    fi

    if ! install_pytorch; then
        error_exit "PyTorch安装失败，无法继续"
    fi

    # 核心组件
    install_colmap
    install_3dgs
    install_gsplat
    install_sugar
    install_gaussian_grouping
    install_tsgaussian
    install_yolo_world
    install_yolov8
    install_sam2
    install_webodm

    # Python库
    install_python_libs

    # 验证和配置
    verify_installation
    generate_config

    echo ""
    echo "=========================================="
    echo "  部署完成！"
    echo ""
    echo "  激活环境命令:"
    echo "    source ~/.bashrc"
    echo "    conda activate $ENV_NAME"
    echo ""
    echo "  配置文件: ${DEPLOY_DIR}/config.env"
    echo "  验证报告: ${LOG_DIR}/verification_report.txt"
    echo ""
    echo "  项目仓库目录: $REPO_DIR"
    echo "=========================================="
}

# 执行主程序
main "$@"
