#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
用法:
  bash map_3d/src/gpu/run_gpu_pipeline.sh --image-dir <路径> [--output-dir <路径>] [--iterations 7000] [--gpu-id 0] [--mode vr|basic] [--from-step 1] [--to-step 11]

参数:
  --image-dir   输入图片目录（必填）
  --output-dir  输出根目录（可选）；未指定时默认取 image-dir 的上一级目录下的 output
  --iterations  3DGS 训练迭代数，默认 7000
  --gpu-id      GPU 序号，默认 0
  --mode        流程模式，默认 vr
                vr:   使用 04_rec_building_segmentation_VR.py + 05_generate_vectors_VR.py
                basic:使用 04_rec_building_segmentation.py + 05_generate_vectors.py
  --from-step   起始步骤编号，默认 1
  --to-step     结束步骤编号，默认 11

步骤编号:
  1: COLMAP GPU 重建
  2: 3DGS 训练
  3: YOLO 建筑检测
  4: SAM 分割（按 mode 自动选 vr/basic 版本）
  5: 矢量化（按 mode 自动选 vr/basic 版本）
  6: Gaussian 实例分组
  7: Mesh 提取
  8: 对象注册表构建
  9: 对象属性计算
 10: 对象质量评估
 11: 对象足迹生成
EOF
}

IMAGE_DIR=""
OUTPUT_DIR=""
ITERATIONS=7000
GPU_ID=0
MODE="vr"
FROM_STEP=1
TO_STEP=11

resolve_path() {
    python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}

derive_output_root() {
    python3 -c 'import pathlib, sys; path = pathlib.Path(sys.argv[1]).expanduser().resolve(); parent = path.parent; print(parent / "output" if parent != path else path / "output")' "$1"
}

join_path() {
    python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]) / sys.argv[2])' "$1" "$2"
}

ensure_parent_dir_exists() {
    local target_path="$1"
    local parent_dir
    parent_dir="$(dirname "$target_path")"
    if [[ ! -d "$parent_dir" ]]; then
        echo "错误: 上级目录不存在: $parent_dir"
        exit 1
    fi
}

normalize_output_dir() {
    local raw_output_dir="$1"
    if [[ -n "$raw_output_dir" ]]; then
        ensure_parent_dir_exists "$raw_output_dir"
        resolve_path "$raw_output_dir"
        return
    fi
    derive_output_root "$IMAGE_DIR"
}

export_pipeline_dirs() {
    OUTPUT_DIR="$(normalize_output_dir "$OUTPUT_DIR")"
    PROJECT_DIR="$(join_path "$OUTPUT_DIR" "gpu_project")"
    COLMAP_DIR="$(join_path "$OUTPUT_DIR" "colmap")"
    GAUSSIAN_DIR="$(join_path "$OUTPUT_DIR" "3dgs")"
    DETECTION_DIR="$(join_path "$OUTPUT_DIR" "detection")"
    SEGMENTATION_DIR="$(join_path "$OUTPUT_DIR" "segmentation")"
    VECTORS_DIR="$(join_path "$OUTPUT_DIR" "vectors")"
    GROUPING_DIR="$(join_path "$OUTPUT_DIR" "grouping")"
    MESH_DIR="$(join_path "$OUTPUT_DIR" "mesh")"
    TWIN_DIR="$(join_path "$OUTPUT_DIR" "twin")"

    export OUTPUT_DIR PROJECT_DIR COLMAP_DIR GAUSSIAN_DIR DETECTION_DIR
    export SEGMENTATION_DIR VECTORS_DIR GROUPING_DIR MESH_DIR TWIN_DIR
}

print_pipeline_dirs() {
    echo "输入图片目录: $UAV_IMAGE_DIR"
    echo "输出根目录: $OUTPUT_DIR"
    echo "PROJECT_DIR: $PROJECT_DIR"
    echo "COLMAP_DIR: $COLMAP_DIR"
    echo "GAUSSIAN_DIR: $GAUSSIAN_DIR"
    echo "DETECTION_DIR: $DETECTION_DIR"
    echo "SEGMENTATION_DIR: $SEGMENTATION_DIR"
    echo "VECTORS_DIR: $VECTORS_DIR"
    echo "GROUPING_DIR: $GROUPING_DIR"
    echo "MESH_DIR: $MESH_DIR"
    echo "TWIN_DIR: $TWIN_DIR"
}


while [[ $# -gt 0 ]]; do
    case "$1" in
        --image-dir)
            IMAGE_DIR="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --iterations)
            ITERATIONS="$2"
            shift 2
            ;;
        --gpu-id)
            GPU_ID="$2"
            shift 2
            ;;
        --mode)
            MODE="$2"
            shift 2
            ;;
        --from-step)
            FROM_STEP="$2"
            shift 2
            ;;
        --to-step)
            TO_STEP="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            usage
            exit 1
            ;;
    esac
done

if [[ -z "$IMAGE_DIR" ]]; then
    echo "错误: --image-dir 是必填参数"
    usage
    exit 1
fi

if [[ ! -d "$IMAGE_DIR" ]]; then
    echo "错误: 输入图片目录不存在: $IMAGE_DIR"
    exit 1
fi

if [[ "$MODE" != "vr" && "$MODE" != "basic" ]]; then
    echo "错误: --mode 仅支持 vr 或 basic"
    exit 1
fi

if ! [[ "$FROM_STEP" =~ ^[0-9]+$ && "$TO_STEP" =~ ^[0-9]+$ ]]; then
    echo "错误: --from-step 和 --to-step 必须是整数"
    exit 1
fi

if (( FROM_STEP < 1 || TO_STEP > 11 || FROM_STEP > TO_STEP )); then
    echo "错误: 步骤范围非法，请满足 1 <= from-step <= to-step <= 11"
    exit 1
fi

run_step() {
    local step_name="$1"
    shift
    echo ""
    echo "============================================================"
    echo "[STEP] $step_name"
    echo "============================================================"
    "$@"
}

run_step_if_selected() {
    local step_id="$1"
    local step_name="$2"
    shift 2

    if (( step_id >= FROM_STEP && step_id <= TO_STEP )); then
        run_step "$step_name" "$@"
    else
        echo "[SKIP] Step $step_id: $step_name"
    fi
}

IMAGE_DIR="$(resolve_path "$IMAGE_DIR")"

export UAV_IMAGE_DIR="$IMAGE_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export_pipeline_dirs

print_pipeline_dirs
echo "GPU: $GPU_ID"
echo "3DGS 迭代: $ITERATIONS"
echo "模式: $MODE"
echo "步骤范围: $FROM_STEP -> $TO_STEP"

run_step_if_selected 1 "COLMAP GPU 重建" bash "$SCRIPT_DIR/01_colman_v2.sh"
run_step_if_selected 2 "3DGS 训练（官方 gaussian-splatting）" python "$SCRIPT_DIR/02_train_gsplat_v3.py" --iterations "$ITERATIONS" --gpu-id "$GPU_ID"
run_step_if_selected 3 "YOLO 建筑检测" bash "$SCRIPT_DIR/03_rec_building_yolo.sh"

if [[ "$MODE" == "vr" ]]; then
    run_step_if_selected 4 "SAM 分割（VR）" python "$SCRIPT_DIR/04_rec_building_segmentation_VR.py"
    run_step_if_selected 5 "矢量化（VR）" python "$SCRIPT_DIR/05_generate_vectors_VR.py"
else
    run_step_if_selected 4 "SAM 分割（基础）" python "$SCRIPT_DIR/04_rec_building_segmentation.py"
    run_step_if_selected 5 "矢量化（基础）" python "$SCRIPT_DIR/05_generate_vectors.py"
fi

run_step_if_selected 6 "Gaussian 实例分组" python "$SCRIPT_DIR/06_gaussian_grouping.py"
run_step_if_selected 7 "Mesh 提取" python "$SCRIPT_DIR/07_extract_mesh.py"
run_step_if_selected 8 "对象注册表构建" python "$SCRIPT_DIR/08_build_object_registry.py"
run_step_if_selected 9 "对象属性计算" python "$SCRIPT_DIR/09_compute_object_attributes.py"
run_step_if_selected 10 "对象质量评估" python "$SCRIPT_DIR/10_evaluate_object_quality.py"
run_step_if_selected 11 "对象足迹生成" python "$SCRIPT_DIR/11_generate_object_footprints.py"

echo ""
echo "============================================================"
echo "GPU 全流程执行完成"
echo "============================================================"
