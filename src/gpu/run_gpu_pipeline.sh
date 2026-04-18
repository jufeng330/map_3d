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
  --clean-step-outputs  每步执行前是否清理该步输出（1/0，默认 1）

步骤编号:
  1: COLMAP GPU 重建
  2: 3DGS 训练
  3: YOLO 目标检测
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
CLEAN_STEP_OUTPUTS=1

resolve_path() {
    python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}

derive_output_root() {
    python3 -c 'import pathlib, sys; path = pathlib.Path(sys.argv[1]).expanduser().resolve(); parent = path.parent; print(parent / "output" if parent != path else path / "output")' "$1"
}

join_path() {
    python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]) / sys.argv[2])' "$1" "$2"
}

normalize_output_dir() {
    local raw_output_dir="$1"
    if [[ -n "$raw_output_dir" ]]; then
        mkdir -p "$raw_output_dir"
        resolve_path "$raw_output_dir"
        return
    fi
    local derived_output_dir
    derived_output_dir="$(derive_output_root "$IMAGE_DIR")"
    mkdir -p "$derived_output_dir"
    resolve_path "$derived_output_dir"
}

export_pipeline_dirs() {
    OUTPUT_DIR="$(normalize_output_dir "$OUTPUT_DIR")"
    PROJECT_DIR="$(dirname "$OUTPUT_DIR")"
    COLMAP_DIR="$(join_path "$OUTPUT_DIR" "colmap")"
    GAUSSIAN_DIR="$(join_path "$OUTPUT_DIR" "3dgs")"
    DETECTION_DIR="$(join_path "$OUTPUT_DIR" "detection")"

    if [[ "$MODE" == "vr" ]]; then
        SEGMENTATION_DIR="$(join_path "$OUTPUT_DIR" "segmentation_vr")"
        VECTORS_DIR="$(join_path "$OUTPUT_DIR" "vectors_vr")"
    else
        SEGMENTATION_DIR="$(join_path "$OUTPUT_DIR" "segmentation")"
        VECTORS_DIR="$(join_path "$OUTPUT_DIR" "vectors")"
    fi

    GROUPING_DIR="$(join_path "$OUTPUT_DIR" "grouping")"
    MESH_DIR="$(join_path "$OUTPUT_DIR" "mesh")"
    TWIN_DIR="$(join_path "$OUTPUT_DIR" "twin")"
    DETECTION_LABEL_DIR="$(join_path "$DETECTION_DIR" "predict/labels")"
    COLMAP_SPARSE_DIR="$(join_path "$COLMAP_DIR" "sparse/0")"

    export OUTPUT_DIR PROJECT_DIR COLMAP_DIR GAUSSIAN_DIR DETECTION_DIR
    export SEGMENTATION_DIR VECTORS_DIR GROUPING_DIR MESH_DIR TWIN_DIR
    export MASK_DIR="$SEGMENTATION_DIR"
    export DETECTION_LABEL_DIR COLMAP_SPARSE_DIR

    mkdir -p "$OUTPUT_DIR" "$COLMAP_DIR" "$GAUSSIAN_DIR" "$DETECTION_DIR" \
        "$SEGMENTATION_DIR" "$VECTORS_DIR" "$GROUPING_DIR" "$MESH_DIR" "$TWIN_DIR"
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

validate_step_output() {
    local step_id="$1"

    case "$step_id" in
        3)
            if [[ ! -d "$DETECTION_DIR/predict" ]]; then
                echo "错误: Step 3 未生成检测目录: $DETECTION_DIR/predict"
                exit 1
            fi
            ;;
        4)
            local combined_count
            combined_count="$(python3 -c 'import pathlib,sys; p=pathlib.Path(sys.argv[1]); print(len(list(p.glob("*_combined_mask.png"))))' "$SEGMENTATION_DIR")"
            if [[ "$combined_count" == "0" ]]; then
                echo "错误: Step 4 未生成任何 combined mask: $SEGMENTATION_DIR"
                exit 1
            fi
            ;;
        6)
            local grouping_file
            grouping_file="$GROUPING_DIR/grouping_stats.json"
            if [[ ! -f "$grouping_file" ]]; then
                echo "错误: Step 6 缺少输出文件: $grouping_file"
                exit 1
            fi
            local matched_count
            matched_count="$(python3 -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p,"r",encoding="utf-8")); print(int(d.get("matched_mask_count",0)))' "$grouping_file")"
            if [[ "$matched_count" == "0" ]]; then
                echo "错误: Step 6 matched_mask_count=0，分组结果无效，请检查检测/分割与相机匹配"
                exit 1
            fi
            ;;
    esac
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
        --clean-step-outputs)
            CLEAN_STEP_OUTPUTS="$2"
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

case "${CLEAN_STEP_OUTPUTS,,}" in
    1|0|true|false|yes|no)
        ;;
    *)
        echo "错误: --clean-step-outputs 仅支持 1/0/true/false/yes/no"
        exit 1
        ;;
esac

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

clean_step_output() {
    local step_id="$1"

    case "${CLEAN_STEP_OUTPUTS,,}" in
        0|false|no)
            return
            ;;
    esac

    echo "[CLEAN] Step $step_id 输出目录清理"
    case "$step_id" in
        1)
            rm -rf "$COLMAP_DIR"
            mkdir -p "$COLMAP_DIR"
            ;;
        2)
            rm -rf "$GAUSSIAN_DIR" "$OUTPUT_DIR/gs_dataset"
            mkdir -p "$GAUSSIAN_DIR"
            ;;
        3)
            rm -rf "$DETECTION_DIR"
            mkdir -p "$DETECTION_DIR"
            ;;
        4)
            rm -rf "$SEGMENTATION_DIR"
            mkdir -p "$SEGMENTATION_DIR"
            ;;
        5)
            rm -rf "$VECTORS_DIR"
            mkdir -p "$VECTORS_DIR"
            ;;
        6)
            rm -rf "$GROUPING_DIR"
            mkdir -p "$GROUPING_DIR"
            ;;
        7)
            rm -rf "$MESH_DIR"
            mkdir -p "$MESH_DIR"
            ;;
        8)
            rm -rf "$TWIN_DIR"
            mkdir -p "$TWIN_DIR"
            ;;
        9)
            if [[ -d "$TWIN_DIR/objects" ]]; then
                find "$TWIN_DIR/objects" -mindepth 2 -maxdepth 2 -name attributes.json -type f -delete
            fi
            rm -f "$TWIN_DIR/index/object_attribute_summary.json"
            ;;
        10)
            if [[ -d "$TWIN_DIR/objects" ]]; then
                find "$TWIN_DIR/objects" -mindepth 2 -maxdepth 2 -name quality.json -type f -delete
            fi
            rm -f "$TWIN_DIR/index/object_quality_summary.json"
            ;;
        11)
            rm -rf "$TWIN_DIR/exports"
            rm -f "$TWIN_DIR/index/object_footprint_summary.json"
            mkdir -p "$TWIN_DIR/exports"
            ;;
    esac
}

run_step_if_selected() {
    local step_id="$1"
    local step_name="$2"
    shift 2

    if (( step_id >= FROM_STEP && step_id <= TO_STEP )); then
        clean_step_output "$step_id"
        run_step "$step_name" "$@"
        validate_step_output "$step_id"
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
echo "每步清理输出: $CLEAN_STEP_OUTPUTS"

run_step_if_selected 1 "COLMAP GPU 重建" bash "$SCRIPT_DIR/01_colman_v2.sh"
run_step_if_selected 2 "3DGS 训练（官方 gaussian-splatting）" python "$SCRIPT_DIR/02_train_gsplat_v3.py" --iterations "$ITERATIONS" --gpu-id "$GPU_ID"
run_step_if_selected 3 "YOLO 目标检测" bash "$SCRIPT_DIR/03_rec_building_yolo.sh"

if [[ "$MODE" == "vr" ]]; then
    run_step_if_selected 4 "SAM 分割（VR）" python "$SCRIPT_DIR/04_rec_building_segmentation_VR.py"
    run_step_if_selected 5 "目标对象矢量化（VR）" python "$SCRIPT_DIR/05_generate_vectors_VR.py"
else
    run_step_if_selected 4 "SAM 分割（基础）" python "$SCRIPT_DIR/04_rec_building_segmentation.py"
    run_step_if_selected 5 "目标对象矢量化（基础）" python "$SCRIPT_DIR/05_generate_vectors.py"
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
