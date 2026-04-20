#!/usr/bin/env python3
"""
08_generate_vectors_webodm_samgeo.py

基于 WebODM 输出的正射影像，调用本地 segment-geospatial 生成 GIS 建筑矢量。

输入:
  - WebODM 任务目录，例如:
    /mnt/github/map_data_processing/WebODM/app/media/715f7ec1-d47e-4e43-b3a5-e6a297182883
  - 默认使用:
    odm_orthophoto/odm_orthophoto.tif
  - 可选读取:
    odm_dem/dsm.tif

输出:
  - building_mask.tif
  - building_vectors.geojson
  - building_vectors.gpkg
  - building_vectors.shp
  - building_boxes.geojson，仅 text 模式可用
  - vector_report.json

依赖:
  - /mnt/github/map_data_processing/segment-geospatial
  - text 模式需要 GroundingDINO 相关依赖
  - auto 模式仅使用 SAM 自动掩码生成，但不会只限定建筑类别
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def ensure_base_conda_env() -> None:
    current_env = os.environ.get("CONDA_DEFAULT_ENV")
    if current_env in (None, "", "base"):
        return

    try:
        conda_base = subprocess.check_output(
            ["conda", "info", "--base"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return

    base_python = Path(conda_base) / "bin" / "python"
    if not base_python.exists() or Path(sys.executable).resolve() == base_python.resolve():
        return

    env = os.environ.copy()
    env["CONDA_DEFAULT_ENV"] = "base"
    os.execve(str(base_python), [str(base_python), __file__, *sys.argv[1:]], env)


ensure_base_conda_env()

import geopandas as gpd

from pipeline_paths import get_pipeline_paths


DEFAULT_WEBODM_TASK_DIR = Path(
    "/mnt/github/map_data_processing/WebODM/app/media/715f7ec1-d47e-4e43-b3a5-e6a297182883"
)
DEFAULT_SAMGEO_DIR = Path("/mnt/github/map_data_processing/segment-geospatial")


def add_samgeo_to_path(samgeo_dir: Path) -> None:
    if not samgeo_dir.exists():
        raise FileNotFoundError(f"segment-geospatial 目录不存在: {samgeo_dir}")
    sys.path.insert(0, str(samgeo_dir))


def resolve_webodm_inputs(task_dir: Path) -> dict[str, Path | None]:
    orthophoto = task_dir / "odm_orthophoto" / "odm_orthophoto.tif"
    dsm = task_dir / "odm_dem" / "dsm.tif"
    georef_point_cloud = task_dir / "odm_georeferencing" / "odm_georeferenced_model.laz"

    if not orthophoto.exists():
        raise FileNotFoundError(f"WebODM 正射影像不存在: {orthophoto}")

    return {
        "orthophoto": orthophoto,
        "dsm": dsm if dsm.exists() else None,
        "georef_point_cloud": georef_point_cloud if georef_point_cloud.exists() else None,
    }


def read_raster_info(raster_path: Path) -> dict[str, Any]:
    try:
        import rasterio

        with rasterio.open(raster_path) as src:
            return {
                "path": str(raster_path),
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "crs": src.crs.to_string() if src.crs else None,
                "bounds": list(src.bounds),
                "transform": list(src.transform)[:6],
                "resolution": [abs(src.res[0]), abs(src.res[1])],
                "dtype": src.dtypes[0] if src.dtypes else None,
            }
    except Exception as exc:
        return {"path": str(raster_path), "error": str(exc)}


def run_text_prompt_segmentation(
    orthophoto: Path,
    output_dir: Path,
    prompt: str,
    device: str,
    box_threshold: float,
    text_threshold: float,
    simplify_tolerance: float | None,
    dst_crs: str,
) -> dict[str, Path | None]:
    if device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    from samgeo.text_sam import LangSAM

    mask_path = output_dir / "building_mask.tif"
    vector_gpkg = output_dir / "building_vectors.gpkg"
    vector_geojson = output_dir / "building_vectors.geojson"
    vector_shp = output_dir / "building_vectors.shp"
    boxes_geojson = output_dir / "building_boxes.geojson"

    model = LangSAM()
    model.predict(
        str(orthophoto),
        prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        output=str(mask_path),
    )

    model.raster_to_vector(str(mask_path), str(vector_gpkg), simplify_tolerance=simplify_tolerance)
    convert_vector(vector_gpkg, vector_geojson)
    convert_vector(vector_gpkg, vector_shp)

    try:
        model.save_boxes(str(boxes_geojson), dst_crs=dst_crs)
    except Exception as exc:
        print(f"  警告: 检测框 GeoJSON 保存失败: {exc}")
        boxes_geojson = None

    return {
        "mask": mask_path,
        "vector_gpkg": vector_gpkg,
        "vector_geojson": vector_geojson,
        "vector_shp": vector_shp,
        "boxes_geojson": boxes_geojson,
    }


def run_auto_segmentation(
    orthophoto: Path,
    output_dir: Path,
    model_type: str,
    device: str,
    checkpoint: str | None,
    points_per_side: int,
    pred_iou_thresh: float,
    stability_score_thresh: float,
    min_mask_region_area: int,
    simplify_tolerance: float | None,
) -> dict[str, Path | None]:
    from samgeo import SamGeo

    mask_path = output_dir / "building_mask_auto.tif"
    vector_gpkg = output_dir / "building_vectors_auto.gpkg"
    vector_geojson = output_dir / "building_vectors_auto.geojson"
    vector_shp = output_dir / "building_vectors_auto.shp"

    sam_kwargs = {
        "points_per_side": points_per_side,
        "pred_iou_thresh": pred_iou_thresh,
        "stability_score_thresh": stability_score_thresh,
        "min_mask_region_area": min_mask_region_area,
    }

    init_kwargs: dict[str, Any] = {
        "model_type": model_type,
        "automatic": True,
        "device": device,
        "sam_kwargs": sam_kwargs,
    }
    if checkpoint:
        init_kwargs["checkpoint"] = checkpoint

    try:
        sam = SamGeo(**init_kwargs)
        sam.generate(str(orthophoto), str(mask_path), unique=True)
    except RuntimeError as exc:
        if device != "cpu" and "nvmlInit_v2" in str(exc):
            print("  警告: CUDA/NVML 初始化失败，自动切换到 CPU 重试")
            init_kwargs["device"] = "cpu"
            sam = SamGeo(**init_kwargs)
            sam.generate(str(orthophoto), str(mask_path), unique=True)
        else:
            raise
    sam.tiff_to_gpkg(str(mask_path), str(vector_gpkg), simplify_tolerance=simplify_tolerance)
    convert_vector(vector_gpkg, vector_geojson)
    convert_vector(vector_gpkg, vector_shp)

    return {
        "mask": mask_path,
        "vector_gpkg": vector_gpkg,
        "vector_geojson": vector_geojson,
        "vector_shp": vector_shp,
        "boxes_geojson": None,
    }


def convert_vector(src: Path, dst: Path) -> None:
    gdf = gpd.read_file(src)
    if dst.suffix.lower() == ".shp":
        gdf.to_file(dst, encoding="utf-8")
    elif dst.suffix.lower() == ".geojson":
        gdf.to_file(dst, driver="GeoJSON", encoding="utf-8")
    elif dst.suffix.lower() == ".gpkg":
        gdf.to_file(dst, driver="GPKG")
    else:
        raise ValueError(f"不支持的矢量输出格式: {dst}")


def summarize_vector(vector_path: Path) -> dict[str, Any]:
    if not vector_path.exists():
        return {"path": str(vector_path), "exists": False}

    gdf = gpd.read_file(vector_path)
    summary: dict[str, Any] = {
        "path": str(vector_path),
        "exists": True,
        "feature_count": int(len(gdf)),
        "crs": gdf.crs.to_string() if gdf.crs else None,
        "columns": list(gdf.columns),
    }

    if len(gdf) > 0:
        summary["geometry_types"] = sorted(gdf.geometry.geom_type.dropna().unique().tolist())
        try:
            projected = gdf
            if gdf.crs and gdf.crs.is_geographic:
                projected = gdf.to_crs(gdf.estimate_utm_crs())
            areas = projected.geometry.area
            summary["area_m2"] = {
                "min": float(areas.min()),
                "max": float(areas.max()),
                "mean": float(areas.mean()),
                "sum": float(areas.sum()),
            }
        except Exception as exc:
            summary["area_error"] = str(exc)

    return summary


def write_report(
    report_path: Path,
    args: argparse.Namespace,
    inputs: dict[str, Path | None],
    outputs: dict[str, Path | None],
) -> None:
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "webodm_orthophoto_segment_geospatial",
        "mode": args.mode,
        "prompt": args.prompt if args.mode == "text" else None,
        "webodm_task_dir": str(args.webodm_task_dir),
        "samgeo_dir": str(args.samgeo_dir),
        "inputs": {
            "orthophoto": read_raster_info(inputs["orthophoto"]),
            "dsm": read_raster_info(inputs["dsm"]) if inputs.get("dsm") else None,
            "georef_point_cloud": str(inputs["georef_point_cloud"]) if inputs.get("georef_point_cloud") else None,
        },
        "parameters": {
            "device": args.device,
            "box_threshold": args.box_threshold,
            "text_threshold": args.text_threshold,
            "simplify_tolerance": args.simplify_tolerance,
            "model_type": args.model_type,
            "points_per_side": args.points_per_side,
            "pred_iou_thresh": args.pred_iou_thresh,
            "stability_score_thresh": args.stability_score_thresh,
            "min_mask_region_area": args.min_mask_region_area,
        },
        "outputs": {key: str(value) if value else None for key, value in outputs.items()},
        "vector_summary": summarize_vector(outputs["vector_geojson"]),
        "notes": [
            "本脚本基于 WebODM 正射影像输出 GIS 矢量，坐标精度继承 WebODM 正射影像的 georeference。",
            "text 模式使用 LangSAM/GroundingDINO 文本提示，默认 prompt 为 building。",
            "auto 模式使用 SAM 自动掩码生成，不会只限定建筑类别，通常需要人工或规则后处理。",
            "DSM 当前只写入报告，尚未用于高度属性计算。",
        ],
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    paths = get_pipeline_paths()
    default_output_dir = paths.output_dir / "vectors_webodm_samgeo"

    parser = argparse.ArgumentParser(
        description="基于 WebODM 正射影像和 segment-geospatial 生成 GIS 建筑矢量"
    )
    parser.add_argument(
        "--webodm-task-dir",
        type=Path,
        default=DEFAULT_WEBODM_TASK_DIR,
        help="WebODM 任务输出目录",
    )
    parser.add_argument(
        "--samgeo-dir",
        type=Path,
        default=DEFAULT_SAMGEO_DIR,
        help="本地 segment-geospatial 仓库目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
        help="矢量输出目录",
    )
    parser.add_argument(
        "--mode",
        choices=["text", "auto"],
        default="text",
        help="text 使用 building 文本提示；auto 使用 SAM 自动分割",
    )
    parser.add_argument("--prompt", default="building", help="text 模式的目标文本提示")
    parser.add_argument("--box-threshold", type=float, default=0.25, help="GroundingDINO box 阈值")
    parser.add_argument("--text-threshold", type=float, default=0.25, help="GroundingDINO text 阈值")
    parser.add_argument(
        "--simplify-tolerance",
        type=float,
        default=None,
        help="矢量简化容差，默认不简化；单位取决于输出 CRS",
    )
    parser.add_argument(
        "--dst-crs",
        default="EPSG:4326",
        help="text 模式保存检测框时使用的目标 CRS",
    )

    parser.add_argument("--model-type", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="推理设备。cpu 更稳定；auto 根据环境自动选择",
    )
    parser.add_argument("--checkpoint", default=None, help="SAM checkpoint 路径，可选")
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.88)
    parser.add_argument("--stability-score-thresh", type=float, default=0.95)
    parser.add_argument("--min-mask-region-area", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.webodm_task_dir = args.webodm_task_dir.expanduser().resolve()
    args.samgeo_dir = args.samgeo_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    add_samgeo_to_path(args.samgeo_dir)
    inputs = resolve_webodm_inputs(args.webodm_task_dir)

    print("=" * 72)
    print("WebODM + segment-geospatial GIS 矢量生成")
    print("=" * 72)
    print(f"WebODM任务目录: {args.webodm_task_dir}")
    print(f"正射影像: {inputs['orthophoto']}")
    print(f"DSM: {inputs['dsm'] or '未找到'}")
    print(f"输出目录: {args.output_dir}")
    print(f"模式: {args.mode}")

    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    if args.mode == "text":
        outputs = run_text_prompt_segmentation(
            inputs["orthophoto"],
            args.output_dir,
            args.prompt,
            device,
            args.box_threshold,
            args.text_threshold,
            args.simplify_tolerance,
            args.dst_crs,
        )
    else:
        outputs = run_auto_segmentation(
            inputs["orthophoto"],
            args.output_dir,
            args.model_type,
            device,
            args.checkpoint,
            args.points_per_side,
            args.pred_iou_thresh,
            args.stability_score_thresh,
            args.min_mask_region_area,
            args.simplify_tolerance,
        )

    report_path = args.output_dir / "vector_report.json"
    write_report(report_path, args, inputs, outputs)

    print("\n处理完成")
    print(f"Mask: {outputs['mask']}")
    print(f"GeoJSON: {outputs['vector_geojson']}")
    print(f"GPKG: {outputs['vector_gpkg']}")
    print(f"Shapefile: {outputs['vector_shp']}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n处理失败: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
