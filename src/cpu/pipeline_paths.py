#!/usr/bin/env python3

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_IMAGE_DIR = Path("/mnt/github/map_data_processing/data/data/images")
DEFAULT_PROJECT_DIR = Path("/mnt/github/map_data_processing/data/uav3d_cpu_project")
DEFAULT_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(value: str | os.PathLike[str] | None, default: Path) -> Path:
    if value is None or str(value).strip() == "":
        return default
    return Path(value).expanduser().resolve()


@dataclass(frozen=True)
class PipelinePaths:
    script_dir: Path
    project_dir: Path
    image_dir: Path
    colmap_dir: Path
    colmap_sparse_dir: Path
    output_dir: Path
    detection_dir: Path
    yolo_run_name: str
    detection_labels_dir: Path
    segmentation_dir: Path
    vector_dir: Path
    grouping_dir: Path
    mesh_dir: Path
    yolo_model_path: Path


def get_pipeline_paths() -> PipelinePaths:
    script_dir = _resolve_path(os.environ.get("PIPELINE_SCRIPT_DIR"), DEFAULT_SCRIPT_DIR)
    project_dir = _resolve_path(os.environ.get("PROJECT_DIR"), DEFAULT_PROJECT_DIR)
    image_dir = _resolve_path(os.environ.get("IMAGE_DIR"), DEFAULT_IMAGE_DIR)

    colmap_dir = _resolve_path(os.environ.get("COLMAP_DIR"), project_dir / "colmap")
    colmap_sparse_dir = _resolve_path(
        os.environ.get("COLMAP_SPARSE_DIR"), colmap_dir / "sparse" / "0"
    )
    output_dir = _resolve_path(os.environ.get("OUTPUT_DIR"), project_dir / "output")

    detection_dir = _resolve_path(os.environ.get("DETECTION_DIR"), output_dir / "detection")
    yolo_run_name = os.environ.get("YOLO_RUN_NAME", "predict").strip() or "predict"
    detection_labels_dir = _resolve_path(
        os.environ.get("DETECTION_LABELS_DIR"), detection_dir / yolo_run_name / "labels"
    )
    segmentation_dir = _resolve_path(
        os.environ.get("SEGMENTATION_DIR"), output_dir / "segmentation"
    )
    vector_dir = _resolve_path(os.environ.get("VECTOR_DIR"), output_dir / "vectors")
    grouping_dir = _resolve_path(os.environ.get("GROUPING_DIR"), output_dir / "grouping")
    mesh_dir = _resolve_path(os.environ.get("MESH_DIR"), output_dir / "mesh")
    yolo_model_path = _resolve_path(
        os.environ.get("YOLO_MODEL_PATH"), script_dir / "yolov8x.pt"
    )

    return PipelinePaths(
        script_dir=script_dir,
        project_dir=project_dir,
        image_dir=image_dir,
        colmap_dir=colmap_dir,
        colmap_sparse_dir=colmap_sparse_dir,
        output_dir=output_dir,
        detection_dir=detection_dir,
        yolo_run_name=yolo_run_name,
        detection_labels_dir=detection_labels_dir,
        segmentation_dir=segmentation_dir,
        vector_dir=vector_dir,
        grouping_dir=grouping_dir,
        mesh_dir=mesh_dir,
        yolo_model_path=yolo_model_path,
    )


def ensure_runtime_dirs(paths: PipelinePaths) -> None:
    paths.project_dir.mkdir(parents=True, exist_ok=True)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    paths.colmap_dir.mkdir(parents=True, exist_ok=True)
    paths.segmentation_dir.mkdir(parents=True, exist_ok=True)
    paths.vector_dir.mkdir(parents=True, exist_ok=True)
    paths.grouping_dir.mkdir(parents=True, exist_ok=True)
    paths.mesh_dir.mkdir(parents=True, exist_ok=True)
