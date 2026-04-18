#!/usr/bin/env python3
# 09_compute_object_attributes.py - 对象属性计算模块
#
# 功能:
# 1. 基于对象注册表、grouping、mesh 输出补充对象属性
# 2. 更新每个对象的 attributes.json
# 3. 输出场景级属性汇总，供后续质量评估和交付导出使用
#
# 输入:
#   - twin/objects/registry.json
#   - twin/objects/<object_id>/geometry.json
#   - twin/objects/<object_id>/attributes.json
#   - grouping/instance_info.json
#   - mesh/instances/instance_meshes.json
# 输出:
#   - twin/objects/<object_id>/attributes.json
#   - twin/index/scene_summary.json（增补 attribute_summary）
#   - twin/index/object_attribute_summary.json

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_PROJECT_DIR = Path("/mnt/github/map_data_processing/data/uav3d_gpu_project")


def resolve_path(env_name: str, default: Path) -> Path:
    value = os.environ.get(env_name)
    if value is None or value.strip() == "":
        return default
    return Path(value).expanduser().resolve()



def derive_output_root(input_path: Path | None, fallback: Path) -> Path:
    if input_path is None:
        return fallback
    resolved = input_path.expanduser().resolve()
    parent = resolved.parent
    if parent == resolved:
        return fallback
    return parent / "output"


PROJECT_DIR = resolve_path("PROJECT_DIR", DEFAULT_PROJECT_DIR)
GROUPING_DIR = resolve_path("GROUPING_DIR", PROJECT_DIR / "output" / "grouping")
DEFAULT_OUTPUT_ROOT = derive_output_root(GROUPING_DIR, PROJECT_DIR / "output")
OUTPUT_DIR = resolve_path("OUTPUT_DIR", DEFAULT_OUTPUT_ROOT)
GROUPING_DIR = resolve_path("GROUPING_DIR", OUTPUT_DIR / "grouping")
MESH_DIR = resolve_path("MESH_DIR", OUTPUT_DIR / "mesh")
TWIN_DIR = resolve_path("TWIN_DIR", OUTPUT_DIR / "twin")
OBJECTS_DIR = TWIN_DIR / "objects"
INDEX_DIR = TWIN_DIR / "index"

SCENE_ID = os.environ.get("SCENE_ID", PROJECT_DIR.name).strip() or PROJECT_DIR.name
VERSION = os.environ.get("TWIN_VERSION", "v1").strip() or "v1"
CATEGORY = os.environ.get("TWIN_CATEGORY", "object").strip() or "object"


def iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_vertex_count_from_ply(ply_path: Path) -> int | None:
    if not ply_path.exists():
        return None

    try:
        with open(ply_path, "rb") as f:
            for raw_line in f:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if line.startswith("element vertex "):
                    return int(line.split()[-1])
                if line == "end_header":
                    break
    except Exception:
        return None

    return None


def build_size_from_bounds(bounds_3d: dict[str, list[float]] | None) -> dict[str, float] | None:
    if not bounds_3d:
        return None

    min_bounds = bounds_3d.get("min")
    max_bounds = bounds_3d.get("max")
    if not isinstance(min_bounds, list) or not isinstance(max_bounds, list):
        return None
    if len(min_bounds) != 3 or len(max_bounds) != 3:
        return None

    width = float(max_bounds[0] - min_bounds[0])
    length = float(max_bounds[1] - min_bounds[1])
    height = float(max_bounds[2] - min_bounds[2])
    footprint_area = float(max(width, 0.0) * max(length, 0.0))
    bbox_volume = float(footprint_area * max(height, 0.0))

    return {
        "width": width,
        "length": length,
        "height": height,
        "height_method": "bbox_z_extent",
        "footprint_area_est": footprint_area,
        "bbox_volume": bbox_volume,
    }


def read_xyz_from_simple_binary_ply(ply_path: Path) -> np.ndarray | None:
    if not ply_path.exists():
        return None

    try:
        with open(ply_path, "rb") as f:
            vertex_count = None
            property_names: list[str] = []

            while True:
                raw_line = f.readline()
                if not raw_line:
                    return None
                line = raw_line.decode("utf-8", errors="ignore").strip()

                if line.startswith("element vertex "):
                    vertex_count = int(line.split()[-1])
                elif line.startswith("property "):
                    parts = line.split()
                    if len(parts) >= 3:
                        property_names.append(parts[2])
                elif line == "end_header":
                    break

            if vertex_count is None or vertex_count <= 0:
                return None

            if property_names != ["x", "y", "z"]:
                return None

            arr = np.fromfile(f, dtype=np.float32, count=vertex_count * 3)
            if arr.size != vertex_count * 3:
                return None
            return arr.reshape(vertex_count, 3)
    except Exception:
        return None


def compute_percentile_height_from_instance_ply(
    gaussian_subset_ply_abs: Path | None,
    instance_id: int,
) -> tuple[float | None, float | None, float | None]:
    candidate_paths: list[Path] = []
    if gaussian_subset_ply_abs is not None:
        candidate_paths.append(gaussian_subset_ply_abs)
    candidate_paths.append(GROUPING_DIR / f"instance_{instance_id}.ply")

    for path in candidate_paths:
        xyz = read_xyz_from_simple_binary_ply(path)
        if xyz is None or xyz.shape[0] == 0:
            continue
        z = xyz[:, 2]
        z_p05 = float(np.percentile(z, 5))
        z_p95 = float(np.percentile(z, 95))
        return max(0.0, z_p95 - z_p05), z_p05, z_p95

    return None, None, None


def merge_scene_summary(scene_summary: dict[str, Any], attribute_summary: dict[str, Any]) -> dict[str, Any]:
    merged = dict(scene_summary)
    merged["updated_at"] = iso_now()
    merged["attribute_summary"] = attribute_summary
    return merged


def compute_object_attributes(
    registry_entry: dict[str, Any],
    instance_info_map: dict[str, Any],
    mesh_info_map: dict[str, Any],
) -> dict[str, Any]:
    object_id = registry_entry["object_id"]
    instance_id = registry_entry["instance_id"]
    object_dir = OBJECTS_DIR / object_id

    geometry_payload = load_json(object_dir / "geometry.json", {})
    existing_attributes = load_json(object_dir / "attributes.json", {})

    instance_info = instance_info_map.get(str(instance_id), {})
    mesh_info = mesh_info_map.get(str(instance_id), {})

    bounds_3d = geometry_payload.get("geometries", {}).get("bounds_3d")
    center_3d = geometry_payload.get("geometries", {}).get("center_3d")
    size = build_size_from_bounds(bounds_3d)

    gaussian_ply_rel = geometry_payload.get("geometries", {}).get("gaussian_subset", {}).get("ply")
    mesh_obj_rel = geometry_payload.get("geometries", {}).get("mesh", {}).get("obj")
    mesh_ply_rel = geometry_payload.get("geometries", {}).get("mesh", {}).get("ply")
    gaussian_subset_abs = OUTPUT_DIR / gaussian_ply_rel if gaussian_ply_rel else None

    gaussian_count_from_info = instance_info.get("num_points")
    gaussian_count = int(gaussian_count_from_info) if gaussian_count_from_info is not None else 0
    if gaussian_count == 0 and gaussian_ply_rel:
        gaussian_count = read_vertex_count_from_ply(OUTPUT_DIR / gaussian_ply_rel) or 0

    mesh_vertices = int(mesh_info.get("num_vertices", 0)) if mesh_info else 0
    mesh_faces = int(mesh_info.get("num_faces", 0)) if mesh_info else 0

    if mesh_vertices == 0 and mesh_ply_rel:
        mesh_vertices = read_vertex_count_from_ply(OUTPUT_DIR / mesh_ply_rel) or 0

    percentile_height, z_p05, z_p95 = compute_percentile_height_from_instance_ply(
        gaussian_subset_abs,
        instance_id,
    )

    if size is not None:
        size["height_bbox"] = size.get("height")
        if percentile_height is not None:
            size["height"] = float(percentile_height)
            size["height_method"] = "instance_z_p95_minus_p05"
            size["height_z_p05"] = z_p05
            size["height_z_p95"] = z_p95
            size["bbox_volume"] = float(max(size.get("footprint_area_est", 0.0), 0.0) * max(size["height"], 0.0))
        else:
            size["height_method"] = "bbox_z_extent_fallback"

    attributes_payload = {
        "object_id": object_id,
        "instance_id": instance_id,
        "scene_id": SCENE_ID,
        "basic": {
            "num_gaussians": gaussian_count,
            "num_mesh_vertices": mesh_vertices,
            "num_mesh_faces": mesh_faces,
        },
        "location": {
            "center_3d": center_3d,
            "bounds_3d": bounds_3d,
        },
        "size": size,
        "semantic": {
            "class_name": registry_entry.get("category", CATEGORY),
            "class_source": existing_attributes.get("semantic", {}).get(
                "class_source", "2d_detection_and_segmentation_then_3d_grouping"
            ),
        },
        "derived": {
            "has_mesh": bool(mesh_obj_rel or mesh_ply_rel),
            "is_fallback_mesh": bool(geometry_payload.get("geometries", {}).get("mesh", {}).get("is_fallback_mesh")),
            "has_footprint": existing_attributes.get("derived", {}).get("has_footprint", False),
            "has_textured_model": existing_attributes.get("derived", {}).get("has_textured_model", False),
            "primary_geometry": geometry_payload.get("primary_geometry", {}).get("type"),
        },
        "sources": {
            "grouping_instance_info": str(GROUPING_DIR / "instance_info.json"),
            "mesh_instance_info": str(MESH_DIR / "instances" / "instance_meshes.json"),
            "gaussian_subset_ply": str(OUTPUT_DIR / gaussian_ply_rel) if gaussian_ply_rel else None,
            "mesh_obj": str(OUTPUT_DIR / mesh_obj_rel) if mesh_obj_rel else None,
            "mesh_ply": str(OUTPUT_DIR / mesh_ply_rel) if mesh_ply_rel else None,
        },
        "updated_at": iso_now(),
        "version": VERSION,
    }

    return attributes_payload


def build_attribute_summary(attribute_rows: list[dict[str, Any]]) -> dict[str, Any]:
    object_count = len(attribute_rows)
    if object_count == 0:
        return {
            "scene_id": SCENE_ID,
            "version": VERSION,
            "object_count": 0,
            "mesh_object_count": 0,
            "total_gaussians": 0,
            "total_mesh_vertices": 0,
            "total_mesh_faces": 0,
            "height_stats": None,
            "footprint_area_stats": None,
        }

    total_gaussians = 0
    total_mesh_vertices = 0
    total_mesh_faces = 0
    mesh_object_count = 0
    heights: list[float] = []
    footprint_areas: list[float] = []

    for row in attribute_rows:
        basic = row.get("basic", {})
        size = row.get("size", {})
        derived = row.get("derived", {})

        total_gaussians += int(basic.get("num_gaussians", 0) or 0)
        total_mesh_vertices += int(basic.get("num_mesh_vertices", 0) or 0)
        total_mesh_faces += int(basic.get("num_mesh_faces", 0) or 0)

        if derived.get("has_mesh"):
            mesh_object_count += 1

        height = size.get("height")
        if isinstance(height, (int, float)):
            heights.append(float(height))

        footprint_area = size.get("footprint_area_est")
        if isinstance(footprint_area, (int, float)):
            footprint_areas.append(float(footprint_area))

    def summarize(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        return {
            "min": min(values),
            "max": max(values),
            "mean": sum(values) / len(values),
            "sum": sum(values),
        }

    return {
        "scene_id": SCENE_ID,
        "version": VERSION,
        "object_count": object_count,
        "mesh_object_count": mesh_object_count,
        "gaussian_only_count": object_count - mesh_object_count,
        "total_gaussians": total_gaussians,
        "total_mesh_vertices": total_mesh_vertices,
        "total_mesh_faces": total_mesh_faces,
        "height_stats": summarize(heights),
        "footprint_area_stats": summarize(footprint_areas),
        "updated_at": iso_now(),
    }


def main() -> None:
    print(f"PROJECT_DIR: {PROJECT_DIR}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"GROUPING_DIR: {GROUPING_DIR}")
    print(f"MESH_DIR: {MESH_DIR}")
    print(f"TWIN_DIR: {TWIN_DIR}")

    registry = load_json(OBJECTS_DIR / "registry.json", None)
    if not registry:
        raise FileNotFoundError("未找到 twin/objects/registry.json，请先运行 08_build_object_registry.py")

    instance_info_map = load_json(GROUPING_DIR / "instance_info.json", {})
    mesh_info_map = load_json(MESH_DIR / "instances" / "instance_meshes.json", {})

    registry_objects = registry.get("objects", [])
    if not registry_objects:
        raise ValueError("registry.json 中没有对象记录")

    attribute_rows: list[dict[str, Any]] = []

    for registry_entry in registry_objects:
        object_id = registry_entry["object_id"]
        object_dir = OBJECTS_DIR / object_id
        object_dir.mkdir(parents=True, exist_ok=True)

        attributes_payload = compute_object_attributes(registry_entry, instance_info_map, mesh_info_map)
        save_json(object_dir / "attributes.json", attributes_payload)
        attribute_rows.append(attributes_payload)

    attribute_summary = build_attribute_summary(attribute_rows)
    save_json(INDEX_DIR / "object_attribute_summary.json", attribute_summary)

    scene_summary_path = INDEX_DIR / "scene_summary.json"
    scene_summary = load_json(scene_summary_path, {})
    save_json(scene_summary_path, merge_scene_summary(scene_summary, attribute_summary))

    print("=" * 60)
    print("  对象属性计算完成")
    print("=" * 60)
    print(f"  场景ID: {SCENE_ID}")
    print(f"  对象数量: {len(attribute_rows)}")
    print(f"  Mesh对象: {attribute_summary['mesh_object_count']}")
    print(f"  总高斯数: {attribute_summary['total_gaussians']}")
    print(f"  总Mesh顶点数: {attribute_summary['total_mesh_vertices']}")
    print(f"  输出汇总: {INDEX_DIR / 'object_attribute_summary.json'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
