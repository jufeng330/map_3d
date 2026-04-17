#!/usr/bin/env python3
# 08_build_object_registry.py - 对象注册表构建模块
#
# 功能:
# 1. 将 Step 6/7 的实例输出整理为对象化目录结构
# 2. 为每个实例生成 object/geometry/attributes/quality/observations/products 元数据
# 3. 输出全局 registry 与索引文件，作为数字孪生对象主数据底座
#
# 输入:
#   - grouping/instance_info.json
#   - grouping/instance_labels.npy
#   - grouping/instance_*.ply
#   - mesh/instances/instance_meshes.json
#   - mesh/instances/instance_*.obj|ply
# 输出:
#   - output/twin/objects/registry.json
#   - output/twin/objects/<object_id>/*.json
#   - output/twin/index/object_ids.json
#   - output/twin/index/object_lookup_by_instance.json
#   - output/twin/index/scene_summary.json

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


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
EXPORTS_DIR = TWIN_DIR / "exports"

SCENE_ID = os.environ.get("SCENE_ID", PROJECT_DIR.name).strip() or PROJECT_DIR.name
VERSION = os.environ.get("TWIN_VERSION", "v1").strip() or "v1"
CATEGORY = os.environ.get("TWIN_CATEGORY", "building").strip() or "building"


def iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_dirs() -> None:
    OBJECTS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def relative_to_output(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(OUTPUT_DIR))
    except ValueError:
        return str(path)


def object_id_from_instance(instance_id: int) -> str:
    return f"bldg-{instance_id:06d}"


def build_bounds_3d(instance_info: dict[str, Any]) -> dict[str, list[float]] | None:
    bounds = instance_info.get("bounds")
    if not isinstance(bounds, dict):
        return None

    min_bounds = bounds.get("min")
    max_bounds = bounds.get("max")
    if not isinstance(min_bounds, list) or not isinstance(max_bounds, list):
        return None
    if len(min_bounds) != 3 or len(max_bounds) != 3:
        return None

    return {
        "min": [float(v) for v in min_bounds],
        "max": [float(v) for v in max_bounds],
    }


def build_size_from_bounds(bounds_3d: dict[str, list[float]] | None) -> dict[str, float] | None:
    if bounds_3d is None:
        return None

    min_bounds = bounds_3d["min"]
    max_bounds = bounds_3d["max"]
    width = float(max_bounds[0] - min_bounds[0])
    length = float(max_bounds[1] - min_bounds[1])
    height = float(max_bounds[2] - min_bounds[2])

    return {
        "width": width,
        "length": length,
        "height": height,
        "bbox_volume": float(max(width, 0.0) * max(length, 0.0) * max(height, 0.0)),
    }


def build_object_paths(object_dir: Path) -> dict[str, str]:
    return {
        "object": relative_to_output(object_dir / "object.json"),
        "geometry": relative_to_output(object_dir / "geometry.json"),
        "attributes": relative_to_output(object_dir / "attributes.json"),
        "quality": relative_to_output(object_dir / "quality.json"),
        "observations": relative_to_output(object_dir / "observations.json"),
        "products": relative_to_output(object_dir / "products.json"),
    }


def build_object_payload(object_id: str, instance_id: int, created_at: str) -> dict[str, Any]:
    return {
        "object_id": object_id,
        "instance_id": instance_id,
        "scene_id": SCENE_ID,
        "category": CATEGORY,
        "category_confidence": None,
        "name": f"Building {instance_id}",
        "status": "active",
        "source": {
            "grouping_method": "gaussian_grouping_vote",
            "mesh_method": "poisson_reconstruction_or_fallback",
            "grouping_script": "src/gpu/06_gaussian_grouping.py",
            "mesh_script": "src/gpu/07_extract_mesh.py",
            "registry_script": "src/gpu/08_build_object_registry.py",
        },
        "lifecycle": {
            "created_at": created_at,
            "updated_at": created_at,
            "version": VERSION,
        },
    }


def build_geometry_payload(
    object_id: str,
    instance_id: int,
    instance_info: dict[str, Any],
    mesh_info: dict[str, Any],
) -> dict[str, Any]:
    grouping_ply = GROUPING_DIR / f"instance_{instance_id}.ply"
    mesh_dir = MESH_DIR / "instances"

    obj_path = mesh_dir / mesh_info["obj_file"] if mesh_info.get("obj_file") else None
    mesh_ply = mesh_dir / f"instance_{instance_id}.ply"
    bounds_3d = build_bounds_3d(instance_info)
    center_3d = instance_info.get("center") if isinstance(instance_info.get("center"), list) else None
    if isinstance(center_3d, list) and len(center_3d) == 3:
        center_3d = [float(v) for v in center_3d]
    else:
        center_3d = None

    has_mesh_file = bool(obj_path and obj_path.exists())
    mesh_method = mesh_info.get("mesh_method") if mesh_info else None
    is_fallback_mesh = bool(mesh_info.get("is_fallback_mesh")) if mesh_info else False

    primary_geometry = {
        "type": "mesh" if has_mesh_file else "gaussian_subset",
        "format": "obj" if has_mesh_file else "ply",
        "path": relative_to_output(obj_path if has_mesh_file else grouping_ply),
        "mesh_method": mesh_method,
        "is_fallback_mesh": is_fallback_mesh,
    }

    return {
        "object_id": object_id,
        "primary_geometry": primary_geometry,
        "geometries": {
            "mesh": {
                "obj": relative_to_output(obj_path) if obj_path and obj_path.exists() else None,
                "ply": relative_to_output(mesh_ply) if mesh_ply.exists() else None,
                "mesh_method": mesh_method,
                "is_fallback_mesh": is_fallback_mesh,
            },
            "gaussian_subset": {
                "ply": relative_to_output(grouping_ply) if grouping_ply.exists() else None,
                "labels": relative_to_output(GROUPING_DIR / "instance_labels.npy")
                if (GROUPING_DIR / "instance_labels.npy").exists()
                else None,
            },
            "bounds_3d": bounds_3d,
            "center_3d": center_3d,
        },
        "crs": {
            "type": "local_scene",
        },
    }


def build_attributes_payload(
    object_id: str,
    instance_info: dict[str, Any],
    mesh_info: dict[str, Any],
) -> dict[str, Any]:
    bounds_3d = build_bounds_3d(instance_info)
    size = build_size_from_bounds(bounds_3d)
    num_gaussians = int(instance_info.get("num_points", 0)) if instance_info.get("num_points") is not None else 0

    return {
        "object_id": object_id,
        "basic": {
            "num_gaussians": num_gaussians,
            "num_mesh_vertices": int(mesh_info.get("num_vertices", 0)) if mesh_info else 0,
            "num_mesh_faces": int(mesh_info.get("num_faces", 0)) if mesh_info else 0,
            "mesh_method": mesh_info.get("mesh_method") if mesh_info else None,
        },
        "size": size,
        "semantic": {
            "class_name": CATEGORY,
            "class_source": "2d_detection_and_segmentation_then_3d_grouping",
        },
        "derived": {
            "has_mesh": bool(mesh_info.get("obj_file")) if mesh_info else False,
            "is_fallback_mesh": bool(mesh_info.get("is_fallback_mesh")) if mesh_info else False,
            "has_footprint": False,
            "has_textured_model": False,
        },
    }


def build_quality_payload(object_id: str, instance_info: dict[str, Any], mesh_info: dict[str, Any]) -> dict[str, Any]:
    num_gaussians = int(instance_info.get("num_points", 0)) if instance_info.get("num_points") is not None else 0
    has_mesh = bool(mesh_info.get("obj_file")) if mesh_info else False
    mesh_vertices = int(mesh_info.get("num_vertices", 0)) if mesh_info else 0
    mesh_faces = int(mesh_info.get("num_faces", 0)) if mesh_info else 0

    grouping_score = min(1.0, num_gaussians / 10000.0) if num_gaussians > 0 else 0.0
    mesh_score = min(1.0, mesh_faces / 10000.0) if has_mesh and mesh_faces > 0 else 0.0
    observation_coverage_score = None
    available_scores = [grouping_score, mesh_score] if has_mesh else [grouping_score]
    overall_score = round(sum(available_scores) / len(available_scores), 4) if available_scores else 0.0

    issues: list[str] = []
    if num_gaussians < 200:
        issues.append("low_gaussian_count")
    if not has_mesh:
        issues.append("mesh_missing")
    elif mesh_faces < 100:
        issues.append("mesh_too_sparse")

    return {
        "object_id": object_id,
        "quality": {
            "overall_score": overall_score,
            "grouping_score": round(grouping_score, 4),
            "mesh_score": round(mesh_score, 4),
            "observation_coverage_score": observation_coverage_score,
        },
        "evidence": {
            "num_supporting_views": None,
            "num_mask_votes": None,
            "gaussian_count": num_gaussians,
            "mesh_is_watertight": None,
            "mesh_vertices": mesh_vertices,
            "mesh_faces": mesh_faces,
        },
        "issues": issues,
    }


def build_observations_payload(object_id: str) -> dict[str, Any]:
    return {
        "object_id": object_id,
        "observations": [],
        "summary": {
            "num_views": None,
            "best_view": None,
            "note": "待后续从分割日志和多视角投票明细补充",
        },
    }


def build_products_payload(object_id: str) -> dict[str, Any]:
    return {
        "object_id": object_id,
        "products": {
            "footprint": {
                "available": False,
                "path": None,
                "format": None,
            },
            "roof_polygon": {
                "available": False,
                "path": None,
                "format": None,
            },
            "thumbnail": {
                "available": False,
                "path": None,
            },
        },
    }


def collect_instance_ids(instance_info_map: dict[str, Any], mesh_info_map: dict[str, Any]) -> list[int]:
    instance_ids = set()

    for key in instance_info_map.keys():
        try:
            instance_ids.add(int(key))
        except (TypeError, ValueError):
            continue

    for key in mesh_info_map.keys():
        try:
            instance_ids.add(int(key))
        except (TypeError, ValueError):
            continue

    return sorted(instance_ids)


def build_registry() -> None:
    ensure_dirs()
    created_at = iso_now()

    print(f"PROJECT_DIR: {PROJECT_DIR}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"GROUPING_DIR: {GROUPING_DIR}")
    print(f"MESH_DIR: {MESH_DIR}")
    print(f"TWIN_DIR: {TWIN_DIR}")

    instance_info_map = load_json(GROUPING_DIR / "instance_info.json", {})
    mesh_info_map = load_json(MESH_DIR / "instances" / "instance_meshes.json", {})
    instance_ids = collect_instance_ids(instance_info_map, mesh_info_map)

    if not instance_ids:
        raise FileNotFoundError(
            "未找到实例数据，请先运行 06_gaussian_grouping.py 和 07_extract_mesh.py"
        )

    registry_objects: list[dict[str, Any]] = []
    object_ids: list[str] = []
    lookup_by_instance: dict[str, str] = {}

    mesh_object_count = 0
    gaussian_only_count = 0

    for instance_id in instance_ids:
        object_id = object_id_from_instance(instance_id)
        object_dir = OBJECTS_DIR / object_id
        object_dir.mkdir(parents=True, exist_ok=True)

        instance_info = instance_info_map.get(str(instance_id), {})
        mesh_info = mesh_info_map.get(str(instance_id), {})

        object_payload = build_object_payload(object_id, instance_id, created_at)
        geometry_payload = build_geometry_payload(object_id, instance_id, instance_info, mesh_info)
        attributes_payload = build_attributes_payload(object_id, instance_info, mesh_info)
        quality_payload = build_quality_payload(object_id, instance_info, mesh_info)
        observations_payload = build_observations_payload(object_id)
        products_payload = build_products_payload(object_id)

        save_json(object_dir / "object.json", object_payload)
        save_json(object_dir / "geometry.json", geometry_payload)
        save_json(object_dir / "attributes.json", attributes_payload)
        save_json(object_dir / "quality.json", quality_payload)
        save_json(object_dir / "observations.json", observations_payload)
        save_json(object_dir / "products.json", products_payload)

        primary_geometry_type = geometry_payload["primary_geometry"]["type"]
        if primary_geometry_type == "mesh":
            mesh_object_count += 1
        else:
            gaussian_only_count += 1

        registry_objects.append(
            {
                "object_id": object_id,
                "instance_id": instance_id,
                "category": CATEGORY,
                "status": "active",
                "primary_geometry": primary_geometry_type,
                "paths": build_object_paths(object_dir),
            }
        )
        object_ids.append(object_id)
        lookup_by_instance[str(instance_id)] = object_id

    registry_payload = {
        "scene_id": SCENE_ID,
        "version": VERSION,
        "created_at": created_at,
        "object_count": len(registry_objects),
        "objects": registry_objects,
    }
    save_json(OBJECTS_DIR / "registry.json", registry_payload)

    save_json(INDEX_DIR / "object_ids.json", object_ids)
    save_json(INDEX_DIR / "object_lookup_by_instance.json", lookup_by_instance)

    scene_summary = {
        "scene_id": SCENE_ID,
        "version": VERSION,
        "created_at": created_at,
        "object_count": len(registry_objects),
        "mesh_object_count": mesh_object_count,
        "gaussian_only_count": gaussian_only_count,
        "category_summary": {
            CATEGORY: len(registry_objects),
        },
        "source_inputs": {
            "grouping_instance_info": relative_to_output(GROUPING_DIR / "instance_info.json"),
            "grouping_labels": relative_to_output(GROUPING_DIR / "instance_labels.npy"),
            "mesh_instance_info": relative_to_output(MESH_DIR / "instances" / "instance_meshes.json"),
        },
        "outputs": {
            "registry": relative_to_output(OBJECTS_DIR / "registry.json"),
            "object_ids": relative_to_output(INDEX_DIR / "object_ids.json"),
            "object_lookup_by_instance": relative_to_output(INDEX_DIR / "object_lookup_by_instance.json"),
        },
    }
    save_json(INDEX_DIR / "scene_summary.json", scene_summary)

    print("=" * 60)
    print("  对象注册表构建完成")
    print("=" * 60)
    print(f"  场景ID: {SCENE_ID}")
    print(f"  对象数量: {len(registry_objects)}")
    print(f"  Mesh对象: {mesh_object_count}")
    print(f"  仅Gaussian对象: {gaussian_only_count}")
    print(f"  输出目录: {TWIN_DIR}")
    print(f"  注册表: {OBJECTS_DIR / 'registry.json'}")
    print("=" * 60)


if __name__ == "__main__":
    build_registry()
