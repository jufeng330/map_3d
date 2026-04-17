#!/usr/bin/env python3
# 11_generate_object_footprints.py - 对象足迹生成模块
#
# 功能:
# 1. 基于对象 geometry/attributes/quality 生成对象二维 footprint
# 2. 更新每个对象的 products.json
# 3. 输出场景级 twin_objects.geojson，供 GIS / Web 平台直接加载
#
# 输入:
#   - twin/objects/registry.json
#   - twin/objects/<object_id>/geometry.json
#   - twin/objects/<object_id>/attributes.json
#   - twin/objects/<object_id>/quality.json
# 输出:
#   - twin/objects/<object_id>/footprint.geojson
#   - twin/objects/<object_id>/products.json
#   - twin/exports/twin_objects.geojson
#   - twin/index/scene_summary.json（增补 footprint_summary）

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
TWIN_DIR = resolve_path("TWIN_DIR", PROJECT_DIR / "output" / "twin")
DEFAULT_OUTPUT_ROOT = derive_output_root(TWIN_DIR, PROJECT_DIR / "output")
OUTPUT_DIR = resolve_path("OUTPUT_DIR", DEFAULT_OUTPUT_ROOT)
TWIN_DIR = resolve_path("TWIN_DIR", OUTPUT_DIR / "twin")
OBJECTS_DIR = TWIN_DIR / "objects"
INDEX_DIR = TWIN_DIR / "index"
EXPORTS_DIR = TWIN_DIR / "exports"

SCENE_ID = os.environ.get("SCENE_ID", PROJECT_DIR.name).strip() or PROJECT_DIR.name
VERSION = os.environ.get("TWIN_VERSION", "v1").strip() or "v1"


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


def relative_to_output(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(OUTPUT_DIR))
    except ValueError:
        return str(path)


def polygon_from_bounds(bounds_3d: dict[str, list[float]] | None) -> list[list[list[float]]] | None:
    if not bounds_3d:
        return None

    min_bounds = bounds_3d.get("min")
    max_bounds = bounds_3d.get("max")
    if not isinstance(min_bounds, list) or not isinstance(max_bounds, list):
        return None
    if len(min_bounds) != 3 or len(max_bounds) != 3:
        return None

    min_x, min_y = float(min_bounds[0]), float(min_bounds[1])
    max_x, max_y = float(max_bounds[0]), float(max_bounds[1])
    if max_x <= min_x or max_y <= min_y:
        return None

    ring = [
        [min_x, min_y],
        [max_x, min_y],
        [max_x, max_y],
        [min_x, max_y],
        [min_x, min_y],
    ]
    return [ring]


def polygon_area(polygon_coordinates: list[list[list[float]]] | None) -> float | None:
    if not polygon_coordinates:
        return None
    ring = polygon_coordinates[0]
    if len(ring) < 4:
        return None

    area = 0.0
    for idx in range(len(ring) - 1):
        x1, y1 = ring[idx]
        x2, y2 = ring[idx + 1]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def feature_from_object(
    registry_entry: dict[str, Any],
    geometry_payload: dict[str, Any],
    attributes_payload: dict[str, Any],
    quality_payload: dict[str, Any],
) -> dict[str, Any] | None:
    bounds_3d = geometry_payload.get("geometries", {}).get("bounds_3d")
    coordinates = polygon_from_bounds(bounds_3d)
    if not coordinates:
        return None

    object_id = registry_entry["object_id"]
    instance_id = registry_entry["instance_id"]
    quality = quality_payload.get("quality", {})
    size = attributes_payload.get("size", {})
    basic = attributes_payload.get("basic", {})
    semantic = attributes_payload.get("semantic", {})

    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": coordinates,
        },
        "properties": {
            "object_id": object_id,
            "instance_id": instance_id,
            "scene_id": SCENE_ID,
            "category": semantic.get("class_name", registry_entry.get("category")),
            "primary_geometry": attributes_payload.get("derived", {}).get("primary_geometry"),
            "num_gaussians": basic.get("num_gaussians"),
            "num_mesh_vertices": basic.get("num_mesh_vertices"),
            "num_mesh_faces": basic.get("num_mesh_faces"),
            "height": size.get("height"),
            "footprint_area_est": polygon_area(coordinates),
            "overall_score": quality.get("overall_score"),
            "mesh_score": quality.get("mesh_score"),
            "bbox_score": quality.get("bbox_score"),
            "quality_issues": quality_payload.get("issues", []),
            "crs_type": geometry_payload.get("crs", {}).get("type", "local_scene"),
        },
    }


def update_products_payload(
    object_dir: Path,
    object_id: str,
    feature_written: bool,
    footprint_path: Path | None,
) -> dict[str, Any]:
    products_path = object_dir / "products.json"
    products_payload = load_json(products_path, {"object_id": object_id, "products": {}})
    products = products_payload.setdefault("products", {})

    products["footprint"] = {
        "available": feature_written,
        "path": relative_to_output(footprint_path) if footprint_path and feature_written else None,
        "format": "GeoJSON" if feature_written else None,
        "method": "bbox_topdown_rect_mvp" if feature_written else None,
    }

    if "roof_polygon" not in products:
        products["roof_polygon"] = {
            "available": False,
            "path": None,
            "format": None,
        }
    if "thumbnail" not in products:
        products["thumbnail"] = {
            "available": False,
            "path": None,
        }

    products_payload["object_id"] = object_id
    products_payload["updated_at"] = iso_now()
    products_payload["version"] = VERSION
    save_json(products_path, products_payload)
    return products_payload


def update_attributes_derived(object_dir: Path, has_footprint: bool) -> None:
    attributes_path = object_dir / "attributes.json"
    attributes_payload = load_json(attributes_path, {})
    derived = attributes_payload.setdefault("derived", {})
    derived["has_footprint"] = has_footprint
    attributes_payload["updated_at"] = iso_now()
    save_json(attributes_path, attributes_payload)


def merge_scene_summary(scene_summary: dict[str, Any], footprint_summary: dict[str, Any]) -> dict[str, Any]:
    merged = dict(scene_summary)
    merged["updated_at"] = iso_now()
    merged["footprint_summary"] = footprint_summary
    return merged


def build_footprint_summary(feature_count: int, missing_bounds_count: int, total_area: float) -> dict[str, Any]:
    return {
        "scene_id": SCENE_ID,
        "version": VERSION,
        "feature_count": feature_count,
        "missing_bounds_count": missing_bounds_count,
        "total_footprint_area_est": total_area,
        "updated_at": iso_now(),
    }


def main() -> None:
    print(f"PROJECT_DIR: {PROJECT_DIR}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"TWIN_DIR: {TWIN_DIR}")

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    registry = load_json(OBJECTS_DIR / "registry.json", None)
    if not registry:
        raise FileNotFoundError("未找到 twin/objects/registry.json，请先运行 08_build_object_registry.py")

    registry_objects = registry.get("objects", [])
    if not registry_objects:
        raise ValueError("registry.json 中没有对象记录")

    features: list[dict[str, Any]] = []
    missing_bounds_count = 0
    total_area = 0.0

    for registry_entry in registry_objects:
        object_id = registry_entry["object_id"]
        object_dir = OBJECTS_DIR / object_id
        object_dir.mkdir(parents=True, exist_ok=True)

        geometry_payload = load_json(object_dir / "geometry.json", {})
        attributes_payload = load_json(object_dir / "attributes.json", {})
        quality_payload = load_json(object_dir / "quality.json", {})

        feature = feature_from_object(registry_entry, geometry_payload, attributes_payload, quality_payload)
        footprint_path = object_dir / "footprint.geojson"

        if feature is None:
            missing_bounds_count += 1
            update_products_payload(object_dir, object_id, False, None)
            update_attributes_derived(object_dir, False)
            continue

        footprint_fc = {
            "type": "FeatureCollection",
            "features": [feature],
        }
        save_json(footprint_path, footprint_fc)
        update_products_payload(object_dir, object_id, True, footprint_path)
        update_attributes_derived(object_dir, True)

        area = feature["properties"].get("footprint_area_est")
        if isinstance(area, (int, float)):
            total_area += float(area)

        features.append(feature)

    scene_fc = {
        "type": "FeatureCollection",
        "name": "twin_objects",
        "crs": {
            "type": "name",
            "properties": {
                "name": "local_scene",
            },
        },
        "features": features,
    }
    save_json(EXPORTS_DIR / "twin_objects.geojson", scene_fc)

    footprint_summary = build_footprint_summary(len(features), missing_bounds_count, total_area)
    save_json(INDEX_DIR / "object_footprint_summary.json", footprint_summary)

    scene_summary_path = INDEX_DIR / "scene_summary.json"
    scene_summary = load_json(scene_summary_path, {})
    save_json(scene_summary_path, merge_scene_summary(scene_summary, footprint_summary))

    print("=" * 60)
    print("  对象足迹生成完成")
    print("=" * 60)
    print(f"  场景ID: {SCENE_ID}")
    print(f"  足迹数量: {len(features)}")
    print(f"  缺失bounds对象数: {missing_bounds_count}")
    print(f"  总估算面积: {total_area:.3f}")
    print(f"  场景GeoJSON: {EXPORTS_DIR / 'twin_objects.geojson'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
