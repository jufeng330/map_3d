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
import math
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


def read_xy_from_simple_binary_ply(ply_path: Path) -> np.ndarray | None:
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
            if property_names[:3] != ["x", "y", "z"]:
                return None

            arr = np.fromfile(f, dtype=np.float32, count=vertex_count * len(property_names))
            if arr.size != vertex_count * len(property_names):
                return None

            arr = arr.reshape(vertex_count, len(property_names))
            return arr[:, :2]
    except Exception:
        return None


def convex_hull_ring(points_xy: np.ndarray) -> list[list[float]] | None:
    if points_xy is None or len(points_xy) < 3:
        return None

    pts = sorted({(float(x), float(y)) for x, y in points_xy.tolist()})
    if len(pts) < 3:
        return None

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return None

    ring = [[x, y] for x, y in hull]
    ring.append([hull[0][0], hull[0][1]])
    return ring


def compute_local_scene_bounds(registry_objects: list[dict[str, Any]]) -> dict[str, float] | None:
    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf

    for entry in registry_objects:
        object_id = entry["object_id"]
        geometry_payload = load_json(OBJECTS_DIR / object_id / "geometry.json", {})
        bounds = geometry_payload.get("geometries", {}).get("bounds_3d")
        if not bounds:
            continue
        bmin = bounds.get("min")
        bmax = bounds.get("max")
        if not isinstance(bmin, list) or not isinstance(bmax, list) or len(bmin) < 2 or len(bmax) < 2:
            continue
        min_x = min(min_x, float(bmin[0]))
        min_y = min(min_y, float(bmin[1]))
        max_x = max(max_x, float(bmax[0]))
        max_y = max(max_y, float(bmax[1]))

    if not all(math.isfinite(v) for v in [min_x, min_y, max_x, max_y]):
        return None
    if max_x <= min_x or max_y <= min_y:
        return None
    return {"min_x": min_x, "min_y": min_y, "max_x": max_x, "max_y": max_y}


def compute_vector_extent(vector_geojson: Path) -> tuple[dict[str, float] | None, dict[str, Any] | None]:
    payload = load_json(vector_geojson, {})
    features = payload.get("features", []) if isinstance(payload, dict) else []
    if not features:
        return None, None

    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf

    for feat in features:
        geom = feat.get("geometry", {}) if isinstance(feat, dict) else {}
        if geom.get("type") != "Polygon":
            continue
        for ring in geom.get("coordinates", []):
            for coord in ring:
                if not isinstance(coord, list) or len(coord) < 2:
                    continue
                x, y = float(coord[0]), float(coord[1])
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                max_x = max(max_x, x)
                max_y = max(max_y, y)

    if not all(math.isfinite(v) for v in [min_x, min_y, max_x, max_y]):
        return None, payload.get("crs")
    if max_x <= min_x or max_y <= min_y:
        return None, payload.get("crs")
    return {"min_x": min_x, "min_y": min_y, "max_x": max_x, "max_y": max_y}, payload.get("crs")


def remap_ring_coordinates(
    ring: list[list[float]],
    src_bounds: dict[str, float] | None,
    dst_bounds: dict[str, float] | None,
) -> list[list[float]]:
    if src_bounds is None or dst_bounds is None:
        return ring

    sx = src_bounds["max_x"] - src_bounds["min_x"]
    sy = src_bounds["max_y"] - src_bounds["min_y"]
    dx = dst_bounds["max_x"] - dst_bounds["min_x"]
    dy = dst_bounds["max_y"] - dst_bounds["min_y"]
    if sx <= 0 or sy <= 0 or dx <= 0 or dy <= 0:
        return ring

    mapped: list[list[float]] = []
    for x, y in ring:
        tx = (x - src_bounds["min_x"]) / sx
        ty = (y - src_bounds["min_y"]) / sy
        mx = dst_bounds["min_x"] + tx * dx
        my = dst_bounds["min_y"] + ty * dy
        mapped.append([mx, my])
    return mapped


def polygon_from_instance_geometry(
    geometry_payload: dict[str, Any],
    src_bounds: dict[str, float] | None,
    dst_bounds: dict[str, float] | None,
) -> tuple[list[list[list[float]]] | None, str]:
    gaussian_rel = geometry_payload.get("geometries", {}).get("gaussian_subset", {}).get("ply")
    if isinstance(gaussian_rel, str):
        xy = read_xy_from_simple_binary_ply(OUTPUT_DIR / gaussian_rel)
        ring = convex_hull_ring(xy) if xy is not None else None
        if ring is not None:
            ring = remap_ring_coordinates(ring, src_bounds, dst_bounds)
            return [ring], "gaussian_xy_convex_hull"

    bounds_3d = geometry_payload.get("geometries", {}).get("bounds_3d")
    coords = polygon_from_bounds(bounds_3d)
    if coords is None:
        return None, "none"
    remapped_ring = remap_ring_coordinates(coords[0], src_bounds, dst_bounds)
    return [remapped_ring], "bbox_topdown_rect_fallback"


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


def polygon_area_m2_from_lonlat(polygon_coordinates: list[list[list[float]]] | None) -> float | None:
    area_deg2 = polygon_area(polygon_coordinates)
    if area_deg2 is None:
        return None

    ring = polygon_coordinates[0]
    if len(ring) < 4:
        return None

    lats = [float(pt[1]) for pt in ring[:-1]]
    if not lats:
        return None
    center_lat = sum(lats) / len(lats)

    meters_per_deg_lat = 111320.0
    meters_per_deg_lon = 111320.0 * math.cos(math.radians(center_lat))
    return float(area_deg2 * meters_per_deg_lat * meters_per_deg_lon)


def ring_centroid(ring: list[list[float]]) -> tuple[float, float] | None:
    if len(ring) < 4:
        return None

    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross

    if abs(area2) < 1e-12:
        xs = [pt[0] for pt in ring[:-1]]
        ys = [pt[1] for pt in ring[:-1]]
        return (sum(xs) / len(xs), sum(ys) / len(ys)) if xs and ys else None

    area = area2 * 0.5
    return (cx / (6.0 * area), cy / (6.0 * area))


def point_in_ring(point: tuple[float, float], ring: list[list[float]]) -> bool:
    x, y = point
    inside = False
    n = len(ring)
    if n < 4:
        return False

    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def load_vector_catalog(vector_geojson: Path) -> list[dict[str, Any]]:
    payload = load_json(vector_geojson, {})
    features = payload.get("features", []) if isinstance(payload, dict) else []
    catalog: list[dict[str, Any]] = []

    for feat in features:
        if not isinstance(feat, dict):
            continue
        geom = feat.get("geometry", {})
        if geom.get("type") != "Polygon":
            continue
        coords = geom.get("coordinates", [])
        if not coords or not isinstance(coords[0], list):
            continue
        ring = coords[0]
        cent = ring_centroid(ring)
        if cent is None:
            continue
        props = feat.get("properties", {})
        catalog.append(
            {
                "centroid": cent,
                "object_class": props.get("object_class", "unknown"),
                "det_confidence": props.get("det_confidence"),
            }
        )
    return catalog


def infer_category_from_vectors(
    coordinates: list[list[list[float]]],
    vector_catalog: list[dict[str, Any]],
) -> tuple[str | None, str, float | None]:
    if not coordinates or not vector_catalog:
        return None, "fallback_registry", None

    ring = coordinates[0]
    votes: dict[str, int] = {}
    conf_sum: dict[str, float] = {}
    inside_count = 0

    for item in vector_catalog:
        c = item["centroid"]
        if point_in_ring(c, ring):
            cls = str(item.get("object_class") or "unknown")
            votes[cls] = votes.get(cls, 0) + 1
            conf = item.get("det_confidence")
            if isinstance(conf, (int, float)):
                conf_sum[cls] = conf_sum.get(cls, 0.0) + float(conf)
            inside_count += 1

    if inside_count > 0 and votes:
        ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
        best_cls, best_cnt = ranked[0]
        confidence = best_cnt / inside_count
        return best_cls, "vector_centroid_vote_inside", float(confidence)

    poly_cent = ring_centroid(ring)
    if poly_cent is None:
        return None, "fallback_registry", None

    def dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        return dx * dx + dy * dy

    nearest = min(vector_catalog, key=lambda it: dist2(poly_cent, it["centroid"]))
    nearest_cls = str(nearest.get("object_class") or "unknown")
    nearest_conf = nearest.get("det_confidence")
    return nearest_cls, "nearest_vector_centroid", float(nearest_conf) if isinstance(nearest_conf, (int, float)) else None


def feature_from_object(
    registry_entry: dict[str, Any],
    geometry_payload: dict[str, Any],
    attributes_payload: dict[str, Any],
    quality_payload: dict[str, Any],
    src_bounds: dict[str, float] | None,
    dst_bounds: dict[str, float] | None,
    vector_catalog: list[dict[str, Any]],
) -> dict[str, Any] | None:
    coordinates, footprint_method = polygon_from_instance_geometry(geometry_payload, src_bounds, dst_bounds)
    if not coordinates:
        return None

    object_id = registry_entry["object_id"]
    instance_id = registry_entry["instance_id"]
    quality = quality_payload.get("quality", {})
    size = attributes_payload.get("size", {})
    basic = attributes_payload.get("basic", {})
    semantic = attributes_payload.get("semantic", {})
    inferred_category, category_source, category_confidence = infer_category_from_vectors(coordinates, vector_catalog)
    category = inferred_category or semantic.get("class_name") or registry_entry.get("category")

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
            "category": category,
            "category_source": category_source,
            "category_confidence": category_confidence,
            "primary_geometry": attributes_payload.get("derived", {}).get("primary_geometry"),
            "num_gaussians": basic.get("num_gaussians"),
            "num_mesh_vertices": basic.get("num_mesh_vertices"),
            "num_mesh_faces": basic.get("num_mesh_faces"),
            "height": size.get("height"),
            "footprint_area_est": polygon_area(coordinates),
            "footprint_area_m2": polygon_area_m2_from_lonlat(coordinates) if dst_bounds is not None else None,
            "overall_score": quality.get("overall_score"),
            "mesh_score": quality.get("mesh_score"),
            "bbox_score": quality.get("bbox_score"),
            "quality_issues": quality_payload.get("issues", []),
            "crs_type": "vector_crs_remapped" if dst_bounds is not None else geometry_payload.get("crs", {}).get("type", "local_scene"),
            "footprint_method": footprint_method,
        },
    }


def update_semantic_category(object_dir: Path, category: str, category_source: str, category_confidence: float | None) -> None:
    attributes_path = object_dir / "attributes.json"
    attributes_payload = load_json(attributes_path, {})
    semantic = attributes_payload.setdefault("semantic", {})
    semantic["class_name"] = category
    semantic["class_source"] = category_source
    semantic["class_confidence"] = category_confidence
    attributes_payload["updated_at"] = iso_now()
    save_json(attributes_path, attributes_payload)

    object_path = object_dir / "object.json"
    object_payload = load_json(object_path, {})
    object_payload["category"] = category
    object_payload["category_confidence"] = category_confidence
    lifecycle = object_payload.setdefault("lifecycle", {})
    lifecycle["updated_at"] = iso_now()
    save_json(object_path, object_payload)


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


def build_footprint_summary(feature_count: int, missing_bounds_count: int, total_area: float, total_area_m2: float | None) -> dict[str, Any]:
    return {
        "scene_id": SCENE_ID,
        "version": VERSION,
        "feature_count": feature_count,
        "missing_bounds_count": missing_bounds_count,
        "total_footprint_area_est": total_area,
        "total_footprint_area_m2": total_area_m2,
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

    vector_extent, vector_crs = compute_vector_extent(OUTPUT_DIR / "vectors_vr" / "object_vectors.geojson")
    vector_catalog = load_vector_catalog(OUTPUT_DIR / "vectors_vr" / "object_vectors.geojson")
    local_extent = compute_local_scene_bounds(registry_objects)

    features: list[dict[str, Any]] = []
    missing_bounds_count = 0
    total_area = 0.0
    total_area_m2 = 0.0
    has_area_m2 = False

    for registry_entry in registry_objects:
        object_id = registry_entry["object_id"]
        object_dir = OBJECTS_DIR / object_id
        object_dir.mkdir(parents=True, exist_ok=True)

        geometry_payload = load_json(object_dir / "geometry.json", {})
        attributes_payload = load_json(object_dir / "attributes.json", {})
        quality_payload = load_json(object_dir / "quality.json", {})

        feature = feature_from_object(
            registry_entry,
            geometry_payload,
            attributes_payload,
            quality_payload,
            local_extent,
            vector_extent,
            vector_catalog,
        )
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
        category = feature["properties"].get("category")
        category_source = feature["properties"].get("category_source", "fallback_registry")
        category_conf = feature["properties"].get("category_confidence")
        if isinstance(category, str) and category:
            update_semantic_category(object_dir, category, category_source, category_conf)

        area = feature["properties"].get("footprint_area_est")
        if isinstance(area, (int, float)):
            total_area += float(area)

        area_m2 = feature["properties"].get("footprint_area_m2")
        if isinstance(area_m2, (int, float)):
            total_area_m2 += float(area_m2)
            has_area_m2 = True

        features.append(feature)

    scene_fc = {
        "type": "FeatureCollection",
        "name": "twin_objects",
        "crs": vector_crs if vector_crs else {
            "type": "name",
            "properties": {
                "name": "local_scene",
            },
        },
        "features": features,
    }
    save_json(EXPORTS_DIR / "twin_objects.geojson", scene_fc)

    footprint_summary = build_footprint_summary(
        len(features),
        missing_bounds_count,
        total_area,
        total_area_m2 if has_area_m2 else None,
    )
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
    if has_area_m2:
        print(f"  总估算面积(平方米): {total_area_m2:.3f}")
    print(f"  场景GeoJSON: {EXPORTS_DIR / 'twin_objects.geojson'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
