#!/usr/bin/env python3
# 10_evaluate_object_quality.py - 对象质量评估模块
#
# 功能:
# 1. 基于对象注册表、attributes、geometry 计算对象质量评分
# 2. 更新每个对象的 quality.json
# 3. 输出场景级质量汇总，供交付过滤和前端筛选使用
#
# 输入:
#   - twin/objects/registry.json
#   - twin/objects/<object_id>/geometry.json
#   - twin/objects/<object_id>/attributes.json
#   - grouping/instance_info.json
#   - mesh/instances/instance_meshes.json
# 输出:
#   - twin/objects/<object_id>/quality.json
#   - twin/index/object_quality_summary.json
#   - twin/index/scene_summary.json（增补 quality_summary）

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

SCENE_ID = os.environ.get("SCENE_ID", PROJECT_DIR.name).strip() or PROJECT_DIR.name
VERSION = os.environ.get("TWIN_VERSION", "v1").strip() or "v1"

# 通用物理对象的默认高度阈值（非建筑物阈值）
HEIGHT_IDEAL_MIN = float(os.environ.get("QUALITY_HEIGHT_IDEAL_MIN", "0.3"))
HEIGHT_IDEAL_MAX = float(os.environ.get("QUALITY_HEIGHT_IDEAL_MAX", "20.0"))
HEIGHT_MIN_ACCEPT = float(os.environ.get("QUALITY_HEIGHT_MIN_ACCEPT", "0.2"))
HEIGHT_MAX_ACCEPT = float(os.environ.get("QUALITY_HEIGHT_MAX_ACCEPT", "40.0"))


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


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def safe_round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 4)


def score_gaussian_count(num_gaussians: int) -> float:
    if num_gaussians <= 0:
        return 0.0
    if num_gaussians >= 10000:
        return 1.0
    return clamp01(num_gaussians / 10000.0)


def score_mesh_faces(num_faces: int) -> float:
    if num_faces <= 0:
        return 0.0
    if num_faces >= 10000:
        return 1.0
    return clamp01(num_faces / 10000.0)


def score_mesh_vertices(num_vertices: int) -> float:
    if num_vertices <= 0:
        return 0.0
    if num_vertices >= 5000:
        return 1.0
    return clamp01(num_vertices / 5000.0)


def score_bbox_reasonableness(width: float | None, length: float | None, height: float | None) -> float:
    if width is None or length is None or height is None:
        return 0.0
    if width <= 0 or length <= 0 or height <= 0:
        return 0.0

    max_dim = max(width, length, height)
    min_dim = min(width, length, height)
    if min_dim <= 0:
        return 0.0

    aspect_ratio = max_dim / min_dim
    if aspect_ratio <= 10:
        return 1.0
    if aspect_ratio >= 100:
        return 0.0
    return clamp01(1.0 - (aspect_ratio - 10) / 90.0)


def score_height_reasonableness(height: float | None) -> float:
    if height is None or height <= 0:
        return 0.0
    if HEIGHT_IDEAL_MIN <= height <= HEIGHT_IDEAL_MAX:
        return 1.0
    if height < HEIGHT_IDEAL_MIN:
        return clamp01(height / max(HEIGHT_IDEAL_MIN, 1e-6))

    decay_span = max(HEIGHT_MAX_ACCEPT - HEIGHT_IDEAL_MAX, 1e-6)
    return clamp01(1.0 - min((height - HEIGHT_IDEAL_MAX) / decay_span, 1.0))


def merge_scene_summary(scene_summary: dict[str, Any], quality_summary: dict[str, Any]) -> dict[str, Any]:
    merged = dict(scene_summary)
    merged["updated_at"] = iso_now()
    merged["quality_summary"] = quality_summary
    return merged


def evaluate_quality_for_object(
    registry_entry: dict[str, Any],
    instance_info_map: dict[str, Any],
    mesh_info_map: dict[str, Any],
) -> dict[str, Any]:
    object_id = registry_entry["object_id"]
    instance_id = registry_entry["instance_id"]
    object_dir = OBJECTS_DIR / object_id

    attributes_payload = load_json(object_dir / "attributes.json", {})
    geometry_payload = load_json(object_dir / "geometry.json", {})
    existing_quality = load_json(object_dir / "quality.json", {})

    instance_info = instance_info_map.get(str(instance_id), {})
    mesh_info = mesh_info_map.get(str(instance_id), {})

    basic = attributes_payload.get("basic", {})
    size = attributes_payload.get("size", {})
    derived = attributes_payload.get("derived", {})

    num_gaussians = int(basic.get("num_gaussians", 0) or 0)
    num_mesh_vertices = int(basic.get("num_mesh_vertices", 0) or 0)
    num_mesh_faces = int(basic.get("num_mesh_faces", 0) or 0)
    has_mesh = bool(derived.get("has_mesh"))
    is_fallback_mesh = bool(derived.get("is_fallback_mesh"))
    mesh_method = basic.get("mesh_method")

    width = size.get("width")
    length = size.get("length")
    height = size.get("height")
    height_method = size.get("height_method")

    grouping_score = score_gaussian_count(num_gaussians)
    mesh_face_score = score_mesh_faces(num_mesh_faces)
    mesh_vertex_score = score_mesh_vertices(num_mesh_vertices)
    mesh_score = (mesh_face_score + mesh_vertex_score) / 2 if has_mesh and not is_fallback_mesh else 0.0
    bbox_score = score_bbox_reasonableness(width, length, height)
    height_score = score_height_reasonableness(height)
    observation_coverage_score = None

    weighted_scores = [
        (grouping_score, 0.35),
        (bbox_score, 0.20),
        (height_score, 0.15),
    ]
    if has_mesh:
        weighted_scores.append((mesh_score, 0.30))
    else:
        weighted_scores.append((0.0, 0.30))

    total_weight = sum(weight for _, weight in weighted_scores)
    overall_score = sum(score * weight for score, weight in weighted_scores) / total_weight if total_weight else 0.0

    issues: list[str] = []
    if num_gaussians < 200:
        issues.append("low_gaussian_count")
    if not has_mesh:
        issues.append("mesh_missing")
    elif is_fallback_mesh:
        issues.append("mesh_fallback_only")
    else:
        if num_mesh_faces < 100:
            issues.append("mesh_too_sparse")
        if num_mesh_vertices < 50:
            issues.append("mesh_vertices_too_few")
    if width is None or length is None or height is None:
        issues.append("bounds_missing")
    else:
        if width <= 0 or length <= 0 or height <= 0:
            issues.append("invalid_bbox")
        else:
            max_dim = max(width, length, height)
            min_dim = min(width, length, height)
            if min_dim > 0 and max_dim / min_dim > 20:
                issues.append("bbox_aspect_ratio_extreme")
            if height < HEIGHT_MIN_ACCEPT:
                issues.append("height_too_low")
            elif height > HEIGHT_MAX_ACCEPT:
                issues.append("height_too_high")

    bounds_3d = geometry_payload.get("geometries", {}).get("bounds_3d")

    quality_payload = {
        "object_id": object_id,
        "instance_id": instance_id,
        "scene_id": SCENE_ID,
        "quality": {
            "overall_score": safe_round(overall_score),
            "grouping_score": safe_round(grouping_score),
            "mesh_score": safe_round(mesh_score),
            "bbox_score": safe_round(bbox_score),
            "height_score": safe_round(height_score),
            "observation_coverage_score": observation_coverage_score,
        },
        "evidence": {
            "num_supporting_views": existing_quality.get("evidence", {}).get("num_supporting_views"),
            "num_mask_votes": existing_quality.get("evidence", {}).get("num_mask_votes"),
            "gaussian_count": num_gaussians,
            "mesh_vertices": num_mesh_vertices,
            "mesh_faces": num_mesh_faces,
            "mesh_method": mesh_method,
            "is_fallback_mesh": is_fallback_mesh,
            "mesh_is_watertight": existing_quality.get("evidence", {}).get("mesh_is_watertight"),
            "bounds_3d": bounds_3d,
            "height_method": height_method,
            "instance_info_present": bool(instance_info),
            "mesh_info_present": bool(mesh_info),
        },
        "issues": issues,
        "updated_at": iso_now(),
        "version": VERSION,
    }

    return quality_payload


def build_quality_summary(quality_rows: list[dict[str, Any]]) -> dict[str, Any]:
    object_count = len(quality_rows)
    if object_count == 0:
        return {
            "scene_id": SCENE_ID,
            "version": VERSION,
            "object_count": 0,
            "scored_object_count": 0,
            "score_stats": None,
            "issue_counts": {},
            "updated_at": iso_now(),
        }

    scores: list[float] = []
    issue_counts: dict[str, int] = {}
    mesh_ready_count = 0
    high_quality_count = 0

    for row in quality_rows:
        quality = row.get("quality", {})
        overall_score = quality.get("overall_score")
        if isinstance(overall_score, (int, float)):
            score = float(overall_score)
            scores.append(score)
            if score >= 0.7:
                high_quality_count += 1

        evidence = row.get("evidence", {})
        if evidence.get("mesh_info_present") and not evidence.get("is_fallback_mesh"):
            mesh_ready_count += 1

        for issue in row.get("issues", []):
            issue_counts[issue] = issue_counts.get(issue, 0) + 1

    score_stats = None
    if scores:
        score_stats = {
            "min": min(scores),
            "max": max(scores),
            "mean": sum(scores) / len(scores),
            "sum": sum(scores),
        }

    return {
        "scene_id": SCENE_ID,
        "version": VERSION,
        "object_count": object_count,
        "scored_object_count": len(scores),
        "mesh_ready_count": mesh_ready_count,
        "high_quality_count": high_quality_count,
        "score_stats": score_stats,
        "issue_counts": issue_counts,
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

    quality_rows: list[dict[str, Any]] = []

    for registry_entry in registry_objects:
        object_id = registry_entry["object_id"]
        object_dir = OBJECTS_DIR / object_id
        object_dir.mkdir(parents=True, exist_ok=True)

        quality_payload = evaluate_quality_for_object(registry_entry, instance_info_map, mesh_info_map)
        save_json(object_dir / "quality.json", quality_payload)
        quality_rows.append(quality_payload)

    quality_summary = build_quality_summary(quality_rows)
    save_json(INDEX_DIR / "object_quality_summary.json", quality_summary)

    scene_summary_path = INDEX_DIR / "scene_summary.json"
    scene_summary = load_json(scene_summary_path, {})
    save_json(scene_summary_path, merge_scene_summary(scene_summary, quality_summary))

    print("=" * 60)
    print("  对象质量评估完成")
    print("=" * 60)
    print(f"  场景ID: {SCENE_ID}")
    print(f"  对象数量: {len(quality_rows)}")
    print(f"  高质量对象数: {quality_summary['high_quality_count']}")
    print(f"  Mesh可用对象数: {quality_summary['mesh_ready_count']}")
    print(f"  输出汇总: {INDEX_DIR / 'object_quality_summary.json'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
