#!/usr/bin/env python3
"""
Inspect end-to-end pipeline outputs and print a compact quality report.

Usage:
  python tools/inspect_results.py
  python tools/inspect_results.py --output-dir /path/to/output
  python tools/inspect_results.py --json-out /tmp/report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path("/mnt/github/map_data_processing/data/sheffield_output")


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def file_exists(path: Path) -> bool:
    return path.exists() and path.is_file()


def score_level(ok: bool, warn: bool = False) -> str:
    if ok and not warn:
        return "PASS"
    if warn:
        return "WARN"
    return "FAIL"


def evaluate_step_1(output_dir: Path) -> dict[str, Any]:
    colmap = output_dir / "colmap" / "sparse" / "0"
    required = ["cameras.bin", "images.bin", "points3D.bin"]
    missing = [name for name in required if not file_exists(colmap / name)]
    ok = len(missing) == 0
    return {
        "step": "1_colmap",
        "status": score_level(ok),
        "details": {"missing_files": missing},
        "rationale": "SfM binaries complete" if ok else "Missing SfM core outputs",
    }


def evaluate_step_2(output_dir: Path) -> dict[str, Any]:
    ply = output_dir / "3dgs" / "point_cloud.ply"
    vertex_count = None
    if file_exists(ply):
        try:
            with ply.open("rb") as f:
                for raw in f:
                    line = raw.decode("ascii", errors="ignore").strip()
                    if line.startswith("element vertex "):
                        vertex_count = int(line.split()[-1])
                    if line == "end_header":
                        break
        except Exception:
            vertex_count = None
    ok = file_exists(ply) and isinstance(vertex_count, int) and vertex_count > 1000
    warn = file_exists(ply) and (vertex_count is None or (isinstance(vertex_count, int) and vertex_count <= 1000))
    return {
        "step": "2_3dgs",
        "status": score_level(ok, warn=warn),
        "details": {"point_cloud_exists": file_exists(ply), "vertex_count": vertex_count},
        "rationale": "Dense point cloud exists" if ok else "Point cloud missing or too small",
    }


def evaluate_step_3_4(output_dir: Path) -> dict[str, Any]:
    det_dir = output_dir / "detection" / "predict"
    label_dir = det_dir / "labels"
    seg_dir = output_dir / "segmentation_vr"
    pred_images = []
    labels = []
    if det_dir.exists():
        pred_images = list(det_dir.glob("*.jpg")) + list(det_dir.glob("*.JPG"))
    if label_dir.exists():
        labels = list(label_dir.glob("*.txt"))
    combined = list(seg_dir.glob("*_combined_mask.png")) if seg_dir.exists() else []
    seg_log = load_json(seg_dir / "segmentation_log.json", [])
    ok_count = sum(1 for x in seg_log if isinstance(x, dict) and "image" in x)
    err_count = sum(1 for x in seg_log if isinstance(x, dict) and "error" in x)
    warn_count = sum(1 for x in seg_log if isinstance(x, dict) and "warning" in x)

    ok = len(pred_images) > 0 and len(combined) > 0 and err_count == 0
    warn = ok and warn_count > 0
    return {
        "step": "3_4_detection_segmentation",
        "status": score_level(ok, warn=warn),
        "details": {
            "pred_images": len(pred_images),
            "label_files": len(labels),
            "combined_masks": len(combined),
            "seg_ok": ok_count,
            "seg_warn": warn_count,
            "seg_err": err_count,
        },
        "rationale": "Detection and segmentation produced masks" if ok else "Missing predictions or segmentation errors",
    }


def evaluate_step_5(output_dir: Path) -> dict[str, Any]:
    report_path = output_dir / "vectors_vr" / "vector_report.json"
    report = load_json(report_path, {})
    total = int(report.get("total_features", 0) or 0)
    stats = report.get("statistics", {})
    height_stats = stats.get("height", {}) if isinstance(stats, dict) else {}
    height_min = height_stats.get("min")
    height_max = height_stats.get("max")
    deferred = report.get("height_source_distribution", {}).get("deferred_to_step9", 0)

    ok = total > 0
    warn = ok and (height_min is None and height_max is None)
    return {
        "step": "5_vectors",
        "status": score_level(ok, warn=warn),
        "details": {
            "total_features": total,
            "height_min": height_min,
            "height_max": height_max,
            "deferred_height_count": deferred,
        },
        "rationale": "Vector outputs generated" if ok else "Vector output missing or empty",
    }


def evaluate_step_6(output_dir: Path) -> dict[str, Any]:
    stats = load_json(output_dir / "grouping" / "grouping_stats.json", {})
    assign_rate = float(stats.get("assignment_rate_after_knn", 0.0) or 0.0)
    matched = int(stats.get("matched_mask_count", 0) or 0)
    saved = int(stats.get("instance_count_saved", 0) or 0)

    ok = assign_rate >= 0.7 and matched > 0 and saved > 0
    warn = not ok and assign_rate >= 0.5 and matched > 0
    return {
        "step": "6_grouping",
        "status": score_level(ok, warn=warn),
        "details": {
            "assignment_rate_after_knn": assign_rate,
            "matched_mask_count": matched,
            "instance_count_saved": saved,
        },
        "rationale": "Instance grouping has strong coverage" if ok else "Grouping coverage/instances are low",
    }


def evaluate_step_7(output_dir: Path) -> dict[str, Any]:
    summary = load_json(output_dir / "mesh" / "instances" / "instance_mesh_summary.json", {})
    generated = int(summary.get("generated_mesh_instances", 0) or 0)
    failures = int(summary.get("mesh_failure_count", 0) or 0)
    fallback = int(summary.get("fallback_mesh_count", 0) or 0)

    ok = generated > 0 and failures == 0
    warn = generated > 0 and failures > 0
    return {
        "step": "7_mesh",
        "status": score_level(ok, warn=warn),
        "details": {
            "generated_mesh_instances": generated,
            "mesh_failure_count": failures,
            "fallback_mesh_count": fallback,
        },
        "rationale": "Mesh extraction succeeded" if ok else "Mesh generation failed or empty",
    }


def evaluate_step_8_11(output_dir: Path) -> dict[str, Any]:
    scene = load_json(output_dir / "twin" / "index" / "scene_summary.json", {})
    attr = load_json(output_dir / "twin" / "index" / "object_attribute_summary.json", {})
    quality = load_json(output_dir / "twin" / "index" / "object_quality_summary.json", {})
    export_geojson = output_dir / "twin" / "exports" / "twin_objects.geojson"

    obj_count = int(scene.get("object_count", 0) or 0)
    high_quality = int(quality.get("high_quality_count", 0) or 0)
    issue_counts = quality.get("issue_counts", {}) if isinstance(quality.get("issue_counts", {}), dict) else {}
    height_stats = attr.get("height_stats", {}) if isinstance(attr.get("height_stats", {}), dict) else {}

    ok = obj_count > 0 and file_exists(export_geojson)
    warn = ok and high_quality < max(1, int(obj_count * 0.25))
    return {
        "step": "8_11_twin",
        "status": score_level(ok, warn=warn),
        "details": {
            "object_count": obj_count,
            "high_quality_count": high_quality,
            "height_stats": height_stats,
            "issue_counts": issue_counts,
            "export_geojson_exists": file_exists(export_geojson),
        },
        "rationale": "Twin outputs and summaries are ready" if ok else "Twin registry/export missing",
    }


def overall_rating(step_results: list[dict[str, Any]]) -> dict[str, Any]:
    points = {"PASS": 1.0, "WARN": 0.6, "FAIL": 0.0}
    total = sum(points.get(step["status"], 0.0) for step in step_results)
    score = total / max(len(step_results), 1)
    if score >= 0.9:
        grade = "A"
    elif score >= 0.75:
        grade = "B"
    elif score >= 0.6:
        grade = "C"
    elif score >= 0.4:
        grade = "D"
    else:
        grade = "E"
    return {"score": round(score, 4), "grade": grade}


def print_report(output_dir: Path, step_results: list[dict[str, Any]], overall: dict[str, Any]) -> None:
    print("=" * 72)


def build_markdown_report(output_dir: Path, step_results: list[dict[str, Any]], overall: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Pipeline Output Inspection")
    lines.append("")
    lines.append(f"- Output dir: `{output_dir}`")
    lines.append(f"- Overall grade: **{overall['grade']}**")
    lines.append(f"- Overall score: **{overall['score']}**")
    lines.append("")
    lines.append("## Step Results")
    lines.append("")
    lines.append("| Step | Status | Rationale |")
    lines.append("|---|---|---|")
    for step in step_results:
        lines.append(f"| `{step['step']}` | **{step['status']}** | {step['rationale']} |")

    lines.append("")
    lines.append("## Step Details")
    lines.append("")
    for step in step_results:
        lines.append(f"### {step['step']} ({step['status']})")
        details = step.get("details", {})
        if not details:
            lines.append("- (no details)")
        else:
            for key, value in details.items():
                lines.append(f"- {key}: `{value}`")
        lines.append("")

    return "\n".join(lines)
    print("Pipeline Output Inspection")
    print("=" * 72)
    print(f"Output dir: {output_dir}")
    print(f"Overall grade: {overall['grade']} (score={overall['score']})")
    print("-" * 72)
    for step in step_results:
        print(f"[{step['status']}] {step['step']}: {step['rationale']}")
        details = step.get("details", {})
        if details:
            detail_parts = [f"{k}={v}" for k, v in details.items()]
            print("  " + ", ".join(detail_parts))
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect pipeline output quality and step reasonableness.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Pipeline output root path (default: /mnt/github/map_data_processing/data/sheffield_output)",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional path to write inspection report JSON",
    )
    parser.add_argument(
        "--markdown-out",
        default="",
        help="Optional path to write inspection report markdown",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    steps = [
        evaluate_step_1(output_dir),
        evaluate_step_2(output_dir),
        evaluate_step_3_4(output_dir),
        evaluate_step_5(output_dir),
        evaluate_step_6(output_dir),
        evaluate_step_7(output_dir),
        evaluate_step_8_11(output_dir),
    ]
    overall = overall_rating(steps)

    print_report(output_dir, steps, overall)

    if args.json_out:
        out = Path(args.json_out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "output_dir": str(output_dir),
            "overall": overall,
            "steps": steps,
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report: {out}")

    if args.markdown_out:
        md_out = Path(args.markdown_out).expanduser().resolve()
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(build_markdown_report(output_dir, steps, overall), encoding="utf-8")
        print(f"Saved Markdown report: {md_out}")


if __name__ == "__main__":
    main()
