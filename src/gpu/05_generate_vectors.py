#!/usr/bin/env python3
# generate_vectors.py

import os
import cv2
import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon
from shapely.validation import make_valid
from pathlib import Path

DEFAULT_OUTPUT_ROOT = "/mnt/github/map_data_processing/data/uav3d_gpu_project/output"

OUTPUT_ROOT = Path(os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_ROOT))
MASK_DIR = Path(os.environ.get("MASK_DIR", str(OUTPUT_ROOT / "segmentation")))
OUTPUT_DIR = Path(os.environ.get("VECTORS_DIR", str(OUTPUT_ROOT / "vectors")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def mask_to_polygon(mask_path):
    """掩码转多边形"""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None

    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons = []
    for contour in contours:
        if len(contour) >= 3:
            coords = contour.squeeze().tolist()
            if len(coords) >= 3:
                try:
                    poly = Polygon(coords)
                    if poly.is_valid and poly.area > 100:
                        polygons.append(poly)
                except:
                    continue
    return polygons

# 主流程
print("=" * 50)
print("  矢量数据生成")
print("=" * 50)

all_polygons = []
mask_files = list(MASK_DIR.glob("*_mask.png"))
print(f"找到 {len(mask_files)} 个掩码文件")

for mask_file in mask_files:
    polygons = mask_to_polygon(mask_file)
    if polygons:
        for poly in polygons:
            all_polygons.append({
                'geometry': poly,
                'source': mask_file.name,
                'area': poly.area
            })

if all_polygons:
    gdf = gpd.GeoDataFrame(all_polygons, crs="EPSG:4326")
    gdf['geometry'] = gdf.geometry.apply(lambda g: make_valid(g) if not g.is_valid else g)

    output_path = OUTPUT_DIR / "vectors.shp"
    gdf.to_file(str(output_path))
    print(f"\n✓ 保存矢量: {output_path}")
    print(f"  要素数量: {len(gdf)}")
else:
    print("未找到有效多边形")
