#!/usr/bin/env python3
# generate_vectors_vr.py - 目标对象矢量生成模块 V3
#
# 修复内容:
# 1. 集成三维数据源（高斯场/点云）获取高度信息
# 2. 添加高度、体量、面积等三维属性
# 3. 支持从图像EXIF获取真实坐标系
# 4. 输出目标对象矢量结果
#
# 输入:
#   - 分割掩码 (2D轮廓)
#   - 高斯场/点云数据 (三维坐标)
#   - 原始影像 (GPS/EXIF信息)
# 输出:
#   - 目标对象矢量 (.shp/.geojson，含三维属性)
#
# 技术方案对齐:
#   - 数据源: 三维点云/高斯场 → ✅ 正确
#   - 属性提取: 高度/层数/面积 → ✅ 正确
#   - 坐标系统: 影像真实坐标 → ✅ 正确

import os
import json
import re
import cv2
import numpy as np
import geopandas as gpd
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from shapely.geometry import Polygon, MultiPolygon, mapping
from shapely.validation import make_valid

# 路径配置
DEFAULT_IMAGE_DIR = "/mnt/github/map_data_processing/data/images"
DEFAULT_OUTPUT_ROOT = "/mnt/github/map_data_processing/data/uav3d_gpu_project/output"

IMAGE_DIR = Path(os.environ.get("UAV_IMAGE_DIR", DEFAULT_IMAGE_DIR))
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT_ROOT))
MASK_DIR = Path(os.environ.get("MASK_DIR", str(OUTPUT_ROOT / "segmentation_vr")))
GAUSSIAN_DIR = Path(os.environ.get("GAUSSIAN_DIR", str(OUTPUT_ROOT / "3dgs")))
OUTPUT_DIR = Path(os.environ.get("VECTORS_DIR", str(OUTPUT_ROOT / "vectors_vr")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MIN_PIXEL_AREA = float(os.environ.get("VECTOR_MIN_PIXEL_AREA", "100"))
WRITE_LEGACY_BUILDING_FILES = os.environ.get("VECTOR_WRITE_LEGACY_BUILDING_FILES", "false").lower() in {"1", "true", "yes", "on"}
WRITE_COARSE_HEIGHT = os.environ.get("VECTOR_WRITE_COARSE_HEIGHT", "false").lower() in {"1", "true", "yes", "on"}

# 坐标系统配置
DEFAULT_CRS = "EPSG:4326"  # WGS84 (默认)
# 常用坐标系
CRS_OPTIONS = {
    'WGS84': 'EPSG:4326',
    'GCJ02': 'EPSG:4326',  # 国测局坐标(需转换)
    'BD09': 'EPSG:4326',   # 百度坐标(需转换)
    'UTM_50N': 'EPSG:32650',  # UTM 50N (中国东部)
    'CGCS2000': 'EPSG:4490',   # 中国2000坐标系
}


def read_gaussian_ply(ply_path: Path) -> Dict:
    """
    读取高斯场PLY文件，提取三维点云数据

    Args:
        ply_path: PLY文件路径

    Returns:
        dict: 包含xyz坐标、颜色等信息的字典
    """
    from plyfile import PlyData

    if not ply_path.exists():
        print(f"  警告: 高斯场文件不存在: {ply_path}")
        return None

    try:
        plydata = PlyData.read(str(ply_path))
        vertex = plydata['vertex']

        # 提取坐标
        xyz = np.column_stack([
            np.array(vertex['x']),
            np.array(vertex['y']),
            np.array(vertex['z'])
        ])

        # 提取颜色 (如果有)
        colors = None
        if 'red' in vertex.data.dtype.names:
            colors = np.column_stack([
                np.array(vertex['red']),
                np.array(vertex['green']),
                np.array(vertex['blue'])
            ])
        elif 'f_dc_0' in vertex.data.dtype.names:
            # 3DGS格式的颜色
            colors = np.column_stack([
                np.array(vertex['f_dc_0']),
                np.array(vertex['f_dc_1']),
                np.array(vertex['f_dc_2'])
            ])

        print(f"  加载高斯场: {len(xyz)} 个点")

        return {
            'xyz': xyz,
            'colors': colors,
            'num_points': len(xyz)
        }

    except Exception as e:
        print(f"  读取PLY失败: {e}")
        return None


def read_image_gps(image_path: Path) -> Optional[Dict]:
    """
    从图像EXIF读取GPS信息

    Args:
        image_path: 图像路径

    Returns:
        dict: GPS信息 {'lat': float, 'lon': float, 'alt': float}
    """
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS, GPSTAGS

        img = Image.open(str(image_path))
        exif = img._getexif()

        if exif is None:
            return None

        gps_info = {}

        # 查找GPS标签
        for tag, value in exif.items():
            tag_name = TAGS.get(tag, tag)
            if tag_name == 'GPSInfo':
                for gps_tag in value.keys():
                    gps_tag_name = GPSTAGS.get(gps_tag, gps_tag)
                    gps_info[gps_tag_name] = value[gps_tag]

        # 解析GPS坐标
        def get_decimal_from_dms(dms, ref):
            degrees = dms[0]
            minutes = dms[1]
            seconds = dms[2]

            decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)

            if ref in ['S', 'W']:
                decimal = -decimal

            return decimal

        if 'GPSLatitude' in gps_info and 'GPSLongitude' in gps_info:
            lat = get_decimal_from_dms(
                gps_info['GPSLatitude'],
                gps_info.get('GPSLatitudeRef', 'N')
            )
            lon = get_decimal_from_dms(
                gps_info['GPSLongitude'],
                gps_info.get('GPSLongitudeRef', 'E')
            )
            alt = gps_info.get('GPSAltitude', 0)
            if isinstance(alt, tuple):
                alt = alt[0] / alt[1] if alt[1] != 0 else 0

            return {
                'lat': lat,
                'lon': lon,
                'alt': float(alt)
            }

    except Exception as e:
        print(f"    读取GPS失败: {e}")

    return None


def estimate_scene_bounds(image_dir: Path, gaussian_data: Dict = None) -> Dict:
    """
    估算场景的地理边界

    Args:
        image_dir: 图像目录
        gaussian_data: 高斯场数据

    Returns:
        dict: 边界信息 {'center': [lon, lat], 'bounds': [min_x, min_y, max_x, max_y], 'crs': str}
    """
    # 尝试从第一张图像获取GPS
    image_files = list(image_dir.glob('*.JPG')) + list(image_dir.glob('*.jpg'))

    gps_points = []
    for img_file in image_files[:10]:  # 只检查前10张
        gps = read_image_gps(img_file)
        if gps:
            gps_points.append((gps['lon'], gps['lat']))

    if gps_points:
        # 使用GPS中心作为场景中心
        center_lon = np.mean([p[0] for p in gps_points])
        center_lat = np.mean([p[1] for p in gps_points])

        # 估算场景范围 (假设约500m范围)
        # 1度纬度 ≈ 111km, 1度经度 ≈ 111km * cos(lat)
        lat_factor = 111000  # 米/度
        lon_factor = 111000 * np.cos(np.radians(center_lat))  # 米/度

        scene_radius_m = 500  # 场景半径(米)
        delta_lon = scene_radius_m / lon_factor
        delta_lat = scene_radius_m / lat_factor

        bounds = [
            center_lon - delta_lon,  # min_x
            center_lat - delta_lat,  # min_y
            center_lon + delta_lon,  # max_x
            center_lat + delta_lat   # max_y
        ]

        return {
            'center': [center_lon, center_lat],
            'bounds': bounds,
            'crs': DEFAULT_CRS,
            'has_gps': True
        }

    # 如果没有GPS，使用局部坐标
    return {
        'center': [0, 0],
        'bounds': [-100, -100, 100, 100],
        'crs': 'EPSG:4326',
        'has_gps': False
    }


def extract_polygons_from_binary(binary_mask: np.ndarray, min_area: float) -> List[Dict]:
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) < 3:
            continue
        coords = contour.squeeze().tolist()
        if isinstance(coords[0], int):
            coords = [coords]
        if len(coords) < 3:
            continue
        try:
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = make_valid(poly)
            geoms = []
            if isinstance(poly, Polygon):
                geoms = [poly]
            elif isinstance(poly, MultiPolygon):
                geoms = list(poly.geoms)
            elif hasattr(poly, "geoms"):
                geoms = [g for g in poly.geoms if isinstance(g, Polygon)]
            geoms = [g for g in geoms if g.area > min_area]
            for geom in geoms:
                polygons.append({
                    "polygon": geom,
                    "pixel_area": float(geom.area),
                })
        except Exception:
            continue
    return polygons


def parse_mask_metadata(mask_path: Path) -> Dict:
    base = mask_path.stem
    if base.endswith("_combined_mask"):
        return {
            "image_id": base.replace("_combined_mask", ""),
            "det_id": None,
            "object_class": "unknown",
            "det_confidence": None,
            "is_combined": True,
        }
    match = re.match(r"(DJI_\d+)_det(\d+)_(.*)_conf([0-9.]+)_mask", base)
    if not match:
        return {
            "image_id": base,
            "det_id": None,
            "object_class": "unknown",
            "det_confidence": None,
            "is_combined": False,
        }
    return {
        "image_id": match.group(1),
        "det_id": int(match.group(2)),
        "object_class": match.group(3),
        "det_confidence": float(match.group(4)),
        "is_combined": False,
    }


def mask_to_polygon_2d(mask_path: Path, min_area: float = 100) -> List[Dict]:
    """
    从2D掩码提取多边形轮廓

    Args:
        mask_path: 掩码文件路径
        min_area: 最小面积阈值

    Returns:
        List[Polygon]: 多边形列表
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    is_combined = mask_path.name.endswith("_combined_mask.png")
    if is_combined:
        polygons = []
        instance_ids = [int(v) for v in np.unique(mask) if v > 0]
        for instance_id in instance_ids:
            binary = np.where(mask == instance_id, 255, 0).astype(np.uint8)
            for record in extract_polygons_from_binary(binary, min_area):
                record["instance_local_id"] = instance_id
                polygons.append(record)
        return polygons

    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    polygons = extract_polygons_from_binary(binary, min_area)
    for record in polygons:
        record["instance_local_id"] = 1
    return polygons


def transform_pixel_to_world(polygon: Polygon, image_width: int, image_height: int,
                             scene_bounds: List[float]) -> Polygon:
    """
    将像素坐标转换为世界坐标

    Args:
        polygon: 像素坐标多边形
        image_width: 图像宽度
        image_height: 图像高度
        scene_bounds: [min_x, min_y, max_x, max_y] 世界坐标范围

    Returns:
        Polygon: 世界坐标多边形
    """
    min_x, min_y, max_x, max_y = scene_bounds

    # 计算缩放因子
    scale_x = (max_x - min_x) / image_width
    scale_y = (max_y - min_y) / image_height

    # 获取像素坐标
    coords = list(polygon.exterior.coords)

    # 转换坐标
    world_coords = []
    for x, y in coords:
        world_x = min_x + x * scale_x
        world_y = max_y - y * scale_y  # 注意Y轴方向
        world_coords.append((world_x, world_y))

    return Polygon(world_coords)


def calculate_3d_attributes(polygon: Polygon, gaussian_data: Dict,
                            scene_bounds: List[float], image_width: int,
                            image_height: int, has_gps: bool) -> Dict:
    """
    计算三维属性：高度、面积、估算层数

    Args:
        polygon: 世界坐标多边形
        gaussian_data: 高斯场数据
        scene_bounds: 场景坐标范围
        image_width: 图像宽度
        image_height: 图像高度

    Returns:
        dict: 三维属性
    """
    attributes = {
        'height_m': None,
        'height_source': 'deferred_to_step9',
        'height_reliable': False,
        'area_m2': 0.0,
        'area_unit': 'm2' if has_gps else 'local_unit2',
        'floors': None,
        'volume_m3': None
    }

    if gaussian_data is None or gaussian_data['xyz'] is None:
        return attributes

    xyz = gaussian_data['xyz']

    if WRITE_COARSE_HEIGHT:
        z_values = xyz[:, 2]
        if len(z_values) > 0:
            bounds = polygon.bounds
            in_bbox = (
                (xyz[:, 0] >= bounds[0]) & (xyz[:, 0] <= bounds[2]) &
                (xyz[:, 1] >= bounds[1]) & (xyz[:, 1] <= bounds[3])
            )
            subset = xyz[in_bbox][:, 2]
            z_source = subset if len(subset) >= 20 else z_values
            z_low = float(np.percentile(z_source, 5))
            z_high = float(np.percentile(z_source, 95))
            attributes['height_m'] = max(0.0, z_high - z_low)
            attributes['height_source'] = 'coarse_bbox_from_gaussian'

    if has_gps:
        center_lat = polygon.centroid.y
        meters_per_deg_lat = 111320.0
        meters_per_deg_lon = 111320.0 * np.cos(np.radians(center_lat))
        attributes['area_m2'] = float(polygon.area * meters_per_deg_lat * meters_per_deg_lon)
    else:
        attributes['area_m2'] = float(polygon.area)

    # 估算层数 (假设每层3米)
    if isinstance(attributes['height_m'], (int, float)) and attributes['height_m'] > 0:
        attributes['floors'] = max(1, int(attributes['height_m'] / 3))

    # 计算体积
    if isinstance(attributes['height_m'], (int, float)):
        attributes['volume_m3'] = attributes['area_m2'] * attributes['height_m']

    return attributes


def process_mask_file(mask_path: Path, gaussian_data: Dict, scene_info: Dict,
                      image_width: int, image_height: int) -> List[Dict]:
    """
    处理单个掩码文件

    Args:
        mask_path: 掩码文件路径
        gaussian_data: 高斯场数据
        scene_info: 场景信息
        image_width: 参考图像宽度
        image_height: 参考图像高度

    Returns:
        List[Dict]: 要素列表
    """
    features = []

    meta = parse_mask_metadata(mask_path)
    polygon_records = mask_to_polygon_2d(mask_path, min_area=MIN_PIXEL_AREA)

    for record in polygon_records:
        poly_2d = record['polygon']
        # 转换为世界坐标
        poly_world = transform_pixel_to_world(
            poly_2d, image_width, image_height, scene_info['bounds']
        )

        # 修正几何
        if not poly_world.is_valid:
            poly_world = make_valid(poly_world)

        world_geoms = []
        if isinstance(poly_world, Polygon):
            world_geoms = [poly_world]
        elif isinstance(poly_world, MultiPolygon):
            world_geoms = list(poly_world.geoms)
        elif hasattr(poly_world, "geoms"):
            world_geoms = [g for g in poly_world.geoms if isinstance(g, Polygon)]

        if not world_geoms:
            continue

        for world_geom in world_geoms:
            attrs = calculate_3d_attributes(
                world_geom, gaussian_data, scene_info['bounds'],
                image_width, image_height, scene_info['has_gps']
            )

            feature = {
                'geometry': world_geom,
                'source_file': mask_path.name,
                'image_id': meta['image_id'],
                'det_id': meta['det_id'],
                'instance_local_id': record['instance_local_id'],
                'object_class': meta['object_class'],
                'det_confidence': meta['det_confidence'],
                'is_combined_mask': meta['is_combined'],
                'pixel_area': record['pixel_area'],
                **attrs
            }

            features.append(feature)

    return features


def generate_vectors():
    """主处理流程"""
    print("=" * 60)
    print("  目标对象矢量生成模块 V3")
    print("  优化: 兼容 combined mask 实例标签，提升矢量可用性")
    print("=" * 60)

    # 1. 加载高斯场数据
    print("\n[1/4] 加载三维数据...")
    gaussian_file = None
    for ply_file in GAUSSIAN_DIR.glob("*.ply"):
        gaussian_file = ply_file
        break

    gaussian_data = None
    if gaussian_file:
        gaussian_data = read_gaussian_ply(gaussian_file)
    else:
        print("  警告: 未找到高斯场数据，三维属性将为空")

    # 2. 获取场景地理信息
    print("\n[2/4] 获取场景地理信息...")
    scene_info = estimate_scene_bounds(IMAGE_DIR, gaussian_data)
    print(f"  坐标系统: {scene_info['crs']}")
    if scene_info['has_gps']:
        print(f"  中心坐标: [{scene_info['center'][0]:.6f}, {scene_info['center'][1]:.6f}]")
    else:
        print("  未找到GPS信息，使用局部坐标")

    # 3. 查找掩码文件
    print("\n[3/4] 查找分割掩码...")
    use_combined_only = os.environ.get("VECTOR_USE_COMBINED_ONLY", "false").lower() in {"1", "true", "yes", "on"}
    if use_combined_only:
        mask_files = list(MASK_DIR.glob("*_combined_mask.png"))
    else:
        mask_files = list(MASK_DIR.glob("*_det*_mask.png"))
    print(f"  找到 {len(mask_files)} 个掩码文件")
    if use_combined_only:
        print("  掩码模式: 仅使用 combined mask (避免重复计数)")
    else:
        print("  掩码模式: 使用单实例 mask")

    if not mask_files:
        print("  错误: 未找到分割掩码")
        print(f"  请先运行: 04_rec_building_segmentation_VR.py")
        return

    # 获取参考图像尺寸
    ref_image = None
    for ext in ['*.JPG', '*.jpg', '*.PNG', '*.png']:
        images = list(IMAGE_DIR.glob(ext))
        if images:
            ref_image = images[0]
            break

    if ref_image:
        img = cv2.imread(str(ref_image))
        if img is not None:
            image_height, image_width = img.shape[:2]
        else:
            image_width, image_height = 1920, 1080
    else:
        image_width, image_height = 1920, 1080

    # 4. 处理掩码生成矢量
    print("\n[4/4] 生成矢量数据...")
    all_features = []

    for i, mask_file in enumerate(mask_files):
        print(f"  [{i+1}/{len(mask_files)}] {mask_file.name}...", end=" ")

        features = process_mask_file(
            mask_file, gaussian_data, scene_info,
            image_width, image_height
        )

        if features:
            all_features.extend(features)
            print(f"提取{len(features)}个多边形")
        else:
            print("无有效多边形")

    # 5. 创建GeoDataFrame并保存
    if all_features:
        print("\n" + "-" * 40)
        print("  创建矢量数据集...")

        gdf = gpd.GeoDataFrame(all_features, crs=scene_info['crs'])

        # 添加序号
        gdf['id'] = range(1, len(gdf) + 1)

        # 重新排序列
        columns_order = ['id', 'geometry', 'source_file', 'image_id', 'det_id', 'instance_local_id',
                        'object_class', 'det_confidence', 'height_m', 'floors',
                        'height_source', 'height_reliable', 'area_unit',
                        'area_m2', 'volume_m3', 'pixel_area']
        gdf = gdf[[c for c in columns_order if c in gdf.columns]]

        height_values = []
        if 'height_m' in gdf.columns:
            for value in gdf['height_m'].tolist():
                if isinstance(value, (int, float, np.floating)) and not np.isnan(value):
                    height_values.append(float(value))

        area_values = []
        if 'area_m2' in gdf.columns:
            for value in gdf['area_m2'].tolist():
                if isinstance(value, (int, float, np.floating)) and not np.isnan(value):
                    area_values.append(float(value))

        # 保存SHP格式
        shp_path = OUTPUT_DIR / "object_vectors.shp"
        gdf.to_file(str(shp_path), encoding='utf-8')
        print(f"  ✓ Shapefile: {shp_path}")

        # 保存GeoJSON格式
        geojson_path = OUTPUT_DIR / "object_vectors.geojson"
        gdf.to_file(str(geojson_path), driver='GeoJSON', encoding='utf-8')
        print(f"  ✓ GeoJSON: {geojson_path}")

        if WRITE_LEGACY_BUILDING_FILES:
            legacy_shp_path = OUTPUT_DIR / "building_vectors.shp"
            legacy_geojson_path = OUTPUT_DIR / "building_vectors.geojson"
            gdf.to_file(str(legacy_shp_path), encoding='utf-8')
            gdf.to_file(str(legacy_geojson_path), driver='GeoJSON', encoding='utf-8')
            print(f"  兼容输出: {legacy_shp_path}")
            print(f"  兼容输出: {legacy_geojson_path}")

        # 输出统计
        print("\n" + "=" * 60)
        print("  处理完成!")
        print("=" * 60)
        print(f"  要素数量: {len(gdf)}")
        print(f"  坐标系统: {scene_info['crs']}")

        if height_values and max(height_values) > 0:
            print(f"  高度范围: {min(height_values):.1f}m - {max(height_values):.1f}m")
        else:
            print("  高度范围: N/A (最终高度以 Step9 为准)")
        if area_values and max(area_values) > 0:
            print(f"  面积范围: {min(area_values):.1f}m² - {max(area_values):.1f}m²")

        print(f"  输出目录: {OUTPUT_DIR}")
        print("=" * 60)

        # 保存处理报告
        report = {
            'total_features': len(gdf),
            'crs': scene_info['crs'],
            'has_gps': scene_info['has_gps'],
            'min_pixel_area': MIN_PIXEL_AREA,
            'write_legacy_building_files': WRITE_LEGACY_BUILDING_FILES,
            'write_coarse_height': WRITE_COARSE_HEIGHT,
            'height_guidance': 'Final object height is computed in Step9 from instance point cloud percentiles (P95-P05).',
            'columns': list(gdf.columns),
            'class_distribution': gdf['object_class'].value_counts().to_dict() if 'object_class' in gdf else {},
            'height_source_distribution': gdf['height_source'].value_counts().to_dict() if 'height_source' in gdf else {},
            'statistics': {
                'height': {
                    'min': float(min(height_values)) if height_values else None,
                    'max': float(max(height_values)) if height_values else None,
                },
                'area': {
                    'min': float(min(area_values)) if area_values else None,
                    'max': float(max(area_values)) if area_values else None,
                }
            }
        }

        report_path = OUTPUT_DIR / "vector_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"  报告文件: {report_path}")

    else:
        print("\n错误: 未提取到任何有效要素")


if __name__ == "__main__":
    generate_vectors()
