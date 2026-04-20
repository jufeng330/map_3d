#!/usr/bin/env python3
# 06_gaussian_grouping.py - 实例分组模块
#
# 功能:
# 1. 对3DGS场景进行实例分割
# 2. 使用2D分割掩码实现3D高斯点的实例一致性分组
# 3. 输出每个实例的高斯点子集
#
# 输入:
#   - 高斯场数据 (.ply)
#   - 分割掩码 (PNG)
#   - 相机位姿 (COLMAP格式)
# 输出:
#   - 实例标签文件
#   - 每个实例的高斯点文件
#
# 技术方案对齐:
#   - gaussian-grouping: ✅ 实现
#   - 3D实例分组: ✅ 实现

import os
import json
import struct
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter

DEFAULT_PROJECT_DIR = Path("/mnt/github/map_data_processing/data/uav3d_gpu_project")
DEFAULT_COLMAP_DIR = Path("/mnt/github/map_data_processing/data/colmap/sparse/0")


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


# 路径配置
PROJECT_DIR = resolve_path("PROJECT_DIR", DEFAULT_PROJECT_DIR)
GAUSSIAN_DIR = resolve_path("GAUSSIAN_DIR", PROJECT_DIR / "output" / "3dgs")
DEFAULT_OUTPUT_ROOT = derive_output_root(GAUSSIAN_DIR, PROJECT_DIR / "output")
OUTPUT_ROOT = resolve_path("OUTPUT_DIR", DEFAULT_OUTPUT_ROOT)
MASK_DIR = resolve_path("MASK_DIR", OUTPUT_ROOT / "segmentation")
COLMAP_DIR = resolve_path("COLMAP_SPARSE_DIR", resolve_path("COLMAP_DIR", DEFAULT_COLMAP_DIR))
OUTPUT_DIR = resolve_path("GROUPING_DIR", OUTPUT_ROOT / "grouping")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Conservative defaults for better shape preservation.
SAMPLE_RADIUS = env_int("GROUP_SAMPLE_RADIUS", 1)
MIN_SCORE = env_float("GROUP_MIN_SCORE", 2.5)
DOMINANCE_RATIO = env_float("GROUP_DOMINANCE_RATIO", 0.65)
MIN_FOREGROUND_VIEWS_FOR_ASSIGN = env_int("GROUP_MIN_FOREGROUND_VIEWS_ASSIGN", 1)
MIN_COOBSERVE = env_int("GROUP_MIN_COOBSERVE", 8)
MIN_AFFINITY = env_float("GROUP_MIN_AFFINITY", 0.35)
TOP_NODES_PER_IMAGE = env_int("GROUP_TOP_NODES_PER_IMAGE", 2)
MIN_INSTANCE_POINTS = env_int("GROUP_MIN_INSTANCE_POINTS", 10)
MESH_MIN_INSTANCE_POINTS = env_int("GROUP_MESH_MIN_INSTANCE_POINTS", 50)
SMALL_INSTANCE_MERGE_THRESHOLD = env_int("GROUP_SMALL_INSTANCE_MERGE_THRESHOLD", 35)
ENABLE_SMALL_INSTANCE_MERGE = env_bool("GROUP_ENABLE_SMALL_INSTANCE_MERGE", False)
KNN_K = env_int("GROUP_KNN_K", 6)
MIN_LABELED_NEIGHBORS = env_int("GROUP_MIN_LABELED_NEIGHBORS", 5)
KNN_MAJORITY_RATIO = env_float("GROUP_KNN_MAJORITY_RATIO", 0.85)
MAX_KNN_PROPAGATION_RATIO = env_float("GROUP_MAX_KNN_PROPAGATION_RATIO", 0.35)
SMALL_INSTANCE_NEIGHBOR_K = env_int("GROUP_SMALL_INSTANCE_NEIGHBOR_K", 12)
SMALL_INSTANCE_DOMINANCE_RATIO = env_float("GROUP_SMALL_INSTANCE_DOMINANCE_RATIO", 0.8)
ENABLE_TARGET_PROMOTION = env_bool("GROUP_ENABLE_TARGET_PROMOTION", False)
TARGET_PROMOTION_MIN_POINTS = env_int("GROUP_TARGET_PROMOTION_MIN_POINTS", 50)
TARGET_PROMOTION_MAX_POINTS = env_int("GROUP_TARGET_PROMOTION_MAX_POINTS", 199)
TARGET_PROMOTION_K = env_int("GROUP_TARGET_PROMOTION_K", 12)
TARGET_PROMOTION_MIN_MATCHES = env_int("GROUP_TARGET_PROMOTION_MIN_MATCHES", 4)
TARGET_PROMOTION_DOMINANCE_RATIO = env_float("GROUP_TARGET_PROMOTION_DOMINANCE_RATIO", 0.8)
TARGET_PROMOTION_MAX_Z_DIFF = env_float("GROUP_TARGET_PROMOTION_MAX_Z_DIFF", 0.45)
TARGET_PROMOTION_MAX_HEIGHT_GROWTH = env_float("GROUP_TARGET_PROMOTION_MAX_HEIGHT_GROWTH", 1.2)
TARGET_PROMOTION_MAX_FOOTPRINT_GROWTH = env_float("GROUP_TARGET_PROMOTION_MAX_FOOTPRINT_GROWTH", 1.3)
ENABLE_VISIBILITY_FILTER = env_bool("GROUP_ENABLE_VISIBILITY_FILTER", True)
VISIBILITY_GRID_SIZE = env_int("GROUP_VISIBILITY_GRID_SIZE", 4)
VISIBILITY_DEPTH_TOL = env_float("GROUP_VISIBILITY_DEPTH_TOL", 0.25)
PROGRESS_INTERVAL = 10000

COLMAP_CAMERA_MODELS = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE",
    9: "RADIAL_FISHEYE",
    10: "THIN_PRISM_FISHEYE",
    11: "RAD_TAN_THIN_PRISM_FISHEYE",
}

COLMAP_MODEL_NUM_PARAMS = {
    0: 3,
    1: 4,
    2: 4,
    3: 5,
    4: 8,
    5: 8,
    6: 12,
    7: 5,
    8: 4,
    9: 5,
    10: 12,
    11: 16,
}


class UnionFind:
    def __init__(self):
        self.parent: Dict[int, int] = {}
        self.rank: Dict[int, int] = {}

    def add(self, x: int):
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: int) -> int:
        parent = self.parent[x]
        if parent != x:
            self.parent[x] = self.find(parent)
        return self.parent[x]

    def union(self, a: int, b: int):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def read_gaussian_ply(ply_path: Path) -> Dict:
    """读取高斯场PLY文件"""
    from plyfile import PlyData

    plydata = PlyData.read(str(ply_path))
    vertex = plydata['vertex']

    data = {
        'xyz': np.column_stack([
            np.array(vertex['x']),
            np.array(vertex['y']),
            np.array(vertex['z'])
        ]),
        'num_points': len(vertex)
    }

    # 可选属性
    if 'scale_0' in vertex.data.dtype.names:
        data['scales'] = np.column_stack([
            np.array(vertex['scale_0']),
            np.array(vertex['scale_1']),
            np.array(vertex['scale_2'])
        ])

    if 'rot_0' in vertex.data.dtype.names:
        data['quats'] = np.column_stack([
            np.array(vertex['rot_0']),
            np.array(vertex['rot_1']),
            np.array(vertex['rot_2']),
            np.array(vertex['rot_3'])
        ])

    if 'opacity' in vertex.data.dtype.names:
        data['opacities'] = np.array(vertex['opacity'])

    if 'f_dc_0' in vertex.data.dtype.names:
        data['colors'] = np.column_stack([
            np.array(vertex['f_dc_0']),
            np.array(vertex['f_dc_1']),
            np.array(vertex['f_dc_2'])
        ])

    return data


def read_colmap_images(colmap_dir: Path) -> Dict:
    """读取COLMAP相机位姿"""
    images_file = colmap_dir / "images.bin"
    if not images_file.exists():
        return {}

    images = {}

    with open(images_file, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]

        for _ in range(num_images):
            image_id = struct.unpack("<I", f.read(4))[0]
            qvec = struct.unpack("<dddd", f.read(32))
            tvec = struct.unpack("<ddd", f.read(24))
            camera_id = struct.unpack("<I", f.read(4))[0]

            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            name = name.decode("utf-8")

            num_points2D = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * num_points2D)

            R = qvec2rotmat(qvec)

            images[image_id] = {
                'name': name,
                'camera_id': camera_id,
                'qvec': np.array(qvec),
                'tvec': np.array(tvec),
                'R': R,
                'w2c': np.eye(4, dtype=np.float64)
            }
            images[image_id]['w2c'][:3, :3] = R
            images[image_id]['w2c'][:3, 3] = np.array(tvec)

    return images


def qvec2rotmat(qvec):
    """四元数转旋转矩阵"""
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]
    ], dtype=np.float64)


def camera_params_to_intrinsics(model_id: int, width: int, height: int, params: Tuple[float, ...]) -> Dict:
    model_name = COLMAP_CAMERA_MODELS.get(model_id, f"UNKNOWN_{model_id}")

    if model_id == 0:  # SIMPLE_PINHOLE
        f, cx, cy = params[:3]
        fx = fy = f
    elif model_id == 1:  # PINHOLE
        fx, fy, cx, cy = params[:4]
    elif model_id == 2:  # SIMPLE_RADIAL
        f, cx, cy, _k1 = params[:4]
        fx = fy = f
    elif model_id == 3:  # RADIAL
        f, cx, cy, _k1, _k2 = params[:5]
        fx = fy = f
    elif model_id == 4:  # OPENCV
        fx, fy, cx, cy = params[:4]
    elif model_id == 5:  # OPENCV_FISHEYE
        fx, fy, cx, cy = params[:4]
    elif model_id == 6:  # FULL_OPENCV
        fx, fy, cx, cy = params[:4]
    elif model_id == 7:  # FOV
        fx, fy, cx, cy = params[:4]
    elif model_id == 8:  # SIMPLE_RADIAL_FISHEYE
        f, cx, cy, _k1 = params[:4]
        fx = fy = f
    elif model_id == 9:  # RADIAL_FISHEYE
        f, cx, cy, _k1, _k2 = params[:5]
        fx = fy = f
    elif model_id == 10:  # THIN_PRISM_FISHEYE
        fx, fy, cx, cy = params[:4]
    elif model_id == 11:  # RAD_TAN_THIN_PRISM_FISHEYE
        fx, fy, cx, cy = params[:4]
    else:
        fx = fy = float(width)
        cx = width / 2.0
        cy = height / 2.0

    return {
        'model_id': model_id,
        'model_name': model_name,
        'width': width,
        'height': height,
        'fx': float(fx),
        'fy': float(fy),
        'cx': float(cx),
        'cy': float(cy),
        'params': [float(v) for v in params],
    }


def read_colmap_cameras(colmap_dir: Path) -> Dict:
    """读取COLMAP相机内参"""
    cameras_file = colmap_dir / "cameras.bin"
    if not cameras_file.exists():
        return {}

    cameras = {}

    with open(cameras_file, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]

        for _ in range(num_cameras):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            num_params = COLMAP_MODEL_NUM_PARAMS.get(model_id)
            if num_params is None:
                raise ValueError(f"未知的COLMAP相机模型ID: {model_id}")
            params = struct.unpack("<" + "d" * num_params, f.read(8 * num_params))
            cameras[camera_id] = camera_params_to_intrinsics(model_id, width, height, params)

    return cameras


def project_point_to_image(xyz: np.ndarray, w2c: np.ndarray, K: np.ndarray,
                           width: int, height: int) -> Tuple[int, int, float, bool]:
    """
    将3D点投影到图像平面

    Args:
        xyz: 3D坐标 [x, y, z]
        w2c: world-to-camera矩阵
        K: 相机内参矩阵
        width: 图像宽度
        height: 图像高度

    Returns:
        (u, v, z_cam, valid): 像素坐标、相机深度和有效性标志
    """
    xyz_h = np.append(xyz, 1.0)
    xyz_cam = w2c @ xyz_h
    z_cam = float(xyz_cam[2])

    if z_cam <= 0:
        return 0, 0, z_cam, False

    xyz_img = K @ xyz_cam[:3]
    u = int(round(xyz_img[0] / xyz_img[2]))
    v = int(round(xyz_img[1] / xyz_img[2]))

    valid = 0 <= u < width and 0 <= v < height
    return u, v, z_cam, valid


def load_mask(mask_path: Path) -> np.ndarray:
    """加载分割掩码"""
    return cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)


def get_instance_ids_from_mask(mask: np.ndarray) -> List[int]:
    """从掩码获取实例ID列表"""
    if mask is None:
        return []
    instance_ids = np.unique(mask)
    instance_ids = instance_ids[instance_ids > 0]
    return instance_ids.tolist()


def normalize_image_key(name: str) -> str:
    return Path(name).stem.lower()


def build_mask_index(mask_dir: Path) -> Dict[str, Path]:
    mask_index: Dict[str, Path] = {}
    for mask_path in sorted(mask_dir.glob("*_combined_mask.png")):
        key = mask_path.stem.replace("_combined_mask", "").lower()
        mask_index[key] = mask_path
    return mask_index


def build_mask_records(images: Dict, mask_dir: Path) -> Tuple[Dict[int, Dict], Dict[str, int]]:
    mask_index = build_mask_index(mask_dir)
    records: Dict[int, Dict] = {}
    stats = {
        'matched_mask_count': 0,
        'missing_mask_count': 0,
    }

    for image_id, img_info in images.items():
        image_key = normalize_image_key(img_info['name'])
        mask_path = mask_index.get(image_key)
        if mask_path is None:
            stats['missing_mask_count'] += 1
            continue

        mask = load_mask(mask_path)
        if mask is None:
            stats['missing_mask_count'] += 1
            continue

        instance_ids = get_instance_ids_from_mask(mask)
        if not instance_ids:
            continue

        records[image_id] = {
            'image_id': image_id,
            'image_name': img_info['name'],
            'camera_id': img_info['camera_id'],
            'mask_path': str(mask_path),
            'mask': mask,
            'instance_ids': instance_ids,
            'instance_count': len(instance_ids),
        }
        stats['matched_mask_count'] += 1

    return records, stats


def build_node_registry(mask_records: Dict[int, Dict]) -> Tuple[Dict[Tuple[int, int], int], Dict[int, Dict]]:
    node_lookup: Dict[Tuple[int, int], int] = {}
    node_info: Dict[int, Dict] = {}
    next_node_id = 0

    for image_id, record in mask_records.items():
        mask = record['mask']
        for local_id in record['instance_ids']:
            local_mask = mask == local_id
            ys, xs = np.where(local_mask)
            if ys.size == 0:
                continue
            node_id = next_node_id
            next_node_id += 1
            node_lookup[(image_id, int(local_id))] = node_id
            node_info[node_id] = {
                'image_id': image_id,
                'image_name': record['image_name'],
                'local_id': int(local_id),
                'pixel_count': int(local_mask.sum()),
                'bbox': {
                    'min_x': int(xs.min()),
                    'min_y': int(ys.min()),
                    'max_x': int(xs.max()),
                    'max_y': int(ys.max()),
                },
                'centroid': [float(xs.mean()), float(ys.mean())],
                'support_points': 0,
            }
    return node_lookup, node_info


def sample_mask_labels(mask: np.ndarray, u: int, v: int, radius: int = SAMPLE_RADIUS) -> Dict[int, float]:
    if mask is None:
        return {}

    h, w = mask.shape[:2]
    u0 = max(0, u - radius)
    u1 = min(w - 1, u + radius)
    v0 = max(0, v - radius)
    v1 = min(h - 1, v + radius)

    label_weights: Dict[int, float] = defaultdict(float)
    for py in range(v0, v1 + 1):
        for px in range(u0, u1 + 1):
            label = int(mask[py, px])
            if label <= 0:
                continue
            distance = abs(px - u) + abs(py - v)
            weight = 1.0 / (1.0 + distance)
            label_weights[label] += weight
    return dict(label_weights)


def build_visibility_depth_grids(gaussian_data: Dict, images: Dict, cameras: Dict,
                                 mask_records: Dict[int, Dict]) -> Dict[int, np.ndarray]:
    if not ENABLE_VISIBILITY_FILTER:
        return {}

    grid = max(1, VISIBILITY_GRID_SIZE)
    depth_grids: Dict[int, np.ndarray] = {}

    for image_id, record in mask_records.items():
        cam = cameras.get(record['camera_id'])
        if cam is None:
            continue
        gh = (cam['height'] + grid - 1) // grid
        gw = (cam['width'] + grid - 1) // grid
        depth_grids[image_id] = np.full((gh, gw), np.inf, dtype=np.float32)

    if not depth_grids:
        return {}

    xyz = gaussian_data['xyz']
    num_points = gaussian_data['num_points']
    print("  构建可见性深度栅格...")

    for point_idx in range(num_points):
        if point_idx % PROGRESS_INTERVAL == 0:
            print(f"    深度栅格进度: {point_idx}/{num_points}")

        for image_id, record in mask_records.items():
            grid_map = depth_grids.get(image_id)
            if grid_map is None:
                continue
            img_info = images[image_id]
            cam = cameras.get(img_info['camera_id'])
            if cam is None:
                continue

            K = np.array([
                [cam['fx'], 0, cam['cx']],
                [0, cam['fy'], cam['cy']],
                [0, 0, 1]
            ], dtype=np.float64)

            u, v, z_cam, valid = project_point_to_image(
                xyz[point_idx],
                img_info['w2c'],
                K,
                cam['width'],
                cam['height']
            )
            if not valid:
                continue

            gy = v // grid
            gx = u // grid
            if z_cam < grid_map[gy, gx]:
                grid_map[gy, gx] = z_cam

    return depth_grids


def collect_point_evidence(gaussian_data: Dict, images: Dict, cameras: Dict,
                           mask_records: Dict[int, Dict], node_lookup: Dict[Tuple[int, int], int],
                           depth_grids: Dict[int, np.ndarray]):
    num_points = gaussian_data['num_points']
    xyz = gaussian_data['xyz']
    point_node_scores: List[Dict[int, float]] = []
    pair_support = defaultdict(int)
    point_valid_views = np.zeros(num_points, dtype=np.int32)
    point_foreground_views = np.zeros(num_points, dtype=np.int32)
    occlusion_rejected = 0

    print(f"  处理 {num_points} 个高斯点...")
    print("  执行多视角证据收集...")

    for point_idx in range(num_points):
        if point_idx % PROGRESS_INTERVAL == 0:
            print(f"    进度: {point_idx}/{num_points}")

        node_scores: Dict[int, float] = defaultdict(float)
        per_image_top_nodes: List[int] = []

        for image_id, record in mask_records.items():
            img_info = images[image_id]
            camera_id = img_info['camera_id']
            cam = cameras.get(camera_id)
            if cam is None:
                continue

            K = np.array([
                [cam['fx'], 0, cam['cx']],
                [0, cam['fy'], cam['cy']],
                [0, 0, 1]
            ], dtype=np.float64)

            u, v, z_cam, valid = project_point_to_image(
                xyz[point_idx],
                img_info['w2c'],
                K,
                cam['width'],
                cam['height']
            )
            if not valid:
                continue

            if ENABLE_VISIBILITY_FILTER:
                grid_map = depth_grids.get(image_id)
                if grid_map is not None:
                    gy = v // max(1, VISIBILITY_GRID_SIZE)
                    gx = u // max(1, VISIBILITY_GRID_SIZE)
                    min_depth = float(grid_map[gy, gx])
                    if np.isfinite(min_depth) and z_cam > min_depth + VISIBILITY_DEPTH_TOL:
                        occlusion_rejected += 1
                        continue

            point_valid_views[point_idx] += 1
            sampled = sample_mask_labels(record['mask'], u, v, radius=SAMPLE_RADIUS)
            if not sampled:
                continue

            point_foreground_views[point_idx] += 1
            local_candidates = []
            for local_id, weight in sampled.items():
                node_id = node_lookup.get((image_id, int(local_id)))
                if node_id is None:
                    continue
                node_scores[node_id] += float(weight)
                local_candidates.append((node_id, float(weight)))

            if local_candidates:
                local_candidates.sort(key=lambda item: item[1], reverse=True)
                for node_id, _weight in local_candidates[:TOP_NODES_PER_IMAGE]:
                    per_image_top_nodes.append(node_id)

        unique_top_nodes = sorted(set(per_image_top_nodes))
        for i in range(len(unique_top_nodes)):
            for j in range(i + 1, len(unique_top_nodes)):
                key = (unique_top_nodes[i], unique_top_nodes[j])
                pair_support[key] += 1

        for node_id in node_scores:
            node_info = node_lookup  # keep local lookup alive for mypy-like clarity
            _ = node_info
        point_node_scores.append(dict(node_scores))

    if ENABLE_VISIBILITY_FILTER:
        print(f"  可见性过滤剔除投影: {occlusion_rejected}")

    return point_node_scores, pair_support, point_valid_views, point_foreground_views


def build_global_instances(point_node_scores: List[Dict[int, float]], pair_support: Dict[Tuple[int, int], int],
                           node_info: Dict[int, Dict]) -> Tuple[Dict[int, int], Dict[int, Dict]]:
    uf = UnionFind()
    for node_id in node_info:
        uf.add(node_id)

    node_support = Counter()
    for node_scores in point_node_scores:
        for node_id in node_scores:
            node_support[node_id] += 1

    for node_id, support_points in node_support.items():
        node_info[node_id]['support_points'] = int(support_points)

    for (node_a, node_b), coobserve_count in pair_support.items():
        support_a = max(node_support[node_a], 1)
        support_b = max(node_support[node_b], 1)
        affinity = coobserve_count / float(min(support_a, support_b))
        if coobserve_count >= MIN_COOBSERVE and affinity >= MIN_AFFINITY:
            uf.union(node_a, node_b)

    root_to_global: Dict[int, int] = {}
    node_to_global: Dict[int, int] = {}
    global_members: Dict[int, Dict] = {}
    next_global_id = 0

    for node_id in sorted(node_info.keys()):
        root = uf.find(node_id)
        if root not in root_to_global:
            root_to_global[root] = next_global_id
            global_members[next_global_id] = {
                'member_nodes': [],
                'support_points': 0,
            }
            next_global_id += 1

        global_id = root_to_global[root]
        node_to_global[node_id] = global_id
        global_members[global_id]['member_nodes'].append({
            'node_id': node_id,
            'image_id': node_info[node_id]['image_id'],
            'image_name': node_info[node_id]['image_name'],
            'local_id': node_info[node_id]['local_id'],
            'pixel_count': node_info[node_id]['pixel_count'],
            'support_points': node_info[node_id]['support_points'],
        })
        global_members[global_id]['support_points'] += node_info[node_id]['support_points']

    return node_to_global, global_members


def assign_points_to_global_instances(point_node_scores: List[Dict[int, float]], node_to_global: Dict[int, int],
                                      point_foreground_views: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.full(len(point_node_scores), -1, dtype=np.int32)
    best_scores = np.zeros(len(point_node_scores), dtype=np.float32)

    for point_idx, node_scores in enumerate(point_node_scores):
        if not node_scores:
            continue

        global_scores: Dict[int, float] = defaultdict(float)
        for node_id, score in node_scores.items():
            global_id = node_to_global[node_id]
            global_scores[global_id] += score

        total_score = sum(global_scores.values())
        if total_score <= 0:
            continue

        best_global, best_score = max(global_scores.items(), key=lambda item: item[1])
        dominance = best_score / total_score
        foreground_views = point_foreground_views[point_idx]
        if foreground_views < MIN_FOREGROUND_VIEWS_FOR_ASSIGN:
            continue

        if best_score >= MIN_SCORE and dominance >= DOMINANCE_RATIO:
            labels[point_idx] = best_global
            best_scores[point_idx] = float(best_score)

    return labels, best_scores


def propagate_unlabeled_labels_knn(xyz: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, int]:
    unlabeled_indices = np.where(labels < 0)[0]
    labeled_indices = np.where(labels >= 0)[0]

    if len(unlabeled_indices) == 0 or len(labeled_indices) < MIN_LABELED_NEIGHBORS:
        return labels, 0

    try:
        from scipy.spatial import cKDTree
    except ImportError:
        print("  警告: scipy 未安装，跳过 KNN 补标")
        return labels, 0

    tree = cKDTree(xyz[labeled_indices])
    propagated = 0
    query_k = min(KNN_K, len(labeled_indices))

    max_propagated = int(len(labels) * MAX_KNN_PROPAGATION_RATIO)

    for point_idx in unlabeled_indices:
        if propagated >= max_propagated:
            break
        distances, neighbor_pos = tree.query(xyz[point_idx], k=query_k)
        neighbor_pos = np.atleast_1d(neighbor_pos)
        neighbor_labels = labels[labeled_indices[neighbor_pos]]
        if neighbor_labels.size < MIN_LABELED_NEIGHBORS:
            continue

        counts = Counter(neighbor_labels.tolist())
        best_label, best_count = counts.most_common(1)[0]
        if best_count >= MIN_LABELED_NEIGHBORS and best_count / neighbor_labels.size >= KNN_MAJORITY_RATIO:
            labels[point_idx] = best_label
            propagated += 1

    return labels, propagated


def merge_small_instances(xyz: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, int]:
    if not ENABLE_SMALL_INSTANCE_MERGE:
        return labels, 0

    unique_labels = np.unique(labels[labels >= 0])
    if len(unique_labels) == 0:
        return labels, 0

    counts = {int(label): int((labels == label).sum()) for label in unique_labels}
    small_labels = [label for label, count in counts.items() if count < SMALL_INSTANCE_MERGE_THRESHOLD]
    large_labels = {label for label, count in counts.items() if count >= SMALL_INSTANCE_MERGE_THRESHOLD}
    if not small_labels or not large_labels:
        return labels, 0

    try:
        from scipy.spatial import cKDTree
    except ImportError:
        print("  警告: scipy 未安装，跳过小实例合并")
        return labels, 0

    reassigned = 0
    large_indices = np.where(np.isin(labels, list(large_labels)))[0]
    if len(large_indices) == 0:
        return labels, 0

    tree = cKDTree(xyz[large_indices])
    query_k = min(SMALL_INSTANCE_NEIGHBOR_K, len(large_indices))

    for small_label in small_labels:
        point_indices = np.where(labels == small_label)[0]
        if len(point_indices) == 0:
            continue

        candidate_counts = Counter()
        for point_idx in point_indices:
            _distances, neighbor_pos = tree.query(xyz[point_idx], k=query_k)
            neighbor_pos = np.atleast_1d(neighbor_pos)
            neighbor_labels = labels[large_indices[neighbor_pos]]
            candidate_counts.update(int(label) for label in neighbor_labels.tolist())

        if not candidate_counts:
            continue

        target_label, target_votes = candidate_counts.most_common(1)[0]
        total_votes = sum(candidate_counts.values())
        if total_votes <= 0:
            continue

        if target_votes / total_votes >= SMALL_INSTANCE_DOMINANCE_RATIO:
            labels[point_indices] = target_label
            reassigned += int(len(point_indices))

    return labels, reassigned



def promote_near_threshold_instances(xyz: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, int]:
    if not ENABLE_TARGET_PROMOTION:
        return labels, 0

    unlabeled_indices = np.where(labels < 0)[0]
    if len(unlabeled_indices) == 0:
        return labels, 0

    unique_labels = np.unique(labels[labels >= 0])
    if len(unique_labels) == 0:
        return labels, 0

    counts = {int(label): int((labels == label).sum()) for label in unique_labels}
    target_labels = [
        label for label, count in counts.items()
        if TARGET_PROMOTION_MIN_POINTS <= count <= TARGET_PROMOTION_MAX_POINTS
    ]
    if not target_labels:
        return labels, 0

    try:
        from scipy.spatial import cKDTree
    except ImportError:
        print("  警告: scipy 未安装，跳过定向补点")
        return labels, 0

    target_points_by_label = {
        int(label): np.where(labels == label)[0]
        for label in target_labels
    }
    target_stats = {}
    for label, point_indices in target_points_by_label.items():
        points = xyz[point_indices]
        min_bounds = points.min(axis=0)
        max_bounds = points.max(axis=0)
        footprint = max(float(max_bounds[0] - min_bounds[0]), 1e-6) * max(float(max_bounds[1] - min_bounds[1]), 1e-6)
        height = max(float(max_bounds[2] - min_bounds[2]), 1e-6)
        target_stats[label] = {
            'mean_z': float(points[:, 2].mean()),
            'height': height,
            'footprint': footprint,
            'min_bounds': min_bounds,
            'max_bounds': max_bounds,
        }

    labeled_target_indices = np.concatenate([target_points_by_label[label] for label in target_labels])
    if len(labeled_target_indices) == 0:
        return labels, 0

    tree = cKDTree(xyz[labeled_target_indices])
    query_k = min(TARGET_PROMOTION_K, len(labeled_target_indices))
    promoted = 0

    for point_idx in unlabeled_indices:
        _distances, neighbor_pos = tree.query(xyz[point_idx], k=query_k)
        neighbor_pos = np.atleast_1d(neighbor_pos)
        neighbor_labels = labels[labeled_target_indices[neighbor_pos]]
        if neighbor_labels.size < TARGET_PROMOTION_MIN_MATCHES:
            continue

        counts_local = Counter(int(label) for label in neighbor_labels.tolist())
        target_label, target_votes = counts_local.most_common(1)[0]
        if target_votes < TARGET_PROMOTION_MIN_MATCHES:
            continue
        if target_votes / float(neighbor_labels.size) < TARGET_PROMOTION_DOMINANCE_RATIO:
            continue

        stats = target_stats.get(int(target_label))
        if stats is None:
            continue

        z_diff = abs(float(xyz[point_idx, 2]) - stats['mean_z'])
        if z_diff > TARGET_PROMOTION_MAX_Z_DIFF:
            continue

        new_min = np.minimum(stats['min_bounds'], xyz[point_idx])
        new_max = np.maximum(stats['max_bounds'], xyz[point_idx])
        new_height = max(float(new_max[2] - new_min[2]), 1e-6)
        new_footprint = max(float(new_max[0] - new_min[0]), 1e-6) * max(float(new_max[1] - new_min[1]), 1e-6)
        if new_height > stats['height'] * TARGET_PROMOTION_MAX_HEIGHT_GROWTH:
            continue
        if new_footprint > stats['footprint'] * TARGET_PROMOTION_MAX_FOOTPRINT_GROWTH:
            continue

        labels[point_idx] = int(target_label)
        promoted += 1

        points = np.where(labels == target_label)[0]
        target_points = xyz[points]
        min_bounds = target_points.min(axis=0)
        max_bounds = target_points.max(axis=0)
        target_stats[int(target_label)] = {
            'mean_z': float(target_points[:, 2].mean()),
            'height': max(float(max_bounds[2] - min_bounds[2]), 1e-6),
            'footprint': max(float(max_bounds[0] - min_bounds[0]), 1e-6) * max(float(max_bounds[1] - min_bounds[1]), 1e-6),
            'min_bounds': min_bounds,
            'max_bounds': max_bounds,
        }

    return labels, promoted



def build_grouping_stats(num_points: int, mask_stats: Dict[str, int], node_info: Dict[int, Dict],
                         global_members: Dict[int, Dict], labels_before_knn: np.ndarray,
                         labels_after_knn: np.ndarray, point_valid_views: np.ndarray,
                         point_foreground_views: np.ndarray, instance_info: Dict[int, Dict],
                         small_instance_reassigned_count: int = 0,
                         target_promotion_count: int = 0) -> Dict:
    assigned_before_knn = int((labels_before_knn >= 0).sum())
    assigned_after_knn = int((labels_after_knn >= 0).sum())
    instance_sizes = sorted((info['num_points'] for info in instance_info.values()), reverse=True)

    return {
        'num_points': int(num_points),
        'assigned_before_knn': assigned_before_knn,
        'assigned_after_knn': assigned_after_knn,
        'unlabeled_before_knn': int(num_points - assigned_before_knn),
        'unlabeled_after_knn': int(num_points - assigned_after_knn),
        'assignment_rate_before_knn': round(assigned_before_knn / num_points, 6) if num_points else 0.0,
        'assignment_rate_after_knn': round(assigned_after_knn / num_points, 6) if num_points else 0.0,
        'knn_propagated_count': int(assigned_after_knn - assigned_before_knn),
        'small_instance_reassigned_count': int(small_instance_reassigned_count),
        'target_promotion_count': int(target_promotion_count),
        'matched_mask_count': int(mask_stats['matched_mask_count']),
        'missing_mask_count': int(mask_stats['missing_mask_count']),
        'mask_node_count': int(len(node_info)),
        'global_instance_count': int(len(global_members)),
        'instance_count_saved': int(len(instance_info)),
        'instances_ge_50_points': int(sum(1 for size in instance_sizes if size >= MESH_MIN_INSTANCE_POINTS)),
        'instances_lt_50_points': int(sum(1 for size in instance_sizes if size < MESH_MIN_INSTANCE_POINTS)),
        'largest_instance_points': instance_sizes[:10],
        'point_valid_view_stats': {
            'min': int(point_valid_views.min()) if len(point_valid_views) else 0,
            'max': int(point_valid_views.max()) if len(point_valid_views) else 0,
            'mean': round(float(point_valid_views.mean()), 4) if len(point_valid_views) else 0.0,
        },
        'point_foreground_view_stats': {
            'min': int(point_foreground_views.min()) if len(point_foreground_views) else 0,
            'max': int(point_foreground_views.max()) if len(point_foreground_views) else 0,
            'mean': round(float(point_foreground_views.mean()), 4) if len(point_foreground_views) else 0.0,
        },
    }


def assign_gaussians_to_instances(gaussian_data: Dict, images: Dict, cameras: Dict,
                                  mask_dir: Path) -> Tuple[np.ndarray, Dict, Dict]:
    """基于局部节点合并的多视角证据，对高斯点分配全局实例标签"""
    labels = np.full(gaussian_data['num_points'], -1, dtype=np.int32)

    print("  加载掩码文件...")
    mask_records, mask_stats = build_mask_records(images, mask_dir)
    if not mask_records:
        print("  警告: 未找到可用掩码文件")
        return labels, {
            'num_points': int(gaussian_data['num_points']),
            'assigned_before_knn': 0,
            'assigned_after_knn': 0,
            'unlabeled_before_knn': int(gaussian_data['num_points']),
            'unlabeled_after_knn': int(gaussian_data['num_points']),
            'assignment_rate_before_knn': 0.0,
            'assignment_rate_after_knn': 0.0,
            'knn_propagated_count': 0,
            'matched_mask_count': 0,
            'missing_mask_count': int(len(images)),
            'mask_node_count': 0,
            'global_instance_count': 0,
            'instance_count_saved': 0,
            'instances_ge_50_points': 0,
            'instances_lt_50_points': 0,
            'largest_instance_points': [],
            'point_valid_view_stats': {'min': 0, 'max': 0, 'mean': 0.0},
            'point_foreground_view_stats': {'min': 0, 'max': 0, 'mean': 0.0},
        }, {}

    for image_id, record in mask_records.items():
        print(f"    加载: {Path(record['mask_path']).name} ({record['instance_count']} 个实例)")

    node_lookup, node_info = build_node_registry(mask_records)
    depth_grids = build_visibility_depth_grids(gaussian_data, images, cameras, mask_records)
    point_node_scores, pair_support, point_valid_views, point_foreground_views = collect_point_evidence(
        gaussian_data, images, cameras, mask_records, node_lookup, depth_grids
    )

    print("  合并跨图局部实例...")
    node_to_global, global_members = build_global_instances(point_node_scores, pair_support, node_info)

    print("  生成初始全局标签...")
    labels_before_knn, _best_scores = assign_points_to_global_instances(
        point_node_scores, node_to_global, point_foreground_views
    )
    labels = labels_before_knn.copy()

    print("  执行 3D 邻域补标...")
    labels, propagated = propagate_unlabeled_labels_knn(gaussian_data['xyz'], labels)
    print(f"    KNN 补标 {propagated} 个高斯点")

    print("  定向补点推进小实例过线...")
    labels, target_promotion_count = promote_near_threshold_instances(gaussian_data['xyz'], labels)
    print(f"    定向补点 {target_promotion_count} 个高斯点")

    print("  合并小碎片实例...")
    labels, small_instance_reassigned_count = merge_small_instances(gaussian_data['xyz'], labels)
    print(f"    小实例并入 {small_instance_reassigned_count} 个高斯点")

    global_instance_map = {}
    for global_id, info in global_members.items():
        global_instance_map[int(global_id)] = {
            'member_nodes': info['member_nodes'],
            'support_points': int(info['support_points']),
            'assigned_points': int((labels == global_id).sum()),
        }

    stats = build_grouping_stats(
        gaussian_data['num_points'],
        mask_stats,
        node_info,
        global_members,
        labels_before_knn,
        labels,
        point_valid_views,
        point_foreground_views,
        {},
        small_instance_reassigned_count=small_instance_reassigned_count,
        target_promotion_count=target_promotion_count,
    )
    return labels, stats, global_instance_map


def save_instance_gaussians(gaussian_data: Dict, labels: np.ndarray, output_dir: Path):
    """
    保存每个实例的高斯点

    Args:
        gaussian_data: 高斯场数据
        labels: 实例标签
        output_dir: 输出目录
    """
    from plyfile import PlyData, PlyElement

    xyz = gaussian_data['xyz']
    unique_labels = np.unique(labels[labels >= 0])

    print(f"  保存 {len(unique_labels)} 个实例...")

    instance_info = {}

    for instance_id in unique_labels:
        mask = labels == instance_id
        instance_xyz = xyz[mask]
        num_points = len(instance_xyz)

        if num_points < MIN_INSTANCE_POINTS:
            continue

        vertices = np.empty(num_points, dtype=[
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4')
        ])
        vertices['x'] = instance_xyz[:, 0]
        vertices['y'] = instance_xyz[:, 1]
        vertices['z'] = instance_xyz[:, 2]

        output_path = output_dir / f"instance_{int(instance_id)}.ply"
        el = PlyElement.describe(vertices, 'vertex')
        PlyData([el]).write(str(output_path))

        center = instance_xyz.mean(axis=0)
        instance_info[int(instance_id)] = {
            'num_points': int(num_points),
            'center': center.tolist(),
            'bounds': {
                'min': instance_xyz.min(axis=0).tolist(),
                'max': instance_xyz.max(axis=0).tolist()
            }
        }

        print(f"    实例 {int(instance_id)}: {num_points} 点")

    info_path = output_dir / "instance_info.json"
    with open(info_path, 'w') as f:
        json.dump(instance_info, f, indent=2)

    return instance_info


def main():
    """主函数"""
    print("=" * 60)
    print("  实例分组模块")
    print("  技术: gaussian-grouping")
    print("=" * 60)
    print("  参数模式: conservative")
    print(
        f"  SAMPLE_RADIUS={SAMPLE_RADIUS}, MIN_SCORE={MIN_SCORE}, DOMINANCE_RATIO={DOMINANCE_RATIO}, "
        f"KNN_K={KNN_K}, KNN_MAJORITY_RATIO={KNN_MAJORITY_RATIO}, "
        f"MAX_KNN_PROPAGATION_RATIO={MAX_KNN_PROPAGATION_RATIO}, "
        f"ENABLE_VISIBILITY_FILTER={ENABLE_VISIBILITY_FILTER}, VISIBILITY_GRID_SIZE={VISIBILITY_GRID_SIZE}, VISIBILITY_DEPTH_TOL={VISIBILITY_DEPTH_TOL}, "
        f"ENABLE_SMALL_INSTANCE_MERGE={ENABLE_SMALL_INSTANCE_MERGE}, "
        f"ENABLE_TARGET_PROMOTION={ENABLE_TARGET_PROMOTION}"
    )

    print("\n[1/4] 加载高斯场数据...")
    gaussian_file = None
    for ply_file in GAUSSIAN_DIR.glob("*.ply"):
        gaussian_file = ply_file
        break

    if not gaussian_file:
        print("  错误: 未找到高斯场文件")
        print(f"  请先运行: 02_train_gsplat_v3.py")
        return

    gaussian_data = read_gaussian_ply(gaussian_file)
    print(f"  加载 {gaussian_data['num_points']} 个高斯点")

    print("\n[2/4] 加载相机位姿...")
    images = read_colmap_images(COLMAP_DIR)
    cameras = read_colmap_cameras(COLMAP_DIR)
    print(f"  加载 {len(images)} 个相机位姿")
    print(f"  加载 {len(cameras)} 个相机模型")

    print("\n[3/4] 执行实例分组...")
    labels, grouping_stats, global_instance_map = assign_gaussians_to_instances(
        gaussian_data, images, cameras, MASK_DIR
    )

    assigned = int((labels >= 0).sum())
    print(f"  分配 {assigned}/{len(labels)} 个高斯点 ({100 * assigned / len(labels):.1f}%)")

    print("\n[4/4] 保存实例数据...")
    instance_info = save_instance_gaussians(gaussian_data, labels, OUTPUT_DIR)

    grouping_stats['instance_count_saved'] = int(len(instance_info))
    grouping_stats['instances_ge_50_points'] = int(sum(1 for info in instance_info.values() if info['num_points'] >= MESH_MIN_INSTANCE_POINTS))
    grouping_stats['instances_lt_50_points'] = int(sum(1 for info in instance_info.values() if info['num_points'] < MESH_MIN_INSTANCE_POINTS))
    grouping_stats['largest_instance_points'] = sorted(
        (info['num_points'] for info in instance_info.values()), reverse=True
    )[:10]

    for global_id, info in global_instance_map.items():
        info['assigned_points'] = int(instance_info.get(global_id, {}).get('num_points', (labels == global_id).sum()))

    labels_path = OUTPUT_DIR / "instance_labels.npy"
    np.save(str(labels_path), labels)
    print(f"  标签文件: {labels_path}")

    grouping_stats_path = OUTPUT_DIR / "grouping_stats.json"
    with open(grouping_stats_path, 'w') as f:
        json.dump(grouping_stats, f, indent=2)
    print(f"  统计文件: {grouping_stats_path}")

    global_map_path = OUTPUT_DIR / "global_instance_map.json"
    with open(global_map_path, 'w') as f:
        json.dump(global_instance_map, f, indent=2)
    print(f"  全局实例映射: {global_map_path}")

    print("\n" + "=" * 60)
    print("  实例分组完成!")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  实例数量: {len(instance_info)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
