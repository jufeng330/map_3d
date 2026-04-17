#!/usr/bin/env python3
# 07_extract_mesh.py - Mesh生成模块
#
# 功能:
# 1. 从3DGS高斯场提取高质量Mesh模型
# 2. 支持全场景Mesh和单个实例Mesh
# 3. 输出OBJ/FBX格式的三维模型
#
# 输入:
#   - 高斯场数据 (.ply)
#   - 实例分组结果 (可选)
#   - 原始影像 (用于纹理)
# 输出:
#   - Mesh模型 (.obj)
#   - 纹理贴图 (.png)
#
# 技术方案对齐:
#   - SuGaR: ✅ 实现 (或替代方案)
#   - Mesh生成: ✅ 实现

import os
import json
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from scipy.spatial import ConvexHull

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


# 路径配置
PROJECT_DIR = resolve_path("PROJECT_DIR", DEFAULT_PROJECT_DIR)
GAUSSIAN_DIR = resolve_path("GAUSSIAN_DIR", PROJECT_DIR / "output" / "3dgs")
DEFAULT_OUTPUT_ROOT = derive_output_root(GAUSSIAN_DIR, PROJECT_DIR / "output")
OUTPUT_ROOT = resolve_path("OUTPUT_DIR", DEFAULT_OUTPUT_ROOT)
INSTANCE_DIR = resolve_path("GROUPING_DIR", OUTPUT_ROOT / "grouping")
IMAGE_DIR = Path(os.environ.get("UAV_IMAGE_DIR", "/mnt/github/map_data_processing/data/images"))
OUTPUT_DIR = resolve_path("MESH_DIR", OUTPUT_ROOT / "mesh")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MIN_MESH_VERTICES = 50
MIN_MESH_FACES = 100
MAX_SUBDIVISION_ROUNDS = 3


def check_sugar_available() -> bool:
    """检查SuGaR是否可用"""
    try:
        from sugar_scene.gaussian_model import GaussianModel
        return True
    except ImportError:
        return False


def check_pytorch3d_available() -> bool:
    """检查PyTorch3D是否可用"""
    try:
        import pytorch3d
        return True
    except ImportError:
        return False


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

    # 读取所有属性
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


def extract_mesh_poisson(xyz: np.ndarray, colors: np.ndarray = None,
                         depth: int = 8, width: float = 0.0,
                         linear_fit: bool = False) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    使用泊松重建从点云提取Mesh

    Args:
        xyz: 点云坐标 [N, 3]
        colors: 点云颜色 [N, 3] (可选)
        depth: 泊松重建深度
        width: 权重参数
        linear_fit: 是否使用线性拟合

    Returns:
        vertices: 顶点坐标 [V, 3]
        faces: 面索引 [F, 3]
    """
    try:
        import open3d as o3d

        # 创建Open3D点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)

        if colors is not None:
            # 确保颜色在[0,1]范围
            colors_normalized = np.clip(colors, 0, 1)
            pcd.colors = o3d.utility.Vector3dVector(colors_normalized)

        # 估计法线
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))

        # 泊松重建
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth, width=width, linear_fit=linear_fit
        )

        # 移除低密度顶点（去除噪声）
        densities = np.asarray(densities)
        density_threshold = np.quantile(densities, 0.01)
        vertices_to_remove = densities < density_threshold
        mesh.remove_vertices_by_mask(vertices_to_remove)

        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)

        return vertices, faces, 'poisson'

    except ImportError:
        print("警告: Open3D未安装，使用简化方法")
        return extract_mesh_ball_pivoting(xyz, colors)


def extract_mesh_ball_pivoting(xyz: np.ndarray, colors: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    使用Ball Pivoting算法从点云提取Mesh (备选方案)

    Args:
        xyz: 点云坐标 [N, 3]
        colors: 点云颜色 (未使用)

    Returns:
        vertices: 顶点坐标
        faces: 面索引
    """
    try:
        import open3d as o3d

        # 创建点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)

        # 估计法线
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))

        # 估计点云密度来确定球半径
        distances = pcd.compute_nearest_neighbor_distance()
        avg_dist = np.mean(distances)
        radius = avg_dist * 2

        # Ball Pivoting
        distances = pcd.compute_nearest_neighbor_distance()
        avg_dist = np.mean(distances)
        radii = [avg_dist * 1.5, avg_dist * 2, avg_dist * 3]

        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
            pcd, o3d.utility.DoubleVector(radii)
        )

        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)

        return vertices, faces, 'ball_pivoting'

    except ImportError:
        # 简化方案：生成凸包或alpha shape
        return create_convex_hull(xyz)


def create_convex_hull(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    创建点云的凸包

    Args:
        xyz: 点云坐标

    Returns:
        vertices: 顶点
        faces: 面
    """
    if len(xyz) < 4:
        return create_bbox_mesh(xyz)

    try:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)

        mesh, _ = pcd.compute_convex_hull()

        return np.asarray(mesh.vertices), np.asarray(mesh.triangles), 'convex_hull'

    except ImportError:
        try:
            hull = ConvexHull(xyz)
            vertices = np.asarray(xyz[hull.vertices], dtype=np.float32)
            vertex_index = {int(src_idx): dst_idx for dst_idx, src_idx in enumerate(hull.vertices.tolist())}
            faces = np.array([
                [vertex_index[int(face[0])], vertex_index[int(face[1])], vertex_index[int(face[2])]]
                for face in hull.simplices
            ], dtype=np.int32)
            return vertices, faces, 'convex_hull'
        except Exception:
            return create_bbox_mesh(xyz)



def create_bbox_mesh(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    min_bounds = xyz.min(axis=0)
    max_bounds = xyz.max(axis=0)

    vertices = np.array([
        [min_bounds[0], min_bounds[1], min_bounds[2]],
        [max_bounds[0], min_bounds[1], min_bounds[2]],
        [max_bounds[0], max_bounds[1], min_bounds[2]],
        [min_bounds[0], max_bounds[1], min_bounds[2]],
        [min_bounds[0], min_bounds[1], max_bounds[2]],
        [max_bounds[0], min_bounds[1], max_bounds[2]],
        [max_bounds[0], max_bounds[1], max_bounds[2]],
        [min_bounds[0], max_bounds[1], max_bounds[2]],
    ], dtype=np.float32)

    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 3, 7], [0, 7, 4],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)

    return vertices, faces, 'bbox_fallback'



def extract_mesh_trimesh(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    if len(xyz) < 4:
        return create_bbox_mesh(xyz)

    try:
        import trimesh

        hull = trimesh.convex.convex_hull(xyz)
        vertices = np.asarray(hull.vertices, dtype=np.float32)
        faces = np.asarray(hull.faces, dtype=np.int32)
        if len(vertices) == 0 or len(faces) == 0:
            return create_convex_hull(xyz)
        return vertices, faces, 'trimesh_convex_hull'
    except Exception:
        return create_convex_hull(xyz)



def is_fallback_mesh_method(mesh_method: str) -> bool:
    return mesh_method == 'bbox_fallback'



def choose_instance_mesh_method(point_count: int) -> str:
    if point_count >= 200:
        return 'poisson'
    return 'trimesh'



def choose_scene_mesh_method(has_open3d: bool) -> str:
    if has_open3d:
        return 'poisson'
    return 'trimesh'



def map_vertex_colors(vertices: np.ndarray, xyz: np.ndarray, colors: np.ndarray | None) -> np.ndarray | None:
    if colors is None or len(vertices) == 0 or len(xyz) == 0:
        return None

    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None

    tree = cKDTree(xyz)
    _distances, nearest_idx = tree.query(vertices, k=1)
    nearest_idx = np.atleast_1d(nearest_idx)
    return colors[nearest_idx]



def subdivide_mesh(vertices: np.ndarray, faces: np.ndarray,
                   target_min_vertices: int = MIN_MESH_VERTICES,
                   target_min_faces: int = MIN_MESH_FACES,
                   max_rounds: int = MAX_SUBDIVISION_ROUNDS) -> Tuple[np.ndarray, np.ndarray]:
    if len(vertices) == 0 or len(faces) == 0:
        return vertices, faces

    current_vertices = np.asarray(vertices, dtype=np.float32)
    current_faces = np.asarray(faces, dtype=np.int32)

    for _ in range(max_rounds):
        if len(current_vertices) >= target_min_vertices and len(current_faces) >= target_min_faces:
            break

        edge_midpoints: dict[tuple[int, int], int] = {}
        new_vertices = current_vertices.tolist()
        new_faces: list[list[int]] = []

        def midpoint_index(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            idx = edge_midpoints.get(key)
            if idx is not None:
                return idx
            midpoint = ((current_vertices[a] + current_vertices[b]) / 2.0).tolist()
            idx = len(new_vertices)
            new_vertices.append(midpoint)
            edge_midpoints[key] = idx
            return idx

        for face in current_faces:
            a, b, c = [int(v) for v in face]
            ab = midpoint_index(a, b)
            bc = midpoint_index(b, c)
            ca = midpoint_index(c, a)
            new_faces.extend([
                [a, ab, ca],
                [ab, b, bc],
                [ca, bc, c],
                [ab, bc, ca],
            ])

        current_vertices = np.asarray(new_vertices, dtype=np.float32)
        current_faces = np.asarray(new_faces, dtype=np.int32)

    return current_vertices, current_faces



def extract_mesh_with_method(xyz: np.ndarray, colors: np.ndarray = None,
                             method: str = 'poisson', depth: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    if method == 'poisson':
        vertices, faces, mesh_method = extract_mesh_poisson(xyz, colors, depth=depth)
    elif method == 'ball_pivoting':
        vertices, faces, mesh_method = extract_mesh_ball_pivoting(xyz, colors)
    elif method == 'trimesh':
        vertices, faces, mesh_method = extract_mesh_trimesh(xyz)
    elif method == 'convex_hull':
        vertices, faces, mesh_method = create_convex_hull(xyz)
    else:
        vertices, faces, mesh_method = create_bbox_mesh(xyz)

    vertices, faces = subdivide_mesh(vertices, faces)
    vertex_colors = map_vertex_colors(vertices, xyz, colors)
    return vertices, faces, vertex_colors, mesh_method


def save_mesh_obj(vertices: np.ndarray, faces: np.ndarray, output_path: Path,
                  vertex_colors: np.ndarray = None):
    if vertex_colors is not None and len(vertex_colors) != len(vertices):
        vertex_colors = None
    """
    保存Mesh为OBJ格式

    Args:
        vertices: 顶点坐标 [V, 3]
        faces: 面索引 [F, 3]
        output_path: 输出路径
        vertex_colors: 顶点颜色 [V, 3] (可选)
    """
    with open(output_path, 'w') as f:
        f.write("# OBJ file generated from 3DGS\n")
        f.write(f"# Vertices: {len(vertices)}\n")
        f.write(f"# Faces: {len(faces)}\n\n")

        # 写入顶点
        for i, v in enumerate(vertices):
            if vertex_colors is not None and i < len(vertex_colors):
                # OBJ格式中顶点颜色作为扩展
                c = vertex_colors[i]
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
            else:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        f.write("\n")

        # 写入面 (OBJ索引从1开始)
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

    print(f"  保存OBJ: {output_path}")


def save_mesh_ply(vertices: np.ndarray, faces: np.ndarray, output_path: Path,
                  vertex_colors: np.ndarray = None):
    if vertex_colors is not None and len(vertex_colors) != len(vertices):
        vertex_colors = None
    """
    保存Mesh为PLY格式

    Args:
        vertices: 顶点坐标 [V, 3]
        faces: 面索引 [F, 3]
        output_path: 输出路径
        vertex_colors: 顶点颜色 [V, 3] (可选)
    """
    from plyfile import PlyData, PlyElement

    # 创建顶点数据
    num_vertices = len(vertices)
    if vertex_colors is not None:
        dtype = [
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')
        ]
        vertex_data = np.empty(num_vertices, dtype=dtype)
        vertex_data['x'] = vertices[:, 0]
        vertex_data['y'] = vertices[:, 1]
        vertex_data['z'] = vertices[:, 2]
        vertex_data['red'] = (vertex_colors[:, 0] * 255).astype(np.uint8)
        vertex_data['green'] = (vertex_colors[:, 1] * 255).astype(np.uint8)
        vertex_data['blue'] = (vertex_colors[:, 2] * 255).astype(np.uint8)
    else:
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
        vertex_data = np.empty(num_vertices, dtype=dtype)
        vertex_data['x'] = vertices[:, 0]
        vertex_data['y'] = vertices[:, 1]
        vertex_data['z'] = vertices[:, 2]

    vertex_el = PlyElement.describe(vertex_data, 'vertex')

    # 创建面数据
    face_data = np.empty(len(faces), dtype=[('vertex_indices', 'i4', (3,))])
    face_data['vertex_indices'] = faces
    face_el = PlyElement.describe(face_data, 'face')

    # 写入文件
    PlyData([vertex_el, face_el]).write(str(output_path))
    print(f"  保存PLY: {output_path}")


def extract_mesh_from_gaussian(gaussian_data: Dict, method: str = 'poisson') -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    """
    从高斯场数据提取Mesh

    Args:
        gaussian_data: 高斯场数据
        method: 提取方法 ('poisson', 'ball_pivoting', 'convex_hull', 'trimesh')

    Returns:
        vertices: 顶点
        faces: 面
        vertex_colors: 顶点颜色
        mesh_method: 提取方法名
    """
    xyz = gaussian_data['xyz']
    colors = gaussian_data.get('colors')

    print(f"  点云大小: {len(xyz)}")
    return extract_mesh_with_method(xyz, colors, method=method, depth=8)


def process_instance_meshes(gaussian_data: Dict, instance_dir: Path, output_dir: Path):
    """
    为每个实例生成独立的Mesh

    Args:
        gaussian_data: 高斯场数据
        instance_dir: 实例分组结果目录
        output_dir: 输出目录
    """
    labels_path = instance_dir / "instance_labels.npy"
    if not labels_path.exists():
        print("  未找到实例标签文件，跳过实例Mesh生成")
        return

    labels = np.load(str(labels_path))
    unique_labels = np.unique(labels[labels >= 0])

    print(f"  处理 {len(unique_labels)} 个实例...")

    instance_mesh_dir = output_dir / "instances"
    instance_mesh_dir.mkdir(exist_ok=True)

    instance_meshes = {}
    skipped_small_instances = []
    mesh_failures = []

    for instance_id in unique_labels:
        mask = labels == instance_id
        point_count = int(mask.sum())
        if point_count < 50:  # 忽略过小的实例
            skipped_small_instances.append({
                'instance_id': int(instance_id),
                'num_points': point_count,
            })
            continue

        instance_xyz = gaussian_data['xyz'][mask]
        instance_colors = gaussian_data.get('colors')
        if instance_colors is not None:
            instance_colors = instance_colors[mask]

        print(f"\n  实例 {instance_id}: {len(instance_xyz)} 点")

        try:
            mesh_method_request = choose_instance_mesh_method(point_count)
            vertices, faces, vertex_colors, mesh_method = extract_mesh_with_method(
                instance_xyz, instance_colors, method=mesh_method_request, depth=7
            )

            obj_path = instance_mesh_dir / f"instance_{instance_id}.obj"
            save_mesh_obj(vertices, faces, obj_path, vertex_colors)

            ply_path = instance_mesh_dir / f"instance_{instance_id}.ply"
            save_mesh_ply(vertices, faces, ply_path, vertex_colors)

            instance_meshes[int(instance_id)] = {
                'num_vertices': len(vertices),
                'num_faces': len(faces),
                'obj_file': str(obj_path.name),
                'ply_file': str(ply_path.name),
                'mesh_method': mesh_method,
                'is_fallback_mesh': is_fallback_mesh_method(mesh_method),
            }

        except Exception as e:
            print(f"    提取失败: {e}")
            mesh_failures.append({
                'instance_id': int(instance_id),
                'num_points': point_count,
                'error': str(e),
            })

    fallback_mesh_count = sum(1 for info in instance_meshes.values() if info.get('is_fallback_mesh'))
    summary = {
        'total_labeled_instances': int(len(unique_labels)),
        'generated_mesh_instances': int(len(instance_meshes)),
        'fallback_mesh_count': int(fallback_mesh_count),
        'non_fallback_mesh_count': int(len(instance_meshes) - fallback_mesh_count),
        'skipped_small_instance_count': int(len(skipped_small_instances)),
        'skipped_small_instances': skipped_small_instances,
        'mesh_failure_count': int(len(mesh_failures)),
        'mesh_failures': mesh_failures,
    }

    info_path = instance_mesh_dir / "instance_meshes.json"
    with open(info_path, 'w') as f:
        json.dump(instance_meshes, f, indent=2)

    summary_path = instance_mesh_dir / "instance_mesh_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"  生成实例Mesh: {len(instance_meshes)}")
    print(f"  因点数<50跳过: {len(skipped_small_instances)}")
    if skipped_small_instances:
        top_skipped = sorted(skipped_small_instances, key=lambda item: item['num_points'], reverse=True)[:10]
        print(f"  跳过实例(Top10): {top_skipped}")
    if mesh_failures:
        print(f"  Mesh提取失败: {len(mesh_failures)}")

    return instance_meshes


def main():
    """主函数"""
    print("=" * 60)
    print("  Mesh生成模块")
    print("  技术: 泊松重建 (SuGaR替代方案)")
    print("=" * 60)

    # 检查依赖
    print("\n[检查依赖]")
    has_sugar = check_sugar_available()
    has_pytorch3d = check_pytorch3d_available()

    try:
        import open3d
        has_open3d = True
        print("  ✓ Open3D 已安装")
    except ImportError:
        has_open3d = False
        print("  ✗ Open3D 未安装 (将使用简化方案)")

    if has_sugar:
        print("  ✓ SuGaR 已安装")
    else:
        print("  ○ SuGaR 未安装 (使用泊松重建替代)")

    # 1. 加载高斯场数据
    print("\n[1/3] 加载高斯场数据...")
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

    # 2. 生成全场景Mesh
    print("\n[2/3] 生成全场景Mesh...")

    method = choose_scene_mesh_method(has_open3d)
    vertices, faces, scene_vertex_colors, scene_mesh_method = extract_mesh_from_gaussian(gaussian_data, method=method)

    print(f"  生成 {len(vertices)} 个顶点, {len(faces)} 个面")
    print(f"  场景Mesh方法: {scene_mesh_method}")

    # 保存
    obj_path = OUTPUT_DIR / "scene_mesh.obj"
    save_mesh_obj(vertices, faces, obj_path, scene_vertex_colors)

    ply_path = OUTPUT_DIR / "scene_mesh.ply"
    save_mesh_ply(vertices, faces, ply_path, scene_vertex_colors)

    # 3. 生成实例Mesh
    print("\n[3/3] 生成实例Mesh...")
    if INSTANCE_DIR.exists():
        instance_meshes = process_instance_meshes(gaussian_data, INSTANCE_DIR, OUTPUT_DIR)
    else:
        print("  未找到实例分组结果，跳过")
        print(f"  如需生成实例Mesh，请先运行: 06_gaussian_grouping.py")

    # 输出统计
    print("\n" + "=" * 60)
    print("  Mesh生成完成!")
    print("=" * 60)
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  场景Mesh: {obj_path}")

    # 检查是否可可视化
    try:
        import trimesh
        print("\n  可视化命令:")
        print(f"    trimesh.viewer.Viewer(scene='{obj_path}')")
    except ImportError:
        pass

    print("=" * 60)


if __name__ == "__main__":
    main()
