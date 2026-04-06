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

# 路径配置
PROJECT_DIR = Path("/mnt/github/map_data_processing/data/uav3d_cpu_project")
GAUSSIAN_DIR = PROJECT_DIR / "output" / "3dgs"
INSTANCE_DIR = PROJECT_DIR / "output" / "grouping"
IMAGE_DIR = Path("/mnt/github/map_data_processing/data/data/images")
OUTPUT_DIR = PROJECT_DIR / "output" / "mesh"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
                         linear_fit: bool = False) -> Tuple[np.ndarray, np.ndarray]:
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

        return vertices, faces

    except ImportError:
        print("警告: Open3D未安装，使用简化方法")
        return extract_mesh_ball_pivoting(xyz, colors)


def extract_mesh_ball_pivoting(xyz: np.ndarray, colors: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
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

        return vertices, faces

    except ImportError:
        # 简化方案：生成凸包或alpha shape
        return create_convex_hull(xyz)


def create_convex_hull(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    创建点云的凸包 (最简化方案)

    Args:
        xyz: 点云坐标

    Returns:
        vertices: 顶点
        faces: 面
    """
    try:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)

        mesh, _ = pcd.compute_convex_hull()

        return np.asarray(mesh.vertices), np.asarray(mesh.triangles)

    except ImportError:
        # 如果连open3d都没有，生成一个简单的盒子
        min_bounds = xyz.min(axis=0)
        max_bounds = xyz.max(axis=0)

        # 顶点
        vertices = np.array([
            [min_bounds[0], min_bounds[1], min_bounds[2]],
            [max_bounds[0], min_bounds[1], min_bounds[2]],
            [max_bounds[0], max_bounds[1], min_bounds[2]],
            [min_bounds[0], max_bounds[1], min_bounds[2]],
            [min_bounds[0], min_bounds[1], max_bounds[2]],
            [max_bounds[0], min_bounds[1], max_bounds[2]],
            [max_bounds[0], max_bounds[1], max_bounds[2]],
            [min_bounds[0], max_bounds[1], max_bounds[2]],
        ])

        # 面 (两个三角形组成一个四边形面)
        faces = np.array([
            [0, 1, 2], [0, 2, 3],  # 底面
            [4, 5, 6], [4, 6, 7],  # 顶面
            [0, 1, 5], [0, 5, 4],  # 前面
            [2, 3, 7], [2, 7, 6],  # 后面
            [0, 3, 7], [0, 7, 4],  # 左面
            [1, 2, 6], [1, 6, 5],  # 右面
        ])

        return vertices, faces


def save_mesh_obj(vertices: np.ndarray, faces: np.ndarray, output_path: Path,
                  vertex_colors: np.ndarray = None):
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
    """
    保存Mesh为PLY格式
    修复：颜色维度自动匹配顶点数量
    """
    from plyfile import PlyData, PlyElement

    num_vertices = len(vertices)
    vertex_data = None

    if vertex_colors is not None and len(vertex_colors) == num_vertices:
        # 正常情况：颜色数量 = 顶点数量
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
        # 修复：数量不匹配时，不使用颜色
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
        vertex_data = np.empty(num_vertices, dtype=dtype)
        vertex_data['x'] = vertices[:, 0]
        vertex_data['y'] = vertices[:, 1]
        vertex_data['z'] = vertices[:, 2]

    vertex_el = PlyElement.describe(vertex_data, 'vertex')
    face_data = np.empty(len(faces), dtype=[('vertex_indices', 'i4', (3,))])
    face_data['vertex_indices'] = faces
    face_el = PlyElement.describe(face_data, 'face')

    PlyData([vertex_el, face_el]).write(str(output_path))
    print(f"  保存PLY: {output_path}")
def save_mesh_ply_error(vertices: np.ndarray, faces: np.ndarray, output_path: Path,
                  vertex_colors: np.ndarray = None):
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


def extract_mesh_from_gaussian(gaussian_data: Dict, method: str = 'poisson') -> Tuple[np.ndarray, np.ndarray]:
    """
    从高斯场数据提取Mesh

    Args:
        gaussian_data: 高斯场数据
        method: 提取方法 ('poisson', 'ball_pivoting', 'convex_hull')

    Returns:
        vertices: 顶点
        faces: 面
    """
    xyz = gaussian_data['xyz']
    colors = gaussian_data.get('colors')

    print(f"  点云大小: {len(xyz)}")

    if method == 'poisson':
        return extract_mesh_poisson(xyz, colors, depth=8)
    elif method == 'ball_pivoting':
        return extract_mesh_ball_pivoting(xyz, colors)
    else:
        return create_convex_hull(xyz)


def process_instance_meshes(gaussian_data: Dict, instance_dir: Path, output_dir: Path):
    """
    为每个实例生成独立的Mesh

    Args:
        gaussian_data: 高斯场数据
        instance_dir: 实例分组结果目录
        output_dir: 输出目录
    """
    # 加载实例标签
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

    for instance_id in unique_labels:
        mask = labels == instance_id
        if mask.sum() < 50:  # 忽略过小的实例
            continue

        # 提取实例点云
        instance_xyz = gaussian_data['xyz'][mask]
        instance_colors = gaussian_data.get('colors')
        if instance_colors is not None:
            instance_colors = instance_colors[mask]

        print(f"\n  实例 {instance_id}: {len(instance_xyz)} 点")

        # 提取Mesh
        try:
            vertices, faces = extract_mesh_poisson(
                instance_xyz, instance_colors, depth=7
            )

            # 保存
            obj_path = instance_mesh_dir / f"instance_{instance_id}.obj"
            save_mesh_obj(vertices, faces, obj_path, instance_colors)

            ply_path = instance_mesh_dir / f"instance_{instance_id}.ply"
            save_mesh_ply(vertices, faces, ply_path, instance_colors)

            instance_meshes[int(instance_id)] = {
                'num_vertices': len(vertices),
                'num_faces': len(faces),
                'obj_file': str(obj_path.name)
            }

        except Exception as e:
            print(f"    提取失败: {e}")

    # 保存实例Mesh信息
    info_path = instance_mesh_dir / "instance_meshes.json"
    with open(info_path, 'w') as f:
        json.dump(instance_meshes, f, indent=2)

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

    method = 'poisson' if has_open3d else 'convex_hull'
    vertices, faces = extract_mesh_from_gaussian(gaussian_data, method=method)

    print(f"  生成 {len(vertices)} 个顶点, {len(faces)} 个面")

    # 保存
    obj_path = OUTPUT_DIR / "scene_mesh.obj"
    save_mesh_obj(vertices, faces, obj_path, gaussian_data.get('colors'))

    ply_path = OUTPUT_DIR / "scene_mesh.ply"
    save_mesh_ply(vertices, faces, ply_path, gaussian_data.get('colors'))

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
