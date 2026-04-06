#!/usr/bin/env python3
# 07_extract_mesh.py - Mesh生成模块
# 已替换：Open3D → PyMeshLab (泊松重建官方实现)
# 支持 Python 3.13 | 无依赖冲突 | 真正高质量曲面

import os
import json
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pipeline_paths import get_pipeline_paths, ensure_runtime_dirs

# 路径配置
PATHS = get_pipeline_paths()
PROJECT_DIR = PATHS.project_dir
GAUSSIAN_DIR = PATHS.output_dir / "3dgs"
INSTANCE_DIR = PATHS.grouping_dir
IMAGE_DIR = PATHS.image_dir
OUTPUT_DIR = PATHS.mesh_dir
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_sugar_available() -> bool:
    return False

def check_pytorch3d_available() -> bool:
    return False

def read_gaussian_ply(ply_path: Path) -> Dict:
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


# ------------------------------------------------------------------------------
# ✅ 泊松重建（使用 PyMeshLab，无 Open3D，高质量官方实现）
# ------------------------------------------------------------------------------
def extract_mesh_poisson(xyz: np.ndarray, colors: np.ndarray = None,
                         depth: int = 8, scale: float = 1.1,
                         samplespernode: float = 1.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用PyMeshLab进行泊松重建

    PyMeshLab支持的参数 (已验证):
        depth: int = 8 - 八叉树深度(影响重建精度，越大越精细但内存消耗大)
        scale: float = 1.1 - 网格尺度因子
        samplespernode: float = 1.5 - 每个节点的采样数阈值

    注意：PyMeshLab不支持linearFit参数
    """
    try:
        import pymeshlab
    except ImportError:
        import subprocess
        subprocess.check_call([
            "pip", "install", "pymeshlab", "-i", "https://mirrors.aliyun.com/pypi/simple/"
        ])
        import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=xyz))

    # 计算法线
    ms.compute_normal_for_point_clouds(k=30)

    # 泊松重建（官方Screened Poisson）
    # 仅使用已验证支持的参数
    ms.generate_surface_reconstruction_screened_poisson(
        depth=depth,
        scale=scale,
        samplespernode=samplespernode
    )

    # 后处理：补洞 + 清理
    ms.meshing_close_holes(maxholesize=50)
    ms.meshing_remove_unreferenced_vertices()

    mesh = ms.current_mesh()
    return mesh.vertex_matrix(), mesh.face_matrix()


# ------------------------------------------------------------------------------
# ✅ Ball Pivoting 也替换为 PyMeshLab
# ------------------------------------------------------------------------------
def extract_mesh_ball_pivoting(xyz: np.ndarray, colors: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    try:
        import pymeshlab
    except ImportError:
        import subprocess
        subprocess.check_call([
            "pip", "install", "pymeshlab", "-i", "https://mirrors.aliyun.com/pypi/simple/"
        ])
        import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=xyz))
    ms.compute_normal_for_point_clouds(k=30)
    ms.surface_reconstruction_ball_pivoting()
    mesh = ms.current_mesh()
    return mesh.vertex_matrix(), mesh.face_matrix()


# ------------------------------------------------------------------------------
# ✅ 兜底凸包（仅备用）
# ------------------------------------------------------------------------------
def create_convex_hull(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(xyz)
        return hull.points, hull.simplices
    except ImportError:
        import subprocess
        subprocess.check_call([
            "pip", "install", "scipy", "-i", "https://mirrors.aliyun.com/pypi/simple/"
        ])
        from scipy.spatial import ConvexHull
        hull = ConvexHull(xyz)
        return hull.points, hull.simplices


# ------------------------------------------------------------------------------
# 保存函数（你原来的不变，已修复颜色问题）
# ------------------------------------------------------------------------------
def save_mesh_obj(vertices: np.ndarray, faces: np.ndarray, output_path: Path, vertex_colors: np.ndarray = None):
    with open(output_path, 'w') as f:
        f.write("# Mesh from 3DGS\n")
        f.write(f"# Vertices: {len(vertices)}\n")
        f.write(f"# Faces: {len(faces)}\n\n")

        for i, v in enumerate(vertices):
            if vertex_colors is not None and i < vertex_colors.shape[0]:
                c = vertex_colors[i]
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
            else:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
    print(f"  保存OBJ: {output_path}")


def save_mesh_ply(vertices: np.ndarray, faces: np.ndarray, output_path: Path, vertex_colors: np.ndarray = None):
    from plyfile import PlyData, PlyElement
    num_vertices = len(vertices)

    if vertex_colors is not None and vertex_colors.shape[0] == num_vertices:
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        v_data = np.empty(num_vertices, dtype=dtype)
        v_data['x'] = vertices[:, 0]
        v_data['y'] = vertices[:, 1]
        v_data['z'] = vertices[:, 2]
        v_data['red'] = (vertex_colors[:, 0] * 255).astype(np.uint8)
        v_data['green'] = (vertex_colors[:, 1] * 255).astype(np.uint8)
        v_data['blue'] = (vertex_colors[:, 2] * 255).astype(np.uint8)
    else:
        dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
        v_data = np.empty(num_vertices, dtype=dtype)
        v_data['x'] = vertices[:, 0]
        v_data['y'] = vertices[:, 1]
        v_data['z'] = vertices[:, 2]

    f_data = np.empty(len(faces), dtype=[('vertex_indices', 'i4', (3,))])
    f_data['vertex_indices'] = faces
    PlyData([PlyElement.describe(v_data, 'vertex'), PlyElement.describe(f_data, 'face')]).write(str(output_path))
    print(f"  保存PLY: {output_path}")


def extract_mesh_from_gaussian(gaussian_data: Dict, method: str = 'poisson',
                                depth: int = 9) -> Tuple[np.ndarray, np.ndarray]:
    """
    从高斯场数据提取Mesh

    Args:
        gaussian_data: 高斯场数据字典
        method: 重建方法 ('poisson', 'ball_pivoting', 'convex_hull')
        depth: 泊松重建深度(仅poisson方法)
    """
    xyz = gaussian_data['xyz']
    colors = gaussian_data.get('colors')
    print(f"  点云大小: {len(xyz)}")

    if method == 'poisson':
        return extract_mesh_poisson(xyz, colors, depth=depth)
    elif method == 'ball_pivoting':
        return extract_mesh_ball_pivoting(xyz, colors)
    else:
        return create_convex_hull(xyz)


def process_instance_meshes(gaussian_data: Dict, instance_dir: Path, output_dir: Path):
    labels_path = instance_dir / "instance_labels.npy"
    if not labels_path.exists():
        print("  未找到实例标签")
        return

    labels = np.load(str(labels_path))
    unique_labels = np.unique(labels[labels >= 0])
    instance_mesh_dir = output_dir / "instances"
    instance_mesh_dir.mkdir(exist_ok=True)
    instance_meshes = {}

    for instance_id in unique_labels:
        mask = labels == instance_id
        if mask.sum() < 50:
            continue

        instance_xyz = gaussian_data['xyz'][mask]
        instance_colors = gaussian_data.get('colors')
        if instance_colors is not None:
            instance_colors = instance_colors[mask]

        print(f"\n  实例 {instance_id}: {len(instance_xyz)} 点")

        try:
            vertices, faces = extract_mesh_poisson(instance_xyz, instance_colors, depth=8)
            obj_path = instance_mesh_dir / f"instance_{instance_id}.obj"
            save_mesh_obj(vertices, faces, obj_path, instance_colors)
            ply_path = instance_mesh_dir / f"instance_{instance_id}.ply"
            save_mesh_ply(vertices, faces, ply_path, instance_colors)
            instance_meshes[int(instance_id)] = {
                "num_vertices": len(vertices),
                "num_faces": len(faces),
                "obj_file": obj_path.name
            }
        except Exception as e:
            print(f"    提取失败: {e}")

    with open(instance_mesh_dir / "instance_meshes.json", 'w') as f:
        json.dump(instance_meshes, f, indent=2)
    return instance_meshes


def main():
    print("=" * 60)
    print("  Mesh生成模块 (PyMeshLab 泊松重建)")
    print("=" * 60)

    print("\n[1/3] 加载高斯场数据...")
    gaussian_file = next(GAUSSIAN_DIR.glob("*.ply"), None)
    if not gaussian_file:
        print("  错误：未找到高斯点云")
        return

    gaussian_data = read_gaussian_ply(gaussian_file)
    print(f"  加载 {gaussian_data['num_points']} 个高斯点")

    print("\n[2/3] 生成全场景Mesh...")
    vertices, faces = extract_mesh_from_gaussian(gaussian_data, method='poisson')
    print(f"  生成 {len(vertices)} 个顶点, {len(faces)} 个面")

    obj_path = OUTPUT_DIR / "scene_mesh.obj"
    ply_path = OUTPUT_DIR / "scene_mesh.ply"
    save_mesh_obj(vertices, faces, obj_path, gaussian_data.get('colors'))
    save_mesh_ply(vertices, faces, ply_path, gaussian_data.get('colors'))

    print("\n[3/3] 生成实例Mesh...")
    if INSTANCE_DIR.exists():
        process_instance_meshes(gaussian_data, INSTANCE_DIR, OUTPUT_DIR)
    else:
        print("  未找到实例分组结果")

    print("\n✅ Mesh生成完成！")
    print(f"📁 输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    ensure_runtime_dirs(PATHS)
    main()
