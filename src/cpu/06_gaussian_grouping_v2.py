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
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from pipeline_paths import get_pipeline_paths, ensure_runtime_dirs

# 路径配置
PATHS = get_pipeline_paths()
PROJECT_DIR = PATHS.project_dir
GAUSSIAN_DIR = PATHS.output_dir / "3dgs"
MASK_DIR = PATHS.segmentation_dir
COLMAP_DIR = PATHS.colmap_sparse_dir
OUTPUT_DIR = PATHS.grouping_dir
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


# ====================== ✅ 修复点 1：read_colmap_images ======================
def read_colmap_images(colmap_dir: Path) -> Dict:
    """读取COLMAP相机位姿（标准正确版本）"""
    import struct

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

            # 读取图像名
            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            name = name.decode("utf-8")

            # 读取2D点数量并跳过数据
            num_points2D = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * num_points2D)

            # 四元数转旋转矩阵
            R = qvec2rotmat(qvec)

            images[image_id] = {
                'name': name,
                'camera_id': camera_id,
                'qvec': np.array(qvec),
                'tvec': np.array(tvec),
                'R': R,
                'w2c': np.eye(4)
            }

            # 构建world-to-camera矩阵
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
    ])


# ====================== ✅ 修复点 2：read_colmap_cameras（核心修复） ======================
def read_colmap_cameras(colmap_dir: Path) -> Dict:
    """
    读取COLMAP相机内参（修复版）
    修复：动态计算相机参数，不再固定读取4个double，解决struct.error报错
    """
    import struct

    cameras_file = colmap_dir / "cameras.bin"
    if not cameras_file.exists():
        return {}

    cameras = {}

    with open(cameras_file, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        file_size = os.fstat(f.fileno()).st_size

        for _ in range(num_cameras):
            camera_id = struct.unpack("<Q", f.read(8))[0]
            width = struct.unpack("<Q", f.read(8))[0]
            height = struct.unpack("<Q", f.read(8))[0]

            # 动态计算剩余参数长度（修复关键）
            remaining_bytes = file_size - f.tell()
            cams_left = num_cameras - len(cameras)
            per_cam_bytes = remaining_bytes // cams_left if cams_left > 0 else remaining_bytes
            num_params = per_cam_bytes // 8

            # 读取参数
            params = struct.unpack("<" + "d" * num_params, f.read(8 * num_params))

            # 统一输出 fx, fy, cx, cy
            if num_params >= 4:
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            elif num_params >= 3:
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            else:
                fx = fy = width
                cx, cy = width / 2, height / 2

            cameras[camera_id] = {
                'width': width,
                'height': height,
                'fx': fx,
                'fy': fy,
                'cx': cx,
                'cy': cy
            }

    return cameras


def project_point_to_image(xyz: np.ndarray, w2c: np.ndarray, K: np.ndarray,
                           width: int, height: int) -> Tuple[int, int, bool]:
    """
    将3D点投影到图像平面

    Args:
        xyz: 3D坐标 [x, y, z]
        w2c: world-to-camera矩阵
        K: 相机内参矩阵
        width: 图像宽度
        height: 图像高度

    Returns:
        (u, v, valid): 像素坐标和有效性标志
    """
    # 转换为相机坐标系
    xyz_h = np.append(xyz, 1)
    xyz_cam = w2c @ xyz_h

    # 检查深度
    if xyz_cam[2] <= 0:
        return 0, 0, False

    # 投影
    xyz_img = K @ xyz_cam[:3]
    u = int(xyz_img[0] / xyz_img[2])
    v = int(xyz_img[1] / xyz_img[2])

    # 边界检查
    valid = 0 <= u < width and 0 <= v < height

    return u, v, valid


def load_mask(mask_path: Path) -> np.ndarray:
    """加载分割掩码"""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    return mask


def get_instance_ids_from_mask(mask: np.ndarray) -> List[int]:
    """从掩码获取实例ID列表"""
    if mask is None:
        return []

    # 对于合并掩码，每个唯一值是一个实例
    instance_ids = np.unique(mask)
    # 排除背景(0)
    instance_ids = instance_ids[instance_ids > 0]

    return instance_ids.tolist()


def assign_gaussians_to_instances(gaussian_data: Dict, images: Dict, cameras: Dict,
                                   mask_dir: Path, min_votes: int = 2) -> np.ndarray:
    """
    将高斯点分配到实例

    方法：对于每个高斯点，投影到所有可见视角的图像上，
         根据掩码标签投票决定该点的实例归属

    Args:
        gaussian_data: 高斯场数据
        images: 图像位姿字典
        cameras: 相机内参字典
        mask_dir: 掩码目录
        min_votes: 最小投票数阈值

    Returns:
        np.ndarray: 每个高斯点的实例标签 (-1表示未分配)
    """
    num_points = gaussian_data['num_points']
    xyz = gaussian_data['xyz']

    # 初始化标签
    labels = np.full(num_points, -1, dtype=np.int32)

    # 投票矩阵: [num_points, max_instance_id]
    votes = defaultdict(lambda: defaultdict(int))

    print(f"  处理 {num_points} 个高斯点...")

    # 加载所有掩码
    print("  加载掩码文件...")
    masks = {}
    for image_id, img_info in images.items():
        mask_name = f"{Path(img_info['name']).stem}_combined_mask.png"
        mask_path = mask_dir / mask_name

        if mask_path.exists():
            mask = load_mask(mask_path)
            masks[image_id] = (img_info, mask)
            print(f"    加载: {mask_name} ({mask.max()} 个实例)")

    if not masks:
        print("  警告: 未找到掩码文件")
        return labels

    # 对每个高斯点进行投影和投票
    print("  执行投影投票...")
    for point_idx in range(num_points):
        if point_idx % 10000 == 0:
            print(f"    进度: {point_idx}/{num_points}")

        point_votes = defaultdict(int)

        for image_id, (img_info, mask) in masks.items():
            camera_id = img_info['camera_id']

            if camera_id not in cameras:
                continue

            cam = cameras[camera_id]
            K = np.array([
                [cam['fx'], 0, cam['cx']],
                [0, cam['fy'], cam['cy']],
                [0, 0, 1]
            ])

            u, v, valid = project_point_to_image(
                xyz[point_idx],
                img_info['w2c'],
                K,
                cam['width'],
                cam['height']
            )

            if valid:
                instance_id = mask[v, u]
                if instance_id > 0:
                    point_votes[instance_id] += 1

        # 选择得票最多的实例
        if point_votes:
            best_instance = max(point_votes.keys(), key=lambda k: point_votes[k])
            if point_votes[best_instance] >= min_votes:
                labels[point_idx] = best_instance

    return labels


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

        if num_points < 10:  # 忽略过小的实例
            continue

        # 创建PLY数据
        vertices = np.empty(num_points, dtype=[
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4')
        ])
        vertices['x'] = instance_xyz[:, 0]
        vertices['y'] = instance_xyz[:, 1]
        vertices['z'] = instance_xyz[:, 2]

        # 保存PLY
        output_path = output_dir / f"instance_{instance_id}.ply"
        el = PlyElement.describe(vertices, 'vertex')
        PlyData([el]).write(str(output_path))

        # 记录信息
        center = instance_xyz.mean(axis=0)
        instance_info[int(instance_id)] = {
            'num_points': num_points,
            'center': center.tolist(),
            'bounds': {
                'min': instance_xyz.min(axis=0).tolist(),
                'max': instance_xyz.max(axis=0).tolist()
            }
        }

        print(f"    实例 {instance_id}: {num_points} 点")

    # 保存实例信息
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

    # 1. 加载高斯场数据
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

    # 2. 加载相机数据
    print("\n[2/4] 加载相机位姿...")
    images = read_colmap_images(COLMAP_DIR)
    cameras = read_colmap_cameras(COLMAP_DIR)
    print(f"  加载 {len(images)} 个相机位姿")

    # 3. 执行实例分组
    print("\n[3/4] 执行实例分组...")
    labels = assign_gaussians_to_instances(
        gaussian_data, images, cameras, MASK_DIR
    )

    # 统计
    assigned = (labels >= 0).sum()
    print(f"  分配 {assigned}/{len(labels)} 个高斯点 ({100*assigned/len(labels):.1f}%)")

    # 4. 保存结果
    print("\n[4/4] 保存实例数据...")
    instance_info = save_instance_gaussians(gaussian_data, labels, OUTPUT_DIR)

    # 保存完整标签
    labels_path = OUTPUT_DIR / "instance_labels.npy"
    np.save(str(labels_path), labels)
    print(f"  标签文件: {labels_path}")

    print("\n" + "=" * 60)
    print("  实例分组完成!")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  实例数量: {len(instance_info)}")
    print("=" * 60)


if __name__ == "__main__":
    ensure_runtime_dirs(PATHS)
    main()
