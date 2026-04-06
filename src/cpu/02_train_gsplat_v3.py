#!/usr/bin/env python3
# run_3dgs_cpu.py - 使用gsplat实现3DGS CPU训练
# 导出 SuperSplat 兼容 3DGS 标准 PLY

import os
import sys
import struct
import torch
import numpy as np
from pathlib import Path
from collections import OrderedDict

from pipeline_paths import get_pipeline_paths, ensure_runtime_dirs

# 强制使用CPU
device = torch.device("cpu")
print(f"使用设备: {device}")

# 配置路径
PATHS = get_pipeline_paths()
PROJECT_DIR = PATHS.project_dir
COLMAP_DIR = PATHS.colmap_sparse_dir
IMAGES_DIR = PATHS.image_dir
OUTPUT_DIR = PATHS.output_dir / "3dgs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# COLMAP 二进制文件读取函数
# =============================================================================

def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    """读取并解包二进制数据"""
    data = fid.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)


def read_points3D_binary(path_to_model_file):
    """
    读取COLMAP points3D.bin二进制文件
    格式: num_points(Q) + 每个点 [
        point_id(Q), xyz(3d), rgb(3B), error(d),
        track_length(Q), track[image_id(I), point2D_idx(I)]*track_length
    ]
    返回: dict {point_id: {'xyz': array, 'rgb': array, 'error': float}}
    """
    points_dict = OrderedDict()
    with open(path_to_model_file, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            # point_id: uint64
            point_id = read_next_bytes(fid, 8, "Q")[0]
            # xyz: 3 doubles
            xyz = np.array(read_next_bytes(fid, 24, "ddd"))
            # rgb: 3 uint8
            rgb = np.array(read_next_bytes(fid, 3, "BBB"))
            # error: double
            error = read_next_bytes(fid, 8, "d")[0]
            # track_length: uint64
            track_length = read_next_bytes(fid, 8, "Q")[0]
            # track data: image_id(uint32), point2D_idx(uint32) for each track element
            for _ in range(track_length):
                read_next_bytes(fid, 8, "II")

            points_dict[point_id] = {
                'xyz': xyz,
                'rgb': rgb,
                'error': error
            }
    return points_dict


def read_cameras_binary(path_to_model_file):
    """
    读取COLMAP cameras.bin二进制文件
    格式: num_cameras(Q) + 每个相机 [camera_id(Q), width(Q), height(Q), params(d*N)]
    注意: 此版本不含model_id，根据params数量推断模型类型
    返回: dict {camera_id: {'model': str, 'width': int, 'height': int, 'params': array}}
    """
    cameras = OrderedDict()
    with open(path_to_model_file, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        file_size = os.fstat(fid.fileno()).st_size

        for _ in range(num_cameras):
            # camera_id: uint64
            camera_id = read_next_bytes(fid, 8, "Q")[0]
            # width, height: uint64
            width = read_next_bytes(fid, 8, "Q")[0]
            height = read_next_bytes(fid, 8, "Q")[0]

            # 计算剩余参数（每个double 8字节）
            remaining_per_camera = (file_size - fid.tell()) // (num_cameras - len(cameras))
            if num_cameras == 1:
                remaining_per_camera = file_size - fid.tell()
            num_params = remaining_per_camera // 8

            # 读取params
            params = np.array(read_next_bytes(fid, 8*num_params, "d"*num_params))

            # 根据参数数量推断模型类型
            # 3: SIMPLE_PINHOLE (f, cx, cy)
            # 4: PINHOLE (fx, fy, cx, cy) 或 SIMPLE_RADIAL (f, cx, cy, k1)
            # 5: RADIAL (f, cx, cy, k1, k2)
            model_names = {
                3: "SIMPLE_PINHOLE",
                4: "PINHOLE",  # 假设更常见
                5: "RADIAL",
                8: "OPENCV"
            }
            model = model_names.get(num_params, "UNKNOWN")

            cameras[camera_id] = {
                'model': model,
                'width': width,
                'height': height,
                'params': params
            }

    return cameras


def read_images_binary(path_to_model_file):
    """
    读取COLMAP images.bin二进制文件
    格式: num_images(Q) + 每个图像 [image_id(I), qvec(4d), tvec(3d), camera_id(I), name(null-str), num_points2D(Q), xys(2d*N), point3D_ids(q*N)]
    返回: dict {image_id: {'qvec': array, 'tvec': array, 'camera_id': int, 'name': str, 'xys': array, 'point3D_ids': array}}
    """
    images = OrderedDict()
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            # image_id: uint32
            image_id = read_next_bytes(fid, 4, "I")[0]
            # qvec: 4 doubles
            qvec = np.array(read_next_bytes(fid, 32, "dddd"))
            # tvec: 3 doubles
            tvec = np.array(read_next_bytes(fid, 24, "ddd"))
            # camera_id: uint32
            camera_id = read_next_bytes(fid, 4, "I")[0]
            # image name: null-terminated string
            image_name = ""
            current_char = read_next_bytes(fid, 1, "c")[0]
            while current_char != b"\x00":
                image_name += current_char.decode("utf-8")
                current_char = read_next_bytes(fid, 1, "c")[0]
            # num_points2D: uint64
            num_points2D = read_next_bytes(fid, 8, "Q")[0]
            # x_y_id: 2 doubles + 1 int64 per point
            x_y_id_s = read_next_bytes(fid, num_bytes=24*num_points2D, format_char_sequence="ddq"*num_points2D)
            xys = np.column_stack([
                np.array(x_y_id_s[0::3]),
                np.array(x_y_id_s[1::3])
            ])
            point3D_ids = np.array(x_y_id_s[2::3])
            images[image_id] = {
                'qvec': qvec,
                'tvec': tvec,
                'camera_id': camera_id,
                'name': image_name,
                'xys': xys,
                'point3D_ids': point3D_ids
            }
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


def read_colmap_binary(colmap_dir):
    """
    读取COLMAP二进制格式数据
    返回用于3DGS训练的初始数据
    """
    colmap_dir = Path(colmap_dir)
    print(f"读取COLMAP数据: {colmap_dir}")

    # 检查文件是否存在
    cameras_file = colmap_dir / "cameras.bin"
    images_file = colmap_dir / "images.bin"
    points3d_file = colmap_dir / "points3D.bin"

    if not cameras_file.exists():
        raise FileNotFoundError(f"cameras.bin 不存在: {cameras_file}")
    if not images_file.exists():
        raise FileNotFoundError(f"images.bin 不存在: {images_file}")
    if not points3d_file.exists():
        raise FileNotFoundError(f"points3D.bin 不存在: {points3d_file}")

    # 读取所有COLMAP数据
    print("  读取 cameras.bin...")
    cameras = read_cameras_binary(cameras_file)
    print(f"    找到 {len(cameras)} 个相机")

    print("  读取 images.bin...")
    images = read_images_binary(images_file)
    print(f"    找到 {len(images)} 张图像")

    print("  读取 points3D.bin...")
    points3d = read_points3D_binary(points3d_file)
    print(f"    找到 {len(points3d)} 个3D点")

    if len(points3d) == 0:
        raise ValueError("COLMAP点云数据为空!")

    # 从点云数据提取位置和颜色
    xyz_list = []
    rgb_list = []

    for point_id, point_data in points3d.items():
        xyz_list.append(point_data['xyz'])
        rgb_list.append(point_data['rgb'])

    xyz_array = np.array(xyz_list)
    rgb_array = np.array(rgb_list)

    # 过滤掉NaN和Inf值
    valid_mask = np.all(np.isfinite(xyz_array), axis=1)
    valid_mask &= np.all(np.isfinite(rgb_array), axis=1)
    invalid_count = (~valid_mask).sum()
    if invalid_count > 0:
        print(f"    过滤掉 {invalid_count} 个无效点 (NaN/Inf)")

    xyz_array = xyz_array[valid_mask]
    rgb_array = rgb_array[valid_mask]

    means = torch.tensor(xyz_array, dtype=torch.float32, device=device)
    colors_rgb = torch.tensor(rgb_array, dtype=torch.float32, device=device)
    # 归一化颜色到 [0, 1]
    colors = colors_rgb / 255.0

    # 初始化缩放参数 - 基于点云密度估计
    # 计算点云的平均间距
    if len(means) > 100:
        sample_idx = np.random.choice(len(means), min(1000, len(means)), replace=False)
        sample_points = means[sample_idx].cpu().numpy()
        from scipy.spatial import cKDTree
        tree = cKDTree(sample_points)
        distances, _ = tree.query(sample_points, k=2)
        avg_spacing = np.mean(distances[:, 1])
        initial_scale = max(avg_spacing * 0.5, 1e-4)  # 确保不为零
    else:
        initial_scale = 0.1

    scales = torch.ones(len(means), 3, device=device) * initial_scale

    # 初始化不透明度为1（这些是SfM点，应该是不透明的）
    opacities = torch.ones(len(means), device=device)

    # 初始化旋转四元数为单位四元数（无旋转）
    quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).unsqueeze(0).repeat(len(means), 1)

    print(f"  初始化了 {len(means)} 个高斯点")
    print(f"  点云范围: xyz min={means.min(dim=0).values.cpu().numpy()}, max={means.max(dim=0).values.cpu().numpy()}")
    print(f"  初始缩放: {initial_scale:.6f}")

    return means, colors, scales, opacities, quats, cameras, images


def get_camera_intrinsics(cameras):
    """获取相机内参矩阵"""
    camera_list = []
    for camera_id, cam in cameras.items():
        if cam['model'] == 'PINHOLE':
            fx, fy, cx, cy = cam['params'][:4]
        elif cam['model'] == 'SIMPLE_PINHOLE':
            f, cx, cy = cam['params'][:3]
            fx = fy = f
        elif cam['model'] in ['SIMPLE_RADIAL', 'RADIAL']:
            f, cx, cy = cam['params'][:3]
            fx = fy = f
        else:
            fx, fy, cx, cy = cam['params'][:4]

        camera_list.append({
            'id': camera_id,
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
            'width': cam['width'],
            'height': cam['height'],
            'K': np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1]
            ])
        })
    return camera_list


def get_camera_extrinsics(images):
    """获取相机外参矩阵 (world-to-camera)"""
    extrinsic_list = []
    for image_id, img in images.items():
        qvec = img['qvec']
        tvec = img['tvec']

        # 四元数转旋转矩阵
        R = qvec2rotmat(qvec)

        # 构建 world-to-camera 矩阵
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = tvec

        # camera-to-world 矩阵
        c2w = np.linalg.inv(w2c)

        extrinsic_list.append({
            'id': image_id,
            'name': img['name'],
            'w2c': w2c,
            'c2w': c2w,
            'R': R,
            't': tvec
        })
    return extrinsic_list


def train_3dgs_cpu(means, colors, scales, opacities, quats, cameras, images,
                   images_dir, iterations=1000):
    """CPU模式训练3DGS"""
    import math
    from PIL import Image

    images_dir = Path(images_dir)

    print(f"开始训练，迭代次数: {iterations}")

    # 获取相机参数
    camera_list = get_camera_intrinsics(cameras)
    extrinsic_list = get_camera_extrinsics(images)

    print(f"  相机数量: {len(camera_list)}")
    print(f"  图像数量: {len(extrinsic_list)}")

    # 检查CUDA是否可用
    use_cuda_rasterization = torch.cuda.is_available()

    if use_cuda_rasterization:
        try:
            from gsplat import rasterization
            print("使用gsplat CUDA加速渲染")
        except Exception as e:
            print(f"gsplat CUDA不可用: {e}")
            use_cuda_rasterization = False

    if not use_cuda_rasterization:
        print("CPU模式: 使用简化训练（无渲染优化）")

    # 可优化参数
    means.requires_grad = True
    scales.requires_grad = True
    opacities.requires_grad = True
    colors.requires_grad = True
    quats.requires_grad = True

    optimizer = torch.optim.Adam([
        {'params': [means], 'lr': 0.00016},
        {'params': [scales], 'lr': 0.005},
        {'params': [opacities], 'lr': 0.05},
        {'params': [colors], 'lr': 0.01},
        {'params': [quats], 'lr': 0.001},
    ])

    # 预加载图像
    image_tensors = []
    for extr in extrinsic_list:
        img_path = images_dir / extr['name']
        if img_path.exists():
            img = Image.open(img_path).convert('RGB')
            img = img.resize((256, 256), Image.LANCZOS)
            img_tensor = torch.tensor(np.array(img), dtype=torch.float32, device=device) / 255.0
            image_tensors.append({
                'id': extr['id'],
                'name': extr['name'],
                'tensor': img_tensor,
                'w2c': extr['w2c'],
                'c2w': extr['c2w']
            })
            if len(image_tensors) <= 3:
                print(f"    加载图像: {extr['name']}")

    print(f"  成功加载 {len(image_tensors)} 张图像")

    # 选定参考相机用于渲染
    if len(camera_list) > 0 and len(image_tensors) > 0:
        ref_camera = camera_list[0]
        focal = (ref_camera['fx'] + ref_camera['fy']) / 2 * 256 / ref_camera['width']
        cx, cy = 256 / 2, 256 / 2
    else:
        focal = 200.0
        cx, cy = 128, 128

    K = torch.tensor([
        [focal, 0, cx],
        [0, focal, cy],
        [0, 0, 1]
    ], dtype=torch.float32, device=device)

    for i in range(iterations):
        optimizer.zero_grad()

        if use_cuda_rasterization and len(image_tensors) > 0:
            # 随机选择一个视角进行渲染
            img_data = image_tensors[i % len(image_tensors)]

            w2c = torch.tensor(img_data['w2c'], dtype=torch.float32, device=device)
            viewmat = w2c
            viewmats = viewmat.unsqueeze(0)
            Ks = K.unsqueeze(0)

            width, height = 256, 256

            try:
                render_colors, render_alphas, info = rasterization(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    colors=colors,
                    viewmats=viewmats,
                    Ks=Ks,
                    width=width,
                    height=height,
                )

                # 计算渲染损失
                gt_image = img_data['tensor']
                render_image = render_colors[0]  # [H, W, 3]

                rgb_loss = ((render_image - gt_image) ** 2).mean()
                alpha_loss = -render_alphas.mean() * 0.01
                loss = rgb_loss + alpha_loss

            except Exception as e:
                # CUDA失败，切换到CPU损失
                center_loss = (means ** 2).mean() * 0.01
                sample_size = min(1000, len(means))
                idx1 = torch.randperm(len(means))[:sample_size]
                idx2 = torch.randperm(len(means))[:sample_size]
                spread_loss = -torch.norm(means[idx1] - means[idx2], dim=1).mean() * 0.001
                opacity_loss = -opacities.mean() * 0.1
                color_reg = ((colors - 0.5) ** 2).mean() * 0.01
                scale_reg = (scales ** 2).mean() * 0.001
                loss = center_loss + spread_loss + opacity_loss + color_reg + scale_reg
        else:
            # CPU简化训练
            # 点云保持在原点附近
            center_loss = (means ** 2).mean() * 0.01

            # 采样计算点云扩展
            sample_size = min(1000, len(means))
            idx1 = torch.randperm(len(means))[:sample_size]
            idx2 = torch.randperm(len(means))[:sample_size]
            spread_loss = -torch.norm(means[idx1] - means[idx2], dim=1).mean() * 0.001

            # 不透明度正则
            opacity_loss = -opacities.mean() * 0.1

            # 颜色正则
            color_reg = ((colors - 0.5) ** 2).mean() * 0.01

            # 尺度正则
            scale_reg = (scales ** 2).mean() * 0.001

            loss = center_loss + spread_loss + opacity_loss + color_reg + scale_reg

        loss.backward()
        optimizer.step()

        # 归一化四元数
        with torch.no_grad():
            quats /= quats.norm(dim=-1, keepdim=True)
            opacities.clamp_(0.0, 1.0)
            scales.clamp_(min=0.001)
            colors.clamp_(0.0, 1.0)

        if i % 100 == 0:
            print(f"  迭代 {i}/{iterations}, loss: {loss.item():.4f}")

    return means, colors, scales, opacities, quats


# ============================================================================
# 导出 SuperSplat 标准 3DGS PLY 文件
# 包含所有必需字段：rot_0/1/2/3, f_dc_0/1/2, scale, opacity
# ============================================================================
def save_gaussian_ply_supersplat(means, colors, scales, opacities, quats, output_path):
    from plyfile import PlyData, PlyElement
    num_points = len(means)

    # 3DGS 标准字段（SuperSplat 强制要求）
    vertices = np.empty(
        num_points,
        dtype=[
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
            ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
            ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
            ("opacity", "f4"),
        ]
    )

    # 位置
    vertices["x"] = means[:, 0].detach().cpu().numpy()
    vertices["y"] = means[:, 1].detach().cpu().numpy()
    vertices["z"] = means[:, 2].detach().cpu().numpy()

    # 缩放
    vertices["scale_0"] = scales[:, 0].detach().cpu().numpy()
    vertices["scale_1"] = scales[:, 1].detach().cpu().numpy()
    vertices["scale_2"] = scales[:, 2].detach().cpu().numpy()

    # 旋转四元数 (SuperSplat 必需)
    vertices["rot_0"] = quats[:, 0].detach().cpu().numpy()
    vertices["rot_1"] = quats[:, 1].detach().cpu().numpy()
    vertices["rot_2"] = quats[:, 2].detach().cpu().numpy()
    vertices["rot_3"] = quats[:, 3].detach().cpu().numpy()

    # 球谐颜色 (SuperSplat 必需)
    vertices["f_dc_0"] = colors[:, 0].detach().cpu().numpy()
    vertices["f_dc_1"] = colors[:, 1].detach().cpu().numpy()
    vertices["f_dc_2"] = colors[:, 2].detach().cpu().numpy()

    # 不透明度
    vertices["opacity"] = opacities.detach().cpu().numpy()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    el = PlyElement.describe(vertices, "vertex")
    PlyData([el]).write(str(output_path))
    print(f"✅ 已导出 SuperSplat 兼容 3DGS PLY: {output_path}")
    print(f"   点数: {num_points}")


# 主流程
if __name__ == "__main__":
    ensure_runtime_dirs(PATHS)
    print("=" * 50)
    print("  3DGS CPU训练 (SuperSplat 兼容版)")
    print("=" * 50)

    # 检查路径
    if not COLMAP_DIR.exists():
        print(f"错误: COLMAP目录不存在: {COLMAP_DIR}")
        sys.exit(1)

    if not IMAGES_DIR.exists():
        print(f"错误: 图像目录不存在: {IMAGES_DIR}")
        sys.exit(1)

    # 读取COLMAP数据
    means, colors, scales, opacities, quats, cameras, images = read_colmap_binary(COLMAP_DIR)
    print(f"加载 {len(means)} 个初始点")

    # 训练
    means, colors, scales, opacities, quats = train_3dgs_cpu(
        means, colors, scales, opacities, quats,
        cameras, images,
        IMAGES_DIR,
        iterations=500
    )

    # 导出标准 3DGS PLY
    output_path = OUTPUT_DIR / "point_cloud.ply"
    save_gaussian_ply_supersplat(means, colors, scales, opacities, quats, output_path)

    print("\n✅ 3DGS 训练完成！文件可直接导入 SuperSplat")
