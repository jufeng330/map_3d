# UAV 3D GPU Pipeline 说明

本文档说明 `map_3d/src/gpu/run_gpu_pipeline.sh` 的步骤功能、各步骤输出物、可视化方式以及最终交付结果。

## 一键运行方式

在 `uav3d` 环境下执行：

```bash
conda activate uav3d
bash map_3d/src/gpu/run_gpu_pipeline.sh --image-dir /mnt/github/map_data_processing/data/dataset_banana/images --iterations 7000 --gpu-id 0 --mode vr
```

支持断点续跑（默认 `1 -> 7` 全部执行）：

```bash
bash map_3d/src/gpu/run_gpu_pipeline.sh --image-dir <图片目录> --from-step 3 --to-step 7 --mode vr
```

步骤编号：

- `1` COLMAP 重建
- `2` 3DGS 训练
- `3` YOLO 检测
- `4` SAM 分割
- `5` 矢量化
- `6` Gaussian 实例分组
- `7` Mesh 提取

---

## 步骤功能与输出物

### Step 1: COLMAP GPU 重建

基础功能：

- 对输入图片做特征提取与匹配（GPU）
- 恢复相机位姿与稀疏三维点云

输出路径：`/mnt/github/map_data_processing/data/colmap/sparse/0`

输出数据说明：

- `cameras.bin`：相机内参
- `images.bin`：每张图像的外参与观测关系
- `points3D.bin`：稀疏三维点云

可视化：

- COLMAP GUI 打开该模型目录可查看稀疏重建

### Step 2: 3DGS 训练（官方 gaussian-splatting）

基础功能：

- 调用官方 `gaussian-splatting/train.py` 进行高斯场训练
- 从 COLMAP 稀疏点初始化并优化高斯参数

输出路径：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/3dgs`

输出数据说明：

- `point_cloud/iteration_*/point_cloud.ply`：各保存迭代的高斯点云
- `point_cloud.ply`：统一导出的最新结果（便于后续步骤读取）

可视化：

- 用 SIBR viewer 或支持 PLY/3DGS 的工具查看
- Open3D 简看：

```python
import open3d as o3d
pcd = o3d.io.read_point_cloud('/mnt/github/map_data_processing/data/uav3d_gpu_project/output/3dgs/point_cloud.ply')
o3d.visualization.draw_geometries([pcd])
```

### Step 3: YOLO 建筑检测

基础功能：

- 对输入图像做目标检测，生成框与可视化图

输出路径：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/detection`

输出数据说明：

- `predict*/labels/*.txt`：每张图像的检测结果（YOLO 标注格式）
- `predict*/*.jpg`：叠加检测框的可视化图

可视化：

- 直接查看 `predict*` 下 jpg

### Step 4: SAM 分割（VR/basic）

基础功能：

- 基于 YOLO 检测框进行实例级分割
- 生成单实例掩码与合并掩码

输出路径（VR 模式）：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/segmentation_vr`

输出数据说明：

- `*_det*_mask.png`：每个检测目标的分割掩码
- `*_combined_mask.png`：按实例ID编码的合并掩码
- `segmentation_log.json`：处理日志

可视化：

- 用任意图片工具查看掩码 png

### Step 5: 矢量化（VR/basic）

基础功能：

- 将分割掩码轮廓转换为矢量面
- 结合三维数据补充高度、面积、体积等属性

输出路径（VR 模式）：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/vectors_vr`

输出数据说明：

- `building_vectors.shp`：Shapefile 矢量数据
- `building_vectors.geojson`：GeoJSON 矢量数据
- `vector_report.json`：矢量统计报告

可视化：

- QGIS/ArcGIS 打开 `.shp` 或 `.geojson`

### Step 6: Gaussian 实例分组

基础功能：

- 将 3D 高斯点投影到多视角掩码进行投票
- 给高斯点分配实例标签

输出路径：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/grouping`

输出数据说明：

- `instance_labels.npy`：每个高斯点的实例标签
- `instance_*.ply`：每个实例对应的高斯点子集
- `instance_info.json`：实例统计信息

可视化：

- 用 Open3D 打开 `instance_*.ply`

### Step 7: Mesh 提取

基础功能：

- 从高斯点云重建场景网格（优先 Poisson）
- 可选按实例输出独立网格

输出路径：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/mesh`

输出数据说明：

- `scene_mesh.obj` / `scene_mesh.ply`：全场景网格
- `instances/instance_*.obj|ply`：实例网格
- `instances/instance_meshes.json`：实例网格统计

可视化：

- MeshLab/Blender 打开 `scene_mesh.obj`

---

## 最终输出物说明

按项目交付角度，最终产物建议以以下三类文件为主：

- 三维网格模型：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/mesh/scene_mesh.obj`
- 建筑矢量成果：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/vectors_vr/building_vectors.geojson`
- 训练高斯场成果：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/3dgs/point_cloud.ply`

这三类输出分别用于：

- 3D 场景展示与建模（OBJ/PLY Mesh）
- GIS 平台空间分析（GeoJSON/SHP）
- 3DGS 渲染与后续算法处理（PLY 高斯点云）
