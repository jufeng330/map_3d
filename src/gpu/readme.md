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

算法：
- COLMAP
可视化：
- COLMAP GUI 打开该模型目录可查看稀疏重建

### Step 2: 3DGS 训练（官方 gaussian-splatting）

基础功能：

- 调用官方 `gaussian-splatting/train.py` 进行高斯场训练
- 从 COLMAP 稀疏点初始化并优化高斯参数

输出路径：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/3dgs`

输出数据说明：
- 点云数据
- `point_cloud/iteration_*/point_cloud.ply`：各保存迭代的高斯点云
- `point_cloud.ply`：统一导出的最新结果（便于后续步骤读取）

可视化：
- 用 supersplat 的工具查看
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
- 生成单实例掩码与合并掩码，SAM 解决了从“大概位置”到“精确轮廓
- 为图像中的每个独立个体分配唯一的 ID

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
- TODO: 当前功能存在严重问题需要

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
- 给高斯点分配实例标签，具备语义意识。明确知道哪些点属于同一物体
- 从一团点云到一个具体物体”跨越的关键步骤。它利用 2D 分割的成果（Step 4 的 SAM 结果）反向约束 3D 空间中的高斯点。

算法说明：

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
- 它将发散的、半透明的 3D 高斯点（Gaussians） 真正固化为具有几何拓扑结构的 三角网格（Mesh）。 
- GIS 软件支持 3D 图层。你可以将 scene_mesh.obj 叠加在你之前生成的 building_vectors.shp（矢量面） 之上，实现“2D 矢量 + 3D 实体”的联动显示

输出路径：`/mnt/github/map_data_processing/data/uav3d_gpu_project/output/mesh`

输出数据说明：

- `scene_mesh.obj` / `scene_mesh.ply`：全场景网格
- `instances/instance_*.obj|ply`：实例网格
- `instances/instance_meshes.json`：实例网格统计

可视化：

- MeshLab/Blender 打开 `scene_mesh.obj`

---

## 与 WebODM 输出物对标说明

本节用于对比 WebODM 常见输出物与本 GPU 流水线输出物的对应关系，帮助判断两套系统在交付结果上的重叠、差异与各自独有能力。

### 1. WebODM 中也有、且本 README 输出物里存在的内容

| WebODM 输出物 | 本 GPU 流水线对应输出 | 是否对应 | 主要差别 |
|---|---|---|---|
| `cameras.json` | `Step 1` 的 `cameras.bin` | 部分对应 | 都描述相机参数，但 WebODM 是可直接阅读的 JSON；本流程是 COLMAP 原生二进制格式，偏算法中间结果，需要解析后才能直接使用。 |
| `images.json` | `Step 1` 的 `images.bin` | 部分对应 | 都包含影像位姿/观测关系；WebODM 输出更偏交付与集成，本流程保留的是 COLMAP 重建原始结果。 |
| `odm_filterpoints/point_cloud.ply` | `Step 2` 的 `point_cloud.ply` | 部分对应 | 两者都是点云类成果，但 WebODM 这里是滤波后的密集 RGB 点云；本流程输出的是 3DGS 高斯点云 PLY，服务于高斯渲染与后续分组/Mesh 处理，不等价于传统密集点云。 |
| `odm_meshing/odm_3dmodel.ply` | `Step 7` 的 `scene_mesh.obj` / `scene_mesh.ply` | 基本对应 | 都是网格模型；WebODM 更偏摄影测量白模，本流程是从高斯点云反求出的 Mesh，且额外支持实例级 Mesh。 |
| `log.json` / `task_output.txt` | `Step 4` 的 `segmentation_log.json`、`Step 5` 的 `vector_report.json`、`Step 6` 的 `instance_info.json` | 弱对应 | 都带有处理过程信息，但 WebODM 提供的是任务级完整日志；本流程当前是步骤级日志/统计，未统一汇总为单一全流程日志。 |

### 2. 双方都能产出，但表达重点不同的内容

- **三维模型**：WebODM 提供的是传统摄影测量链路下的白模/纹理模型；本流程提供的是基于 Gaussian Splatting 的高斯场结果，以及由高斯场进一步提取出的 Mesh。
- **相机位姿成果**：WebODM 以 `cameras.json`、`images.json` 形式更适合工程对接；本流程以 `cameras.bin`、`images.bin` 形式保留 COLMAP 原始重建结果，更适合算法链路继续处理。
- **日志与统计**：WebODM 有完整任务日志、性能统计、质量报告；本流程更偏算法模块自己的统计结果，暂未形成统一的任务总报告。

### 3. WebODM 独有，而本 GPU README 当前未包含的输出物

以下输出物在 WebODM 描述中存在，但本 `src/gpu/readme.md` 的 GPU 流水线输出物中**没有对应交付**：

- `all.zip`：网页端全量成果压缩包
- `benchmark.txt`：性能耗时与硬件统计
- `entwine_pointcloud`：用于 Potree/Web 端海量点云浏览的切片点云
- `gcp`：地面控制点成果
- `odm_dem/dsm.tif`、`dtm.tif`：DSM/DTM 高程模型
- `odm_georeferencing/odm_georeferenced_model.las/laz`：带真实地理坐标的点云
- `odm_orthophoto/odm_orthophoto.tif`：正射影像
- `odm_report`：质量评估报告
- `odm_texturing/odm_textured_model.obj`、`.mtl`、纹理图：带纹理 3D 模型
- `odm_texturing_25d`：2.5D 纹理模型
- `opensfm`：重建中间文件集合
- `options.json`：任务参数配置

这些输出说明 WebODM 更偏**标准摄影测量生产链**，尤其强调正射、DEM、地理坐标点云、质量报告与纹理模型等测绘/交付成果。

### 4. 本 GPU 流水线独有，而 WebODM 列表中未体现的输出物

以下输出物是本 GPU 流水线的特色能力，在你提供的 WebODM 输出物列表中没有直接对应项：

- `predict*/labels/*.txt`、`predict*/*.jpg`：YOLO 建筑检测结果与检测可视化
- `*_det*_mask.png`、`*_combined_mask.png`：SAM 实例分割掩码
- `building_vectors.shp`、`building_vectors.geojson`：建筑矢量成果
- `instance_labels.npy`、`instance_*.ply`、`instance_info.json`：Gaussian 实例分组结果
- `instances/instance_*.obj|ply`、`instance_meshes.json`：实例级 Mesh 输出

这些输出说明本流程更偏**面向建筑目标理解的三维 AI 处理链**：不仅重建场景，还继续完成检测、分割、矢量化、实例分组和实例级 Mesh 提取。

### 5. 结论

如果从交付物角度看：

- **WebODM 更像标准航测/摄影测量平台**，重点是正射、DEM、地理坐标点云、纹理模型和质量报告。
- **本 GPU 流水线更像面向建筑目标分析的 3D AI 管线**，重点是高斯场、实例分割、建筑矢量化、实例级高斯分组与 Mesh。
- 两者在**位姿结果、点云、Mesh**这三类成果上存在交集，但底层表达方式和最终用途并不完全相同。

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
