# UAV 3D GPU Pipeline 说明（V2）

本文档基于当前 `src/gpu/run_gpu_pipeline.sh` 的实际实现，说明整条 GPU 流程的步骤、功能、输入、输出，以及各阶段的目录组织与断点续跑方式。

---

## 1. 脚本入口

主入口脚本：`src/gpu/run_gpu_pipeline.sh`

### 用法

```bash
bash map_3d/src/gpu/run_gpu_pipeline.sh \
  --image-dir <图片目录> \
  [--output-dir <输出根目录>] \
  [--iterations 7000] \
  [--gpu-id 0] \
  [--mode vr|basic] \
  [--from-step 1] \
  [--to-step 11] \
  [--clean-step-outputs 1]
```

### 参数说明

- `--image-dir`：输入图片目录，必填。
- `--output-dir`：输出根目录，可选；未指定时默认取 `image-dir` 上一级目录下的 `output`。
- `--iterations`：3DGS 训练迭代次数，默认 `7000`。
- `--gpu-id`：使用的 GPU 序号，默认 `0`。
- `--mode`：流程模式，默认 `vr`。
  - `vr`：使用 `04_rec_building_segmentation_VR.py` 和 `05_generate_vectors_VR.py`
  - `basic`：使用 `04_rec_building_segmentation.py` 和 `05_generate_vectors.py`
- `--from-step`：起始步骤，默认 `1`。
- `--to-step`：结束步骤，默认 `11`。
- `--clean-step-outputs`：每步执行前是否清理该步输出，支持 `1/0/true/false/yes/no`，默认 `1`。

### 步骤编号

- `1`：COLMAP GPU 重建
- `2`：3DGS 训练
- `3`：YOLO 目标检测
- `4`：SAM 分割
- `5`：矢量化
- `6`：Gaussian 实例分组
- `7`：Mesh 提取
- `8`：对象注册表构建
- `9`：对象属性计算
- `10`：对象质量评估
- `11`：对象足迹生成

### 示例

完整执行：

```bash
conda activate uav3d
bash map_3d/src/gpu/run_gpu_pipeline.sh \
  --image-dir /mnt/github/map_data_processing/data/dataset_banana/images \
  --iterations 7000 \
  --gpu-id 0 \
  --mode vr
```

断点续跑：

```bash
bash map_3d/src/gpu/run_gpu_pipeline.sh \
  --image-dir /mnt/github/map_data_processing/data/dataset_banana/images \
  --from-step 6 \
  --to-step 11 \
  --mode vr \
  --clean-step-outputs 0
```

---

## 2. 输出目录结构

设输出根目录为 `OUTPUT_DIR`，脚本会创建以下子目录：

```text
OUTPUT_DIR/
├── colmap/
├── 3dgs/
├── detection/
├── segmentation_vr/ 或 segmentation/
├── vectors_vr/ 或 vectors/
├── grouping/
├── mesh/
└── twin/
```

脚本运行时会导出这些关键环境变量：

- `UAV_IMAGE_DIR`：输入图片目录
- `OUTPUT_DIR`：输出根目录
- `PROJECT_DIR`：`OUTPUT_DIR` 的上一级目录
- `COLMAP_DIR`：`OUTPUT_DIR/colmap`
- `GAUSSIAN_DIR`：`OUTPUT_DIR/3dgs`
- `DETECTION_DIR`：`OUTPUT_DIR/detection`
- `SEGMENTATION_DIR`：`OUTPUT_DIR/segmentation_vr` 或 `OUTPUT_DIR/segmentation`
- `VECTORS_DIR`：`OUTPUT_DIR/vectors_vr` 或 `OUTPUT_DIR/vectors`
- `GROUPING_DIR`：`OUTPUT_DIR/grouping`
- `MESH_DIR`：`OUTPUT_DIR/mesh`
- `TWIN_DIR`：`OUTPUT_DIR/twin`
- `DETECTION_LABEL_DIR`：`OUTPUT_DIR/detection/predict/labels`
- `COLMAP_SPARSE_DIR`：`OUTPUT_DIR/colmap/sparse/0`

---

## 3. 全流程说明

## Step 1：COLMAP GPU 重建

### 功能

将输入影像做 SfM 重建，建立相机位姿、相机内参与稀疏三维结构，为后续 3DGS 与 2D/3D 对齐提供统一空间参考。

### 输入

- `UAV_IMAGE_DIR` 中的原始无人机图片

### 输出目录

- `COLMAP_DIR`
- 核心稀疏模型目录：`COLMAP_SPARSE_DIR`

### 主要输出

- `colmap/sparse/0/cameras.bin`
- `colmap/sparse/0/images.bin`
- `colmap/sparse/0/points3D.bin`

### 给后续步骤提供什么

- Step 2 使用相机与稀疏重建结果训练高斯场
- Step 6 使用相机位姿将 2D 掩码关联回 3D 高斯点

---

## Step 2：3DGS 训练

调用脚本：`src/gpu/02_train_gsplat_v3.py`

### 功能

基于 Step 1 的重建结果训练全场景 Gaussian Splatting 模型，得到可渲染、可分组、可进一步提取 Mesh 的三维高斯场。

### 输入

- 原始图片目录：`UAV_IMAGE_DIR`
- COLMAP 稀疏模型：`COLMAP_SPARSE_DIR`
- 训练参数：`--iterations`、`--gpu-id`

### 输出目录

- `GAUSSIAN_DIR`

### 主要输出

- `3dgs/point_cloud/iteration_*/point_cloud.ply`
- 通常还会生成供后续读取的最终高斯点云结果

### 给后续步骤提供什么

- Step 5 可引用高斯场估计对象高度或空间尺度
- Step 6 使用高斯点做实例分组
- Step 7 用高斯点生成 Mesh

---

## Step 3：YOLO 目标检测

调用脚本：`src/gpu/03_rec_building_yolo.sh`

### 功能

对输入影像进行目标检测，生成目标框，作为 Step 4 SAM 分割的提示输入。

### 输入

- 原始图片目录：`UAV_IMAGE_DIR`

### 输出目录

- `DETECTION_DIR`

### 主要输出

- `detection/predict/labels/*.txt`：YOLO 标签结果
- `detection/predict/*.jpg` 或其他可视化图像

### 脚本内校验

主流程要求 `detection/predict` 目录必须存在，否则判定 Step 3 失败。

### 给后续步骤提供什么

- Step 4 使用检测框做实例分割 prompt

---

## Step 4：SAM 分割

根据 `--mode` 自动选择：

- `vr`：`src/gpu/04_rec_building_segmentation_VR.py`
- `basic`：`src/gpu/04_rec_building_segmentation.py`

### 功能

对 Step 3 生成的检测框做精细实例分割，得到逐实例掩码与合并掩码。

### 输入

- 原始图片目录：`UAV_IMAGE_DIR`
- 检测标签目录：`DETECTION_LABEL_DIR`
- Step 3 的检测输出

### 输出目录

- `SEGMENTATION_DIR`
  - `vr` 模式：`segmentation_vr`
  - `basic` 模式：`segmentation`

### 主要输出

- `*_det*_mask.png`：单检测目标掩码
- `*_combined_mask.png`：合并后的实例掩码
- 其他日志或过程文件

### 脚本内校验

主流程要求 `SEGMENTATION_DIR` 下至少存在一个 `*_combined_mask.png`，否则判定 Step 4 失败。

### 给后续步骤提供什么

- Step 5 将掩码转换为矢量结果
- Step 6 将 2D 掩码映射到 3D 高斯点

---

## Step 5：矢量化

根据 `--mode` 自动选择：

- `vr`：`src/gpu/05_generate_vectors_VR.py`
- `basic`：`src/gpu/05_generate_vectors.py`

### 功能

把 Step 4 的实例分割结果转换为 GIS 友好的矢量成果，并输出统计或报告信息。

### 输入

- `SEGMENTATION_DIR` 中的分割掩码
- 原始图片目录：`UAV_IMAGE_DIR`
- 可能结合 `GAUSSIAN_DIR` 中的高斯场做尺度或高度辅助

### 输出目录

- `VECTORS_DIR`
  - `vr` 模式：`vectors_vr`
  - `basic` 模式：`vectors`

### 常见输出

- 矢量面文件，如 `.geojson`、`.shp`
- 矢量统计报告，如 `vector_report.json`

### 给后续步骤提供什么

- Step 11 会优先尝试把对象 footprint 映射到矢量成果的坐标范围

---

## Step 6：Gaussian 实例分组

调用脚本：`src/gpu/06_gaussian_grouping.py`

### 功能

把 2D 分割掩码、COLMAP 相机位姿与 3DGS 高斯点结合起来，为高斯点分配实例标签，得到单对象的高斯点子集。

### 输入

- 高斯场目录：`GAUSSIAN_DIR`
- 分割掩码目录：`MASK_DIR`（由 `SEGMENTATION_DIR` 映射）
- COLMAP 位姿目录：`COLMAP_SPARSE_DIR`

### 输出目录

- `GROUPING_DIR`

### 主要输出

- `grouping/instance_labels.npy`：每个高斯点的实例标签
- `grouping/instance_*.ply`：按实例拆分的高斯点子集
- `grouping/instance_info.json`：实例信息与统计
- `grouping/grouping_stats.json`：分组汇总统计

### 脚本内校验

主流程要求：

- `grouping/grouping_stats.json` 必须存在
- `matched_mask_count` 必须大于 `0`

否则判定 Step 6 失败。

### 给后续步骤提供什么

- Step 7 按实例生成 Mesh
- Step 8 构建对象注册表
- Step 9/10/11 持续补充对象属性、质量和足迹

---

## Step 7：Mesh 提取

调用脚本：`src/gpu/07_extract_mesh.py`

### 功能

从全场景高斯点云与实例高斯子集生成三维 Mesh。优先使用 Poisson 重建，必要时退化到 Ball Pivoting、Convex Hull 或包围盒 Mesh。

### 输入

- 高斯场目录：`GAUSSIAN_DIR`
- 分组实例目录：`GROUPING_DIR`
- 原始图片目录：`UAV_IMAGE_DIR`（当前脚本中作为可选输入）

### 输出目录

- `MESH_DIR`

### 主要输出

- 全场景 Mesh 文件
- `mesh/instances/instance_*.obj`
- `mesh/instances/instance_*.ply`
- `mesh/instances/instance_meshes.json`

### 说明

当前实现的核心是几何 Mesh 输出，不是完整纹理重建流程。

### 给后续步骤提供什么

- Step 8 读取实例 Mesh 和实例统计，构建对象几何主数据
- Step 9/10 使用 Mesh 顶点、面数等信息生成属性和质量评分

---

## Step 8：对象注册表构建

调用脚本：`src/gpu/08_build_object_registry.py`

### 功能

把 Step 6 的实例分组结果和 Step 7 的实例 Mesh 组织成统一的对象化目录结构，形成场景级对象注册表。

### 输入

- `grouping/instance_info.json`
- `grouping/instance_labels.npy`
- `grouping/instance_*.ply`
- `mesh/instances/instance_meshes.json`
- `mesh/instances/instance_*.obj|ply`

### 输出目录

- `TWIN_DIR`

### 主要输出

- `twin/objects/registry.json`
- `twin/objects/<object_id>/object.json`
- `twin/objects/<object_id>/geometry.json`
- `twin/objects/<object_id>/attributes.json`
- `twin/objects/<object_id>/quality.json`
- `twin/objects/<object_id>/observations.json`
- `twin/objects/<object_id>/products.json`
- `twin/index/object_ids.json`
- `twin/index/object_lookup_by_instance.json`
- `twin/index/scene_summary.json`

### 作用

从这一阶段开始，输出不再只是算法中间文件，而是统一的对象资产结构，便于后续质量评估、GIS 导出和数字孪生系统接入。

---

## Step 9：对象属性计算

调用脚本：`src/gpu/09_compute_object_attributes.py`

### 功能

基于对象注册表、实例高斯点和实例 Mesh，为每个对象补充结构化属性，包括数量、位置、尺寸、高度、面积估计等。

### 输入

- `twin/objects/registry.json`
- `twin/objects/<object_id>/geometry.json`
- `twin/objects/<object_id>/attributes.json`
- `grouping/instance_info.json`
- `mesh/instances/instance_meshes.json`

### 输出目录

- `TWIN_DIR`

### 主要输出

- 更新后的 `twin/objects/<object_id>/attributes.json`
- `twin/index/object_attribute_summary.json`
- 更新后的 `twin/index/scene_summary.json`

### 当前计算内容

- 高斯点数量
- Mesh 顶点数、面数
- 3D 包围盒尺寸
- `footprint_area_est`
- `bbox_volume`
- 基于实例点云 `z` 分布的高度估计：`instance_z_p95_minus_p05`

---

## Step 10：对象质量评估

调用脚本：`src/gpu/10_evaluate_object_quality.py`

### 功能

基于对象属性与几何信息，为每个对象打质量分，并汇总场景级质量统计，供筛选、验收或前端展示使用。

### 输入

- `twin/objects/registry.json`
- `twin/objects/<object_id>/geometry.json`
- `twin/objects/<object_id>/attributes.json`
- `grouping/instance_info.json`
- `mesh/instances/instance_meshes.json`

### 输出目录

- `TWIN_DIR`

### 主要输出

- 更新后的 `twin/objects/<object_id>/quality.json`
- `twin/index/object_quality_summary.json`
- 更新后的 `twin/index/scene_summary.json`

### 当前评分依据

- 高斯点数量
- Mesh 面数与顶点数
- Bounding box 合理性
- 高度合理性
- 是否只有 fallback mesh
- 常见问题标记，如：
  - `low_gaussian_count`
  - `mesh_missing`
  - `mesh_fallback_only`
  - `mesh_too_sparse`
  - `bbox_aspect_ratio_extreme`
  - `height_too_low`
  - `height_too_high`

---

## Step 11：对象足迹生成

调用脚本：`src/gpu/11_generate_object_footprints.py`

### 功能

为每个对象生成二维 footprint，并输出场景级 GeoJSON 成果，供 GIS 平台或 Web 平台直接加载。

### 输入

- `twin/objects/registry.json`
- `twin/objects/<object_id>/geometry.json`
- `twin/objects/<object_id>/attributes.json`
- `twin/objects/<object_id>/quality.json`

### 输出目录

- `TWIN_DIR`

### 主要输出

- `twin/objects/<object_id>/footprint.geojson`
- 更新后的 `twin/objects/<object_id>/products.json`
- `twin/exports/twin_objects.geojson`
- `twin/index/object_footprint_summary.json`
- 更新后的 `twin/index/scene_summary.json`

### 当前足迹生成策略

优先级大致如下：

1. 尝试读取对象实例点云，基于 XY 点集生成凸包 footprint
2. 若不可用，则退化为 3D bounds 的顶视矩形
3. 若 Step 5 已输出矢量范围，可将本地场景 footprint 映射到矢量坐标范围

### 最终交付意义

这一阶段形成了对象级与场景级的二维成果入口：

- 单对象：`footprint.geojson`
- 全场景：`twin_objects.geojson`

---

## 4. 步骤之间的依赖关系

```text
Step 1 COLMAP
  -> Step 2 3DGS
  -> Step 6 Gaussian 分组

Step 3 YOLO
  -> Step 4 SAM 分割

Step 4 SAM 分割
  -> Step 5 矢量化
  -> Step 6 Gaussian 分组

Step 6 Gaussian 分组
  -> Step 7 Mesh 提取
  -> Step 8 对象注册表

Step 7 Mesh 提取
  -> Step 8 对象注册表

Step 8 对象注册表
  -> Step 9 属性计算
  -> Step 10 质量评估
  -> Step 11 足迹生成

Step 9 属性计算
  -> Step 10 质量评估
  -> Step 11 足迹生成

Step 10 质量评估
  -> Step 11 足迹生成
```

---

## 5. 清理策略

当 `--clean-step-outputs` 开启时，脚本会在每步执行前清理该步结果：

- Step 1：清空 `COLMAP_DIR`
- Step 2：清空 `GAUSSIAN_DIR` 和 `OUTPUT_DIR/gs_dataset`
- Step 3：清空 `DETECTION_DIR`
- Step 4：清空 `SEGMENTATION_DIR`
- Step 5：清空 `VECTORS_DIR`
- Step 6：清空 `GROUPING_DIR`
- Step 7：清空 `MESH_DIR`
- Step 8：清空 `TWIN_DIR`
- Step 9：删除各对象 `attributes.json` 和属性汇总
- Step 10：删除各对象 `quality.json` 和质量汇总
- Step 11：清空 `twin/exports` 并删除足迹汇总

如果希望保留已有结果进行增量续跑，建议设置：

```bash
--clean-step-outputs 0
```

---

## 6. 当前主流程的最终产物

从当前实现看，主流程最终形成三类结果：

### 1）场景级三维结果

- `3dgs`：全场景 Gaussian 模型
- `mesh`：全场景和实例级 Mesh

### 2）对象级数字孪生成果

- `twin/objects/<object_id>/...`：对象元数据、几何、属性、质量、产品文件
- `twin/index/...`：对象索引和场景汇总

### 3）GIS / 交付成果

- `vectors_vr` 或 `vectors`：矢量化结果
- `twin/exports/twin_objects.geojson`：场景级对象 footprint 集合
- `twin/objects/<object_id>/footprint.geojson`：单对象 footprint

---

## 7. 与旧版文档相比的关键更新

当前 `run_gpu_pipeline.sh` 已不再是只到 Step 7 的流程，而是完整扩展为 Step 11：

- 新增 Step 8：对象注册表构建
- 新增 Step 9：对象属性计算
- 新增 Step 10：对象质量评估
- 新增 Step 11：对象足迹生成

因此当前流程已从“重建 + 分割 + Mesh”扩展为“重建 + 实例化 + 对象资产化 + GIS 导出”的完整对象管线。
