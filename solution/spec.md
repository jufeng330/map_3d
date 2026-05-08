# map_3d 输出物说明书（Spec）

本文档面向交付、集成和二次开发，整理 `map_3d` 当前 GPU 流程产出的主要输出物、对象结构及字段含义。文档重点覆盖：

- 流水线各步骤输出目录
- `grouping / mesh / twin / vectors` 等核心产物
- 对象化输出（`twin/objects/<object_id>`）的 JSON 字段说明
- 场景级汇总文件和导出文件说明

> 说明：本文档基于当前仓库实现整理，重点以 `src/gpu/08_build_object_registry.py`、`09_compute_object_attributes.py`、`10_evaluate_object_quality.py`、`11_generate_object_footprints.py` 中的实际字段为准。

---

## 1. 总体输出目录

假设流程输出根目录为 `OUTPUT_DIR`，当前主流程的核心输出结构如下：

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

### 1.1 顶层输出目录说明

| 目录 | 对象类型 | 来源步骤 | 作用 | 典型消费者 |
|---|---|---:|---|---|
| `colmap/` | 稀疏重建对象 | Step 1 | 保存相机内外参、稀疏点云、位姿关系 | 3DGS 训练、3D 对齐、重投影 |
| `3dgs/` | 高斯场对象 | Step 2 | 保存全场景 Gaussian Splatting 结果 | 分组、mesh 提取、渲染 |
| `detection/` | 2D 检测对象 | Step 3 | 保存 YOLO 检测框与标签 | SAM 分割、对象候选定位 |
| `segmentation_vr/` / `segmentation/` | 2D 分割对象 | Step 4 | 保存实例掩码和合并掩码 | 矢量化、3D 实例分组 |
| `vectors_vr/` / `vectors/` | GIS 矢量对象 | Step 5 | 保存建筑轮廓与矢量统计结果 | GIS 平台、footprint 参考 |
| `grouping/` | 3D 实例分组对象 | Step 6 | 保存高斯点实例标签与实例子集 | mesh、对象注册表 |
| `mesh/` | 网格模型对象 | Step 7 | 保存全场景/实例级 mesh | twin 几何对象、展示交付 |
| `twin/` | 数字孪生对象 | Step 8~11 | 保存对象主数据、属性、质量、足迹和导出文件 | 平台接入、对象查询、GIS 发布 |

---

## 2. 分步骤输出物说明

### 2.1 Step 1：COLMAP 输出

| 文件 / 目录 | 对象类型 | 含义 | 说明 |
|---|---|---|---|
| `colmap/sparse/0/cameras.bin` | 相机参数对象 | 相机内参 | 包含焦距、主点、相机模型等 |
| `colmap/sparse/0/images.bin` | 图像位姿对象 | 每张图片的外参与观测关系 | 用于重投影和多视角对齐 |
| `colmap/sparse/0/points3D.bin` | 稀疏点云对象 | 稀疏三维点云 | 作为后续高斯初始化与空间参考 |

### 2.2 Step 2：3DGS 输出

| 文件 / 目录 | 对象类型 | 含义 | 说明 |
|---|---|---|---|
| `3dgs/point_cloud/iteration_*/point_cloud.ply` | 高斯点云对象 | 各训练迭代保存的高斯点云 | 用于中间检查与调试 |
| `3dgs/point_cloud.ply`（如存在） | 高斯点云对象 | 统一导出的最终高斯点云 | 后续步骤优先消费的场景高斯表示 |

### 2.3 Step 3：检测输出

| 文件 / 目录 | 对象类型 | 含义 | 说明 |
|---|---|---|---|
| `detection/predict/labels/*.txt` | 检测标签对象 | 每张影像的 YOLO 检测框和类别 | SAM 分割的 prompt 输入 |
| `detection/predict/*.jpg` | 可视化对象 | 检测叠框图 | 用于人工检查检测效果 |

### 2.4 Step 4：分割输出

| 文件 / 目录 | 对象类型 | 含义 | 说明 |
|---|---|---|---|
| `segmentation_vr/*_det*_mask.png` | 单实例掩码对象 | 单个检测框对应的实例掩码 | 用于矢量化和 3D 分组 |
| `segmentation_vr/*_combined_mask.png` | 合并掩码对象 | 多实例编码后的合并掩码 | Step 6 核心输入之一 |
| `segmentation_vr/segmentation_log.json` | 处理日志对象 | 分割执行日志 | 记录处理过程、可用于审计 |

### 2.5 Step 5：矢量化输出

| 文件 / 目录 | 对象类型 | 含义 | 说明 |
|---|---|---|---|
| `vectors_vr/building_vectors.shp` | GIS 矢量对象 | 建筑矢量面（Shapefile） | 可直接接入 GIS 平台 |
| `vectors_vr/building_vectors.geojson` | GIS 矢量对象 | 建筑矢量面（GeoJSON） | Web/GIS 系统常用 |
| `vectors_vr/vector_report.json` | 矢量统计对象 | 矢量处理结果统计 | 供报表和质检使用 |

### 2.6 Step 6：实例分组输出

| 文件 / 目录 | 对象类型 | 含义 | 说明 |
|---|---|---|---|
| `grouping/instance_labels.npy` | 实例标签对象 | 每个高斯点所属实例标签 | 实例级高斯切分的核心结果 |
| `grouping/instance_*.ply` | 实例点云对象 | 单实例高斯点子集 | 用于 mesh 提取和对象化 |
| `grouping/instance_info.json` | 实例统计对象 | 每个实例的中心、包围盒、点数等统计 | Step 8/9/10 使用 |
| `grouping/grouping_stats.json` | 分组汇总对象 | 整体分组效果统计 | 包含 `matched_mask_count` 等指标 |

### 2.7 Step 7：Mesh 输出

| 文件 / 目录 | 对象类型 | 含义 | 说明 |
|---|---|---|---|
| `mesh/scene_mesh.obj` / `mesh/scene_mesh.ply` | 场景 mesh 对象 | 全场景网格模型 | 用于三维展示和整体交付 |
| `mesh/instances/instance_*.obj` | 实例 mesh 对象 | 单实例 OBJ 网格 | twin 几何主对象 |
| `mesh/instances/instance_*.ply` | 实例 mesh 对象 | 单实例 PLY 网格 | 兼容不同下游工具 |
| `mesh/instances/instance_meshes.json` | mesh 统计对象 | 实例级 mesh 元数据 | Step 8~10 使用 |

### 2.8 Step 8~11：Twin 输出

| 文件 / 目录 | 对象类型 | 含义 | 说明 |
|---|---|---|---|
| `twin/objects/registry.json` | 对象注册表 | 所有对象主记录 | twin 主入口 |
| `twin/objects/<object_id>/object.json` | 对象主数据 | 对象身份、来源、生命周期 | 主对象卡片 |
| `twin/objects/<object_id>/geometry.json` | 几何对象 | mesh / gaussian / bounds 等几何信息 | 几何主数据 |
| `twin/objects/<object_id>/attributes.json` | 属性对象 | 尺寸、数量、位置、来源等 | 业务属性主数据 |
| `twin/objects/<object_id>/quality.json` | 质量对象 | 评分、证据、问题列表 | 质检与筛选 |
| `twin/objects/<object_id>/observations.json` | 观测对象 | 多视角观测摘要 | 当前预留扩展结构 |
| `twin/objects/<object_id>/products.json` | 产品对象 | footprint / thumbnail 等派生产品记录 | 交付产品索引 |
| `twin/objects/<object_id>/footprint.geojson` | footprint 对象 | 单对象二维足迹 | Step 11 生成 |
| `twin/index/object_ids.json` | 索引对象 | 全部 object_id 列表 | 快速枚举对象 |
| `twin/index/object_lookup_by_instance.json` | 索引对象 | instance_id 到 object_id 的映射 | 关联 Step6 与 twin |
| `twin/index/scene_summary.json` | 场景汇总对象 | 全场景对象汇总信息 | 平台首页、报表 |
| `twin/index/object_attribute_summary.json` | 属性汇总对象 | 对象属性统计汇总 | Step 9 生成 |
| `twin/index/object_quality_summary.json` | 质量汇总对象 | 对象质量统计汇总 | Step 10 生成 |
| `twin/index/object_footprint_summary.json` | 足迹汇总对象 | 足迹生成统计汇总 | Step 11 生成 |
| `twin/exports/twin_objects.geojson` | 导出对象 | 全场景对象 GeoJSON | GIS / Web 平台直接加载 |

---

## 3. twin 对象模型总览

每个对象目录为：

```text
twin/objects/<object_id>/
├── object.json
├── geometry.json
├── attributes.json
├── quality.json
├── observations.json
├── products.json
└── footprint.geojson   # Step 11 后可能存在
```

### 3.1 对象级文件职责

| 文件 | 对象职责 | 面向谁 | 说明 |
|---|---|---|---|
| `object.json` | 身份对象 | 平台主表 / 注册表 | 定义“这个对象是谁” |
| `geometry.json` | 几何对象 | 3D 引擎 / 几何处理 | 定义“对象长什么样” |
| `attributes.json` | 属性对象 | 业务系统 / 报表 | 定义“对象有哪些业务属性” |
| `quality.json` | 质量对象 | 审核 / 质检 / 筛选 | 定义“对象质量如何” |
| `observations.json` | 观测对象 | 多视角分析 | 定义“对象被哪些观测支持” |
| `products.json` | 产品对象 | 交付 / 文件服务 | 定义“对象有哪些派生成果” |
| `footprint.geojson` | 足迹对象 | GIS / Web 地图 | 定义“对象在二维空间中的轮廓” |

---

## 4. object.json 字段说明

来源：`src/gpu/08_build_object_registry.py:150`

### 4.1 object.json 示例结构

```json
{
  "object_id": "obj-000001",
  "instance_id": 1,
  "scene_id": "scene_name",
  "category": "object",
  "category_confidence": null,
  "name": "Object 1",
  "status": "active",
  "source": {
    "grouping_method": "gaussian_grouping_vote",
    "mesh_method": "poisson_reconstruction_or_fallback",
    "grouping_script": "src/gpu/06_gaussian_grouping.py",
    "mesh_script": "src/gpu/07_extract_mesh.py",
    "registry_script": "src/gpu/08_build_object_registry.py"
  },
  "lifecycle": {
    "created_at": "2026-04-23T00:00:00",
    "updated_at": "2026-04-23T00:00:00",
    "version": "v1"
  }
}
```

### 4.2 字段表

| 字段 | 类型 | 含义 | 备注 |
|---|---|---|---|
| `object_id` | string | 对象唯一 ID | 形如 `obj-000001` |
| `instance_id` | int | 对应 Step6 实例编号 | 与 `grouping` 结果关联 |
| `scene_id` | string | 场景 ID | 默认为项目名或输出目录名 |
| `category` | string | 对象类别 | 当前默认值通常为 `object` |
| `category_confidence` | number/null | 类别置信度 | 当前默认为空 |
| `name` | string | 对象显示名称 | 默认 `Object {instance_id}` |
| `status` | string | 对象状态 | 当前默认 `active` |
| `source.grouping_method` | string | 分组方法名 | 当前为 `gaussian_grouping_vote` |
| `source.mesh_method` | string | mesh 方法描述 | 当前为 `poisson_reconstruction_or_fallback` |
| `source.grouping_script` | string | 分组脚本路径 | 源码引用 |
| `source.mesh_script` | string | mesh 脚本路径 | 源码引用 |
| `source.registry_script` | string | 注册表脚本路径 | 源码引用 |
| `lifecycle.created_at` | string | 创建时间 | ISO 时间字符串 |
| `lifecycle.updated_at` | string | 更新时间 | ISO 时间字符串 |
| `lifecycle.version` | string | 对象版本 | 当前默认 `v1` |

---

## 5. geometry.json 字段说明

来源：`src/gpu/08_build_object_registry.py:174`

### 5.1 geometry.json 字段表

| 字段 | 类型 | 含义 | 备注 |
|---|---|---|---|
| `object_id` | string | 对象 ID | 与 `object.json` 一致 |
| `primary_geometry.type` | string | 主几何类型 | `mesh` 或 `gaussian_subset` |
| `primary_geometry.format` | string | 主几何格式 | `obj` 或 `ply` |
| `primary_geometry.path` | string | 主几何相对路径 | 相对于 `OUTPUT_DIR` |
| `primary_geometry.mesh_method` | string/null | 生成 mesh 所用方法 | 如 `poisson` / `convex_hull` |
| `primary_geometry.is_fallback_mesh` | bool | 是否为降级 mesh | true 表示非理想 mesh |
| `geometries.mesh.obj` | string/null | OBJ mesh 路径 | 若存在 |
| `geometries.mesh.ply` | string/null | PLY mesh 路径 | 若存在 |
| `geometries.mesh.mesh_method` | string/null | mesh 方法 | 与主几何一致 |
| `geometries.mesh.is_fallback_mesh` | bool | 是否为 fallback mesh | 用于质量判断 |
| `geometries.gaussian_subset.ply` | string/null | 实例高斯子集 PLY 路径 | 对应 `grouping/instance_*.ply` |
| `geometries.gaussian_subset.labels` | string/null | 实例标签路径 | 通常指向 `instance_labels.npy` |
| `geometries.bounds_3d` | object/null | 三维包围盒 | 含 `min` 和 `max` |
| `geometries.center_3d` | number[3]/null | 三维中心点 | `[x, y, z]` |
| `crs.type` | string | 坐标系类型 | 当前默认 `local_scene` |

### 5.2 bounds_3d 子字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `bounds_3d.min` | number[3] | 包围盒最小坐标 `[x, y, z]` |
| `bounds_3d.max` | number[3] | 包围盒最大坐标 `[x, y, z]` |

---

## 6. attributes.json 字段说明

来源：`src/gpu/09_compute_object_attributes.py:245`

### 6.1 attributes.json 顶层字段

| 字段 | 类型 | 含义 | 备注 |
|---|---|---|---|
| `object_id` | string | 对象 ID | 主键 |
| `instance_id` | int | 实例 ID | 来自 Step6 |
| `scene_id` | string | 场景 ID | 场景标识 |
| `basic` | object | 基础数量属性 | 高斯点数、mesh 顶点/面数 |
| `location` | object | 位置属性 | 中心点、包围盒 |
| `size` | object/null | 尺寸属性 | 高、长、宽、面积、体积等 |
| `semantic` | object | 语义属性 | 类别与来源 |
| `derived` | object | 派生属性 | 是否有 mesh、footprint 等 |
| `sources` | object | 源文件路径 | 便于追溯 |
| `updated_at` | string | 更新时间 | ISO 时间字符串 |
| `version` | string | 版本号 | 当前默认 `v1` |

### 6.2 basic 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `basic.num_gaussians` | int | 该对象包含的高斯点数量 |
| `basic.num_mesh_vertices` | int | mesh 顶点数 |
| `basic.num_mesh_faces` | int | mesh 面片数 |

### 6.3 location 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `location.center_3d` | number[3]/null | 对象三维中心点 |
| `location.bounds_3d` | object/null | 三维包围盒 |

### 6.4 size 字段

| 字段 | 类型 | 含义 | 备注 |
|---|---|---|---|
| `size.width` | number | X 方向宽度 | 由包围盒计算 |
| `size.length` | number | Y 方向长度 | 由包围盒计算 |
| `size.height` | number | 对象高度 | 优先使用实例点云分位数高度 |
| `size.height_bbox` | number | 包围盒高度 | 原始 bbox 的 Z 方向高度 |
| `size.height_method` | string | 高度估计方法 | 如 `instance_z_p95_minus_p05` |
| `size.height_z_p05` | number/null | 5 分位高度 | 若基于点云统计 |
| `size.height_z_p95` | number/null | 95 分位高度 | 若基于点云统计 |
| `size.footprint_area_est` | number | 估计 footprint 面积 | 本地坐标平面估计 |
| `size.bbox_volume` | number | 包围盒体积 | `footprint_area_est * height` |

### 6.5 semantic 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `semantic.class_name` | string | 对象类别名称 |
| `semantic.class_source` | string | 类别来源 | 当前默认 `2d_detection_and_segmentation_then_3d_grouping` |

### 6.6 derived 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `derived.has_mesh` | bool | 是否有 mesh 几何 |
| `derived.is_fallback_mesh` | bool | mesh 是否为降级结果 |
| `derived.has_footprint` | bool | 是否已生成 footprint |
| `derived.has_textured_model` | bool | 是否有纹理模型 |
| `derived.primary_geometry` | string/null | 主几何类型 |

### 6.7 sources 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `sources.grouping_instance_info` | string | `grouping/instance_info.json` 绝对路径 |
| `sources.mesh_instance_info` | string | `mesh/instances/instance_meshes.json` 绝对路径 |
| `sources.gaussian_subset_ply` | string/null | 实例点云绝对路径 |
| `sources.mesh_obj` | string/null | OBJ mesh 绝对路径 |
| `sources.mesh_ply` | string/null | PLY mesh 绝对路径 |

---

## 7. quality.json 字段说明

来源：`src/gpu/10_evaluate_object_quality.py:240`

### 7.1 quality.json 顶层字段

| 字段 | 类型 | 含义 | 备注 |
|---|---|---|---|
| `object_id` | string | 对象 ID | 主键 |
| `instance_id` | int | 实例 ID | 与 Step6 对齐 |
| `scene_id` | string | 场景 ID | 场景标识 |
| `quality` | object | 质量评分 | 各项分数 |
| `evidence` | object | 质量证据 | 顶点数、面数、bbox 等 |
| `issues` | string[] | 质量问题列表 | 用于筛选和质检 |
| `updated_at` | string | 更新时间 | ISO 时间 |
| `version` | string | 版本 | 当前默认 `v1` |

### 7.2 quality 子字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `quality.overall_score` | number | 综合质量分 |
| `quality.grouping_score` | number | 分组质量分 |
| `quality.mesh_score` | number | mesh 质量分 |
| `quality.bbox_score` | number | 包围盒合理性分 |
| `quality.height_score` | number | 高度合理性分 |
| `quality.observation_coverage_score` | number/null | 观测覆盖分 | 当前多为空 |

### 7.3 evidence 子字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `evidence.num_supporting_views` | int/null | 支撑视角数 |
| `evidence.num_mask_votes` | int/null | mask 投票数 |
| `evidence.gaussian_count` | int | 高斯点数 |
| `evidence.mesh_vertices` | int | mesh 顶点数 |
| `evidence.mesh_faces` | int | mesh 面数 |
| `evidence.mesh_method` | string/null | mesh 方法 |
| `evidence.is_fallback_mesh` | bool | 是否为降级 mesh |
| `evidence.mesh_is_watertight` | bool/null | mesh 是否闭合 |
| `evidence.bounds_3d` | object/null | 三维包围盒 |
| `evidence.height_method` | string/null | 高度估计方法 |
| `evidence.instance_info_present` | bool | 是否存在实例统计 |
| `evidence.mesh_info_present` | bool | 是否存在 mesh 统计 |

### 7.4 issues 常见枚举

| 问题码 | 含义 |
|---|---|
| `low_gaussian_count` | 高斯点太少 |
| `mesh_missing` | 缺少 mesh |
| `mesh_fallback_only` | 只有降级 mesh |
| `mesh_too_sparse` | mesh 面数太少 |
| `mesh_vertices_too_few` | mesh 顶点太少 |
| `bounds_missing` | 缺少包围盒 |
| `invalid_bbox` | 包围盒非法 |
| `bbox_aspect_ratio_extreme` | 包围盒长宽高比异常 |
| `height_too_low` | 高度过低 |
| `height_too_high` | 高度过高 |

---

## 8. observations.json 字段说明

来源：`src/gpu/08_build_object_registry.py:300`

### 8.1 字段表

| 字段 | 类型 | 含义 | 备注 |
|---|---|---|---|
| `object_id` | string | 对象 ID | 主键 |
| `observations` | array | 观测列表 | 当前默认空列表 |
| `summary.num_views` | int/null | 观测视角数 | 预留字段 |
| `summary.best_view` | string/null | 最佳视角 | 预留字段 |
| `summary.note` | string | 说明 | 当前提示待从多视角明细补充 |

---

## 9. products.json 字段说明

来源：`src/gpu/08_build_object_registry.py:312`

### 9.1 字段表

| 字段 | 类型 | 含义 | 备注 |
|---|---|---|---|
| `object_id` | string | 对象 ID | 主键 |
| `products.footprint.available` | bool | 是否有 footprint 成果 | Step 11 后可能更新 |
| `products.footprint.path` | string/null | footprint 文件路径 | 通常为 `footprint.geojson` |
| `products.footprint.format` | string/null | footprint 格式 | 如 `geojson` |
| `products.roof_polygon.available` | bool | 是否有屋顶多边形 | 预留 |
| `products.roof_polygon.path` | string/null | 屋顶多边形路径 | 预留 |
| `products.roof_polygon.format` | string/null | 屋顶多边形格式 | 预留 |
| `products.thumbnail.available` | bool | 是否有缩略图 | 预留 |
| `products.thumbnail.path` | string/null | 缩略图路径 | 预留 |

---

## 10. footprint.geojson 与 twin_objects.geojson 说明

来源：`src/gpu/11_generate_object_footprints.py:443`

### 10.1 GeoJSON Feature 属性字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `object_id` | string | 对象 ID |
| `instance_id` | int | 实例 ID |
| `scene_id` | string | 场景 ID |
| `category` | string | 对象类别 |
| `category_source` | string | 类别来源 |
| `category_confidence` | number/null | 类别置信度 |
| `primary_geometry` | string/null | 主几何类型 |
| `num_gaussians` | int | 高斯点数 |
| `num_mesh_vertices` | int | mesh 顶点数 |
| `num_mesh_faces` | int | mesh 面数 |
| `height` | number/null | 对象高度 |
| `footprint_area_est` | number/null | 足迹面积（当前坐标系） |
| `footprint_area_m2` | number/null | 足迹面积（平方米） |
| `overall_score` | number/null | 综合质量分 |
| `mesh_score` | number/null | mesh 质量分 |
| `bbox_score` | number/null | 包围盒分 |
| `quality_issues` | string[] | 质量问题列表 |
| `crs_type` | string | 坐标系类型 |
| `footprint_method` | string | 足迹生成方法 |

### 10.2 footprint_method 含义

| 值 | 含义 |
|---|---|
| `gaussian_xy_convex_hull` | 基于实例点云 XY 凸包生成 |
| `bbox_topdown_rect_fallback` | 使用三维包围盒顶视矩形兜底生成 |
| `none` | 无法生成 footprint |

---

## 11. twin/index 下的汇总文件说明

### 11.1 索引与注册表文件

| 文件 | 作用 | 说明 |
|---|---|---|
| `twin/index/object_ids.json` | 对象 ID 列表 | 快速枚举所有对象 |
| `twin/index/object_lookup_by_instance.json` | 实例映射索引 | 由 `instance_id -> object_id` |
| `twin/objects/registry.json` | 主注册表 | 全场景对象主记录 |

### 11.2 汇总统计文件

| 文件 | 来源步骤 | 作用 | 主要内容 |
|---|---:|---|---|
| `twin/index/scene_summary.json` | Step 8~11 | 全场景总体统计 | 对象数、mesh 数、属性汇总、质量汇总、footprint 汇总 |
| `twin/index/object_attribute_summary.json` | Step 9 | 属性统计汇总 | 总高斯数、总 mesh 面数、高度统计、面积统计 |
| `twin/index/object_quality_summary.json` | Step 10 | 质量统计汇总 | 高质量对象数、问题计数、分数统计 |
| `twin/index/object_footprint_summary.json` | Step 11 | 足迹统计汇总 | footprint 生成结果与导出统计 |

### 11.3 object_attribute_summary.json 主要字段

| 字段 | 含义 |
|---|---|
| `object_count` | 对象总数 |
| `mesh_object_count` | 有 mesh 的对象数 |
| `gaussian_only_count` | 只有高斯子集、无 mesh 的对象数 |
| `total_gaussians` | 全场景高斯点总数 |
| `total_mesh_vertices` | 全场景 mesh 顶点总数 |
| `total_mesh_faces` | 全场景 mesh 面总数 |
| `height_stats` | 高度统计（min/max/mean/sum） |
| `footprint_area_stats` | 面积统计（min/max/mean/sum） |
| `updated_at` | 更新时间 |

### 11.4 object_quality_summary.json 主要字段

| 字段 | 含义 |
|---|---|
| `object_count` | 对象总数 |
| `scored_object_count` | 已完成评分的对象数 |
| `mesh_ready_count` | mesh 就绪对象数 |
| `high_quality_count` | 高质量对象数 |
| `score_stats` | 分数统计（min/max/mean/sum） |
| `issue_counts` | 各问题码出现次数 |
| `updated_at` | 更新时间 |

---

## 12. 推荐给外部系统的最小消费集合

如果外部系统只需要最核心可用输出，推荐消费以下文件：

| 场景 | 推荐文件 | 说明 |
|---|---|---|
| 三维对象主数据 | `twin/objects/registry.json` | 获取对象总表 |
| 单对象元数据 | `twin/objects/<object_id>/object.json` | 获取对象身份信息 |
| 单对象几何 | `twin/objects/<object_id>/geometry.json` | 获取 3D 几何引用 |
| 单对象属性 | `twin/objects/<object_id>/attributes.json` | 获取尺寸、数量、位置 |
| 单对象质量 | `twin/objects/<object_id>/quality.json` | 获取质检信息 |
| 全场景 GIS 发布 | `twin/exports/twin_objects.geojson` | GIS / Web 地图优先使用 |
| 建筑矢量结果 | `vectors_vr/building_vectors.geojson` | Step 5 的业务矢量结果 |

---

## 13. 命名约定说明

| 命名 | 含义 |
|---|---|
| `instance_id` | Step 6 实例编号，偏算法内部编号 |
| `object_id` | twin 层对象编号，偏业务对象编号 |
| `scene_id` | 场景编号，用于场景级聚合 |
| `gaussian_subset` | 某对象对应的高斯点子集 |
| `primary_geometry` | 当前对象优先展示/使用的几何形式 |
| `fallback_mesh` | 当高质量 mesh 无法提取时的降级网格结果 |

---

## 14. 当前规范边界

当前输出物规范具备以下特点：

| 维度 | 当前状态 |
|---|---|
| 对象化 | 已具备 |
| 场景汇总 | 已具备 |
| GIS 导出 | 已具备 |
| 纹理模型 | 暂未具备 |
| 标准测绘级坐标保证 | 暂未具备 |
| 完整观测证据链 | 预留结构，尚未补齐 |
| 多类别稳定分类 | 部分具备，当前仍偏通用对象模型 |

因此，当前 `map_3d` 输出物更适合：
- 业务对象化管理
- 建筑/目标实例资产整理
- GIS / Web 展示接入
- 研发验证与场景分析

而不应直接等价理解为：
- 测绘级标准成果库
- 完整 BIM / 纹理三维模型交付库
- 已完全稳定的多类别自动实例库
