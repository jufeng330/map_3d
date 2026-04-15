# 05_generate_vectors_VR.py 矢量质量问题分析与重构方案

## 1. 背景

当前 `./src/gpu/05_generate_vectors_VR.py` 输出的矢量数据质量较差，主要表现为：

1. 输入的分割掩码数量较多，但最终输出的矢量要素数量明显偏少。
2. 输出的矢量形状较差，位置坐标也不正确。

本文档先描述当前实现路径，再分析问题原因，最后给出一个可落地的重构方案。

---

## 2. 当前实现路径

GPU VR 模式下，当前处理链路如下：

1. `src/gpu/03_rec_building_yolo.sh`
   - 对原始 UAV 图像做建筑检测。
   - 输出 YOLO 检测框到 `output/detection/predict/labels/*.txt`。

2. `src/gpu/04_rec_building_segmentation_VR.py`
   - 读取 YOLO 检测框。
   - 用检测框作为 SAM 提示，对每张图像进行建筑分割。
   - 输出两类掩码到 `output/segmentation_vr/`：
     - 单实例掩码：`*_mask.png`
     - 合并实例掩码：`*_combined_mask.png`

3. `src/gpu/02_train_gsplat_v3.py`
   - 训练 / 导出 3DGS 点云。
   - 输出 `output/3dgs/*.ply`。

4. `src/gpu/05_generate_vectors_VR.py`
   - 读取分割掩码、3DGS 点云、原始图像 EXIF GPS。
   - 从 mask 提取 2D 轮廓。
   - 将像素坐标线性映射到估算出的世界坐标范围。
   - 计算高度、面积、楼层数、体积等属性。
   - 输出：
     - `output/vectors_vr/building_vectors.shp`
     - `output/vectors_vr/building_vectors.geojson`
     - `output/vectors_vr/vector_report.json`

主流程调度位置：

- `src/gpu/run_gpu_pipeline.sh:139`
- `src/gpu/run_gpu_pipeline.sh:141`

即 VR 模式下：

```bash
python 04_rec_building_segmentation_VR.py
python 05_generate_vectors_VR.py
```

---

## 3. 05_generate_vectors_VR.py 当前内部流程

### 3.1 加载三维点云

脚本从 `output/3dgs` 中查找第一个 `.ply` 文件：

- `src/gpu/05_generate_vectors_VR.py:430`

读取点云坐标：

- `src/gpu/05_generate_vectors_VR.py:53`

主要读取：

- `x`
- `y`
- `z`
- 可选颜色字段

### 3.2 估算场景地理边界

脚本从原图 EXIF 中读取 GPS：

- `src/gpu/05_generate_vectors_VR.py:109`

然后通过 `estimate_scene_bounds()` 估算场景范围：

- `src/gpu/05_generate_vectors_VR.py:177`

当前逻辑是：

1. 读取前 10 张图片 GPS。
2. 求平均经纬度作为中心点。
3. 假设场景半径为 500 米。
4. 构造 `bounds = [min_x, min_y, max_x, max_y]`。

关键代码：

- `scene_radius_m = 500`
- `src/gpu/05_generate_vectors_VR.py:207`

### 3.3 查找分割掩码

脚本同时读取两类 mask：

```python
mask_files = list(MASK_DIR.glob("*_mask.png")) + list(MASK_DIR.glob("*_combined_mask.png"))
```

位置：

- `src/gpu/05_generate_vectors_VR.py:454`

### 3.4 mask 转 polygon

当前函数：

- `mask_to_polygon_2d()`
- `src/gpu/05_generate_vectors_VR.py:234`

处理方式：

1. 以灰度图读取 mask。
2. 使用阈值 127 做二值化。
3. 用 `cv2.findContours()` 提取外轮廓。
4. 将轮廓转成 `shapely.Polygon`。
5. 按像素面积阈值过滤。

关键代码：

- `cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)`，`src/gpu/05_generate_vectors_VR.py:249`
- `cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`，`src/gpu/05_generate_vectors_VR.py:250`
- `poly.area > min_area`，`src/gpu/05_generate_vectors_VR.py:261`

### 3.5 像素坐标转世界坐标

当前函数：

- `transform_pixel_to_world()`
- `src/gpu/05_generate_vectors_VR.py:269`

变换逻辑：

```python
world_x = min_x + x * scale_x
world_y = max_y - y * scale_y
```

位置：

- `src/gpu/05_generate_vectors_VR.py:295`
- `src/gpu/05_generate_vectors_VR.py:296`

本质是把图像像素坐标线性拉伸到估算出的 `scene_bounds` 中。

### 3.6 计算三维属性

当前函数：

- `calculate_3d_attributes()`
- `src/gpu/05_generate_vectors_VR.py:302`

当前实现并没有按单个建筑实例筛选点云，而是直接取全场景点云的 z 范围：

- `z_values = xyz[:, 2]`，`src/gpu/05_generate_vectors_VR.py:349`
- `height_range = max_z - min_z`，`src/gpu/05_generate_vectors_VR.py:354`
- `attributes['height_m'] = height_range * 0.3`，`src/gpu/05_generate_vectors_VR.py:358`

因此当前高度不是实例级高度，而是全场景高度范围的粗略估计。

---

## 4. 问题分析：输出数量少于输入分割掩码

### 4.1 `combined_mask` 被错误地当成普通二值图处理

在 `04_rec_building_segmentation_VR.py` 中，`combined_mask` 是实例标签图：

```python
combined_mask[mask] = min(len(all_masks), 255)
```

位置：

- `src/gpu/04_rec_building_segmentation_VR.py:326`

这表示每个实例有不同的像素值，例如：

- 实例 1：像素值 1
- 实例 2：像素值 2
- 实例 3：像素值 3

但在 `05_generate_vectors_VR.py` 中，`combined_mask` 被统一二值化：

```python
_, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
```

位置：

- `src/gpu/05_generate_vectors_VR.py:249`

这会导致实例 id 被破坏。多个实例会被合并成同一个前景区域。相邻或粘连的建筑最终可能只输出一个 polygon。

### 4.2 阈值 127 会直接丢弃大量实例

`combined_mask` 的实例 id 是从 1 开始递增的。如果图中实例数量少于 128，那么大部分实例像素值都小于 127。

当前二值化条件是：

- 像素值 > 127 才会变成前景。
- 像素值 <= 127 会变成背景。

这意味着：

- 实例 id 1 到 127 会被直接丢弃。
- 只有 id 大于 127 的实例才可能被保留。

这是“输入掩码很多，但输出矢量很少”的一个非常关键的直接原因。

### 4.3 只提取外轮廓会合并复杂结构

当前使用：

```python
cv2.RETR_EXTERNAL
```

位置：

- `src/gpu/05_generate_vectors_VR.py:250`

这只保留最外层轮廓，不保留内部洞、内部边界和层级结构。对于接触、粘连或复杂建筑区域，多个局部结构会被合并为一个外轮廓。

### 4.4 像素面积阈值会过滤小目标

当前默认：

```python
min_area = 100
```

位置：

- `src/gpu/05_generate_vectors_VR.py:234`

并且只保留：

```python
poly.area > min_area
```

位置：

- `src/gpu/05_generate_vectors_VR.py:261`

这会过滤掉小建筑、边缘建筑和分割不完整的建筑。

### 4.5 `*_mask.png` 与 `*_combined_mask.png` 混合处理导致语义混乱

当前同时读取：

- 单实例二值 mask
- 多实例标签 mask

位置：

- `src/gpu/05_generate_vectors_VR.py:454`

但这两类 mask 的语义不同，不能用同一套二值化逻辑处理。当前混合处理会造成：

- 重复统计风险。
- 实例合并风险。
- 实例丢失风险。
- 输出数量难以解释。

---

## 5. 问题分析：输出矢量形状差、位置坐标不对

### 5.1 像素到世界坐标只是线性拉伸

当前坐标变换只做了简单比例映射：

```python
world_x = min_x + x * scale_x
world_y = max_y - y * scale_y
```

位置：

- `src/gpu/05_generate_vectors_VR.py:295`
- `src/gpu/05_generate_vectors_VR.py:296`

这不是摄影测量意义上的真实空间映射。它没有使用：

- 相机内参
- 相机外参
- COLMAP 稀疏重建
- 正射影像 geotransform
- DSM / DEM
- 点云表面投影

因此输出坐标只是“像素轮廓被拉伸到一个估算框中”，不是建筑的真实地理坐标。

### 5.2 `scene_bounds` 是粗略估算，不是可靠空间范围

`estimate_scene_bounds()` 通过 GPS 中心点和固定 500 米半径构造边界。

位置：

- `src/gpu/05_generate_vectors_VR.py:177`
- `src/gpu/05_generate_vectors_VR.py:207`

问题是：

- 真实场景可能不是 500 米半径。
- UAV 图像覆盖范围可能不规则。
- GPS 中心点并不代表每张图像的像素空间范围。
- 图像像素坐标和场景 bbox 之间不存在简单线性对应关系。

因此位置、尺度、面积都会明显失真。

### 5.3 无 GPS 时仍输出 EPSG:4326，是伪坐标

无 GPS 时当前返回：

```python
bounds = [-100, -100, 100, 100]
crs = 'EPSG:4326'
```

位置：

- `src/gpu/05_generate_vectors_VR.py:225`
- `src/gpu/05_generate_vectors_VR.py:229`

这会把局部构造坐标伪装成 WGS84 经纬度，容易误导后续 GIS 使用。

### 5.4 所有 mask 共用第一张图像尺寸，存在错位风险

当前参考图像尺寸来自第一张图：

- `src/gpu/05_generate_vectors_VR.py:462`

然后所有 mask 都使用同一组 `image_width / image_height` 进行坐标变换。

如果不同图像存在：

- 尺寸不同
- 分割前 resize
- crop
- mask 与参考图不是同一张

则坐标会进一步错位。

### 5.5 轮廓提取本身损伤形状

当前使用：

```python
cv2.CHAIN_APPROX_SIMPLE
cv2.RETR_EXTERNAL
```

位置：

- `src/gpu/05_generate_vectors_VR.py:250`

会造成：

- 边界简化。
- 内部洞消失。
- 相邻实例粘连。
- 复杂建筑形状被粗化。

---

## 6. 其他隐藏问题：三维属性不可信

当前高度计算没有按建筑实例筛选点云，而是使用全场景 z 范围：

- `src/gpu/05_generate_vectors_VR.py:349`
- `src/gpu/05_generate_vectors_VR.py:358`

后果：

- 每栋建筑高度可能几乎相同。
- 楼层数不可信。
- 体积不可信。
- 属性与具体建筑实例没有严格对应关系。

当前面积计算也比较粗糙：

```python
attributes['area_m2'] = polygon.area * 111000 * 111000
```

位置：

- `src/gpu/05_generate_vectors_VR.py:362`

该计算默认 polygon 坐标是经纬度，并用固定换算系数转平方米。但如果坐标本身是伪经纬度或局部坐标，则面积没有实际意义。

---

## 7. 核心结论

当前 `05_generate_vectors_VR.py` 的问题不是单个参数错误，而是整体设计路径存在问题：

1. `combined_mask` 是实例标签图，但当前被当成普通二值图处理，导致实例丢失、合并和数量减少。
2. 像素坐标到世界坐标只是线性拉伸到粗略估算的 GPS bbox，并不是真实地理配准，所以位置和尺度不可信。
3. 轮廓提取只取外轮廓，且使用简化链码，会导致形状退化。
4. 三维属性使用全场景点云 z 范围估算，不是实例级计算。

---

## 8. 可落地的重构方案

本章给出一个可以实际实施的重构方案。建议分阶段推进，先修复实例数量和形状，再修复坐标和三维属性。

---

## 9. 重构目标

重构后的矢量生成模块应满足：

1. 每个分割实例尽量对应一个矢量要素。
2. 不再将实例标签图错误二值化。
3. 输出几何应支持 `Polygon` 和 `MultiPolygon`。
4. 坐标来源必须明确，不能伪造 `EPSG:4326`。
5. 高度、面积、体积应尽量按建筑实例计算。
6. 输出报告应能解释输入实例数、过滤数、成功输出数之间的关系。

---

## 10. 阶段 A：先修复实例解析和局部矢量质量

这是优先级最高、最容易落地的阶段。

### 10.1 只使用 `*_combined_mask.png` 作为主输入

建议主流程改为只读取：

```python
combined_mask_files = list(MASK_DIR.glob("*_combined_mask.png"))
```

`*_mask.png` 保留为调试文件，不再作为主矢量化输入。

原因：

- `combined_mask` 含有实例 id。
- 一张图内所有建筑实例都在同一个标签图中。
- 可以避免单实例 mask 与 combined mask 重复处理。

### 10.2 按实例 id 提取 mask，不再统一二值化

新逻辑：

```python
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
instance_ids = [v for v in np.unique(mask) if v != 0]

for instance_id in instance_ids:
    instance_mask = (mask == instance_id).astype(np.uint8) * 255
    polygons = instance_mask_to_polygons(instance_mask)
```

这样可以保证：

- 实例 id 不丢失。
- 相邻建筑不会因为二值化被合并。
- 输出数量更接近分割实例数量。

### 10.3 修复二值化阈值问题

如果仍需处理二值 mask，应该使用：

```python
binary = (mask > 0).astype(np.uint8) * 255
```

而不是：

```python
cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
```

尤其是 `combined_mask` 中实例 id 通常从 1 开始，阈值 127 会直接丢弃 id 1 到 127 的实例。

### 10.4 支持 Polygon / MultiPolygon 和 holes

建议将轮廓提取从：

```python
cv2.RETR_EXTERNAL
```

升级为可保留层级关系的方式，例如：

```python
cv2.RETR_CCOMP
```

或：

```python
cv2.RETR_TREE
```

处理原则：

- 外环生成 polygon exterior。
- 内环生成 polygon holes。
- 一个实例有多个不相连区域时生成 `MultiPolygon`。

### 10.5 面积过滤改为实例级可配置过滤

建议用实例像素数过滤，而不是只在 polygon 生成后用 `poly.area > 100`。

例如：

```python
MIN_INSTANCE_PIXELS = int(os.environ.get("MIN_INSTANCE_PIXELS", "20"))

pixel_count = int((instance_mask > 0).sum())
if pixel_count < MIN_INSTANCE_PIXELS:
    skip
```

同时在报告中记录：

- `instance_total`
- `instance_filtered_small`
- `instance_exported`

### 10.6 阶段 A 输出局部坐标，不伪造地理坐标

阶段 A 不建议继续输出伪 `EPSG:4326`。

建议输出：

- `building_vectors_local.geojson`
- `building_vectors_local.shp`

坐标可以暂时使用图像像素坐标或归一化局部坐标，并明确标记：

```json
{
  "coord_mode": "pixel_or_local",
  "crs": null,
  "coord_source": "segmentation_mask"
}
```

这样至少可以先保证：

- 实例数量正确。
- 轮廓形状正确。
- 相对位置可检查。
- 不会用假经纬度误导下游。

---

## 11. 阶段 B：引入真实空间配准

阶段 B 的目标是替换当前不可靠的 `estimate_scene_bounds()`。

### 11.1 首选方案：基于正射影像 / DOM 的 geotransform

如果流程中能生成或接入正射影像，推荐使用：

- 正射影像像素坐标
- geotransform
- CRS

直接将 mask polygon 从像素坐标转换到真实地理坐标。

优点：

- GIS 语义清晰。
- 坐标准确性最好控制。
- 实现复杂度低于自行做多视图反投影。

### 11.2 备选方案：基于 COLMAP 相机模型反投影

如果没有正射影像，只能从原始 UAV 图像出发，则需要：

1. 读取 COLMAP 相机内参。
2. 读取每张图像的相机外参。
3. 将 mask 边界点从像素坐标反投影到三维表面或建筑底面。
4. 在重建局部坐标系中生成 footprint。
5. 如果有 GPS / GCP / similarity transform，再将局部坐标转到真实 CRS。

这条路径更复杂，但比当前固定 500m bbox 线性拉伸更合理。

### 11.3 废弃固定 500m 半径估算

建议删除或降级 `estimate_scene_bounds()` 的当前逻辑。

如果暂时保留，只能作为 debug fallback，并在输出中明确标记：

```json
{
  "coord_mode": "rough_gps_estimation",
  "warning": "Coordinates are approximate and should not be used as georeferenced output."
}
```

不能再默认把该结果当成可靠 `EPSG:4326`。

---

## 12. 阶段 C：实例级三维属性重构

### 12.1 按实例筛选点云

新的三维属性计算应改为：

1. 对每个建筑实例获取 footprint。
2. 将点云点投影到同一平面或同一坐标系。
3. 筛选落入该 footprint 的点。
4. 使用这些点计算实例级高度。

伪代码：

```python
points = select_points_inside_instance(instance_polygon, point_cloud)
if len(points) >= MIN_POINTS:
    ground_z = np.percentile(points[:, 2], 5)
    roof_z = np.percentile(points[:, 2], 95)
    height_m = roof_z - ground_z
else:
    height_m = None
```

### 12.2 使用稳健分位数，不使用全局 min/max

推荐：

- `ground_z = 5% 分位数`
- `roof_z = 95% 分位数`

避免离群点造成高度异常。

### 12.3 面积必须在米制坐标中计算

如果输出是地理经纬度，应先投影到米制坐标系再算面积。

如果输出是局部重建坐标，应明确单位和尺度来源。

不要继续使用：

```python
polygon.area * 111000 * 111000
```

作为默认面积算法。

---

## 13. 推荐代码结构

建议将当前单脚本逻辑拆成几类函数，先不一定拆文件，但职责应分清。

### 13.1 实例读取与解析

建议函数：

```python
def load_combined_mask_instances(mask_path: Path) -> List[InstanceMask]:
    ...
```

输出字段：

- `image_name`
- `source_file`
- `instance_id`
- `pixel_count`
- `binary_mask`

### 13.2 实例 mask 转 geometry

建议函数：

```python
def instance_mask_to_geometry(instance_mask: np.ndarray) -> Polygon | MultiPolygon | None:
    ...
```

职责：

- 轮廓提取。
- holes 处理。
- multipart 处理。
- `make_valid()` 修复。

### 13.3 坐标转换

建议函数：

```python
def transform_geometry_to_local(geometry, image_width, image_height):
    ...

def transform_geometry_to_geo(geometry, georef):
    ...
```

职责：

- 明确区分局部坐标和真实地理坐标。
- 避免隐藏式伪地理转换。

### 13.4 实例级三维属性

建议函数：

```python
def calculate_instance_3d_attributes(geometry, point_cloud, transform_context):
    ...
```

输出字段：

- `height_m`
- `area_m2`
- `floors`
- `volume_m3`
- `height_source`
- `point_count`

### 13.5 报告生成

建议函数：

```python
def write_vector_report(stats, output_path):
    ...
```

报告中必须包含：

- 输入 mask 文件数
- 输入实例数
- 过滤实例数
- 成功输出实例数
- 坐标模式
- 高度计算模式
- 失败原因统计

---

## 14. 推荐输出内容说明

本章描述重构后输出文件中应包含的内容，建议作为 `vector_report.json` 和矢量属性字段的一部分。

### 14.1 输出文件建议

建议输出以下文件：

1. `building_vectors_local.geojson`
   - 局部坐标或像素坐标矢量。
   - 用于检查实例数量、轮廓形状和相对位置。

2. `building_vectors_geo.geojson`
   - 只有在真实地理配准成功后才输出。
   - 必须带真实 CRS。

3. `building_vectors.shp`
   - 可选，作为 GIS 兼容格式输出。

4. `vector_report.json`
   - 记录输入、输出、过滤、坐标来源和质量统计。

### 14.2 每个矢量要素建议字段

建议每个建筑要素包含：

- `id`
- `image_name`
- `source_file`
- `instance_id`
- `pixel_count`
- `pixel_area`
- `geom_type`
- `is_valid_geom`
- `height_m`
- `height_source`
- `area_m2`
- `floors`
- `volume_m3`
- `point_count`
- `coord_mode`
- `coord_source`

### 14.3 vector_report.json 建议字段

建议结构如下：

```json
{
  "mask_file_count": 0,
  "image_count": 0,
  "instance_total": 0,
  "instance_filtered_small": 0,
  "instance_invalid_geom": 0,
  "instance_exported": 0,
  "coord_mode": "local",
  "coord_source": "segmentation_mask",
  "crs": null,
  "height_mode": "instance_points",
  "height_source": "3dgs_point_cloud",
  "outputs": {
    "local_geojson": "building_vectors_local.geojson",
    "geo_geojson": null,
    "shapefile": null
  }
}
```

### 14.4 坐标来源必须显式说明

输出中必须明确：

- `coord_mode = pixel`：像素坐标。
- `coord_mode = local`：重建局部坐标。
- `coord_mode = geo`：真实地理坐标。
- `coord_mode = rough_gps_estimation`：粗略 GPS 估算坐标。

如果是 `rough_gps_estimation`，必须在报告中写入 warning，避免后续误用。

### 14.5 高度来源必须显式说明

输出中必须明确：

- `height_source = global_z_range`：全局粗估，不可信。
- `height_source = instance_points`：按实例点云计算。
- `height_source = dsm`：基于 DSM / 高程模型。
- `height_source = none`：未计算。

---

## 15. 直接实施顺序

建议按以下顺序改造：

### 第一步：修复 combined mask 实例解析

改动内容：

- 只读取 `*_combined_mask.png`。
- 按 `instance_id` 提取实例。
- 去掉 `threshold(..., 127, ...)`。
- 使用 `mask > 0` 或 `mask == instance_id`。

预期效果：

- 输出数量显著接近输入实例数。
- 解决大部分实例丢失问题。

### 第二步：重构轮廓提取

改动内容：

- 不再只使用 `RETR_EXTERNAL`。
- 支持 holes。
- 支持 `MultiPolygon`。
- 降低或配置化小目标过滤阈值。

预期效果：

- 矢量形状更接近原始分割结果。
- 减少错误合并。

### 第三步：停止输出伪经纬度

改动内容：

- 移除默认 `EPSG:4326` fallback。
- 无可靠地理配准时输出 local/pixel 坐标。
- 在 report 中明确坐标来源。

预期效果：

- 避免错误坐标误导后续 GIS 应用。

### 第四步：接入真实地理配准

优先路线：

- 正射影像 geotransform。

备选路线：

- COLMAP 相机模型反投影 + GCP/GPS 配准。

预期效果：

- 真正解决位置坐标不准问题。

### 第五步：实例级三维属性

改动内容：

- 按实例筛选点云。
- 使用 z 分位数计算高度。
- 在米制坐标中计算面积。

预期效果：

- 高度、面积、体积变为实例级可信属性。

---

## 16. 最终建议

短期内，不建议继续在当前实现上微调参数。最优先应修复以下两个结构性问题：

1. `combined_mask` 必须按实例 id 解析，不能二值化。
2. 没有可靠地理配准时，不能输出伪 `EPSG:4326`。

推荐最小可落地改造为：

- 第一版先输出 `building_vectors_local.geojson`，保证实例数量和形状正确。
- 第二版再接入正射影像或 COLMAP 投影，输出真实地理坐标。
- 第三版再做实例级点云高度、面积、体积计算。

这样可以把问题拆开验证，避免把“分割实例问题、轮廓问题、坐标问题、三维属性问题”混在一个脚本里同时调试

# 建议方案i
有，但要分开看：

  你现在描述的这段链路其实是两个问题：

  1. 检测框 → 实例分割掩码
  2. 实例分割掩码 → 建筑矢量 footprint

  第 1 段有比较成熟的开源方案。
  第 2 段如果要求真实地理坐标、建筑 footprint 质量高，成熟方案更多集中在遥感 / 正射影像体系，不太是“原始多视角 UAV 图像 + 随便拉伸到
  GPS bbox”这种做法。

  ---
  1. 对于“YOLO 检测框 → SAM 分割掩码”，有成熟方案

  这条路线本身是成熟的，行业里常见做法就是：

  - 目标检测器产生 box
  - SAM / SAM2 用 box prompt 做实例分割
  - 输出每个实例 mask
  - 可选生成 instance label map / combined mask

  这部分你的方向是对的：

  - SAM提示: YOLO检测框 → 正确
  - 分割目标: 楼宇实例 → 正确

  成熟开源组合

  常见成熟组合是：

  - Ultralytics YOLO + SAM/SAM2
  - GroundingDINO + SAM
  - MMDetection / MMSegmentation / MMRotate + SAM 类后处理
  - 遥感方向会有：
    - OpenMMLab 生态
    - Detectron2 + SAM
    - 一些 building footprint extraction repo

  你现在这段的成熟度判断

  如果只看 04_rec_building_segmentation_VR.py 这一步：

  - 用 YOLO 框提示 SAM 做建筑实例分割：成熟
  - 输出每个检测框一个 mask：成熟
  - 输出 combined mask 作为实例标签图：也合理

  所以分割这一步不是主要问题。

  ---
  2. 真正不成熟的是“mask 直接变真实矢量”的当前实现

  你现在的问题不在“YOLO + SAM”这段，而在 05_generate_vectors_VR.py 这段。

  当前做法：

  - 从 mask 提轮廓
  - 用图像尺寸做线性缩放
  - 用 EXIF GPS 中心点 + 固定 500m 半径构造 bbox
  - 把像素轮廓硬拉到这个 bbox 里
  - 输出成 EPSG:4326

  这部分不是成熟开源方案的典型路径，更像是一个临时拼接方案。

  为什么说它不成熟

  成熟方案一般不会这样做：

  - 不会把 instance label mask 先用固定阈值二值化
  - 不会用 固定 500m 半径 来代表真实场景范围
  - 不会在没有可靠 georeference 的情况下直接输出 EPSG:4326
  - 不会用 全局点云 z 范围 当每个建筑的高度

  所以如果你问“有没有成熟开源解决方案”，答案是：

  - 检测+分割：有
  - 你现在这种矢量化与地理坐标恢复方式：没有，不算成熟方案

  ---
  3. 成熟开源方案通常分哪几类

  方案 A：正射影像 / 遥感正射图 上做建筑 footprint

  这是最成熟的一类。

  典型流程：

  - 输入是正射影像（DOM / orthomosaic）
  - 做建筑分割或实例分割
  - mask / probability map 转 polygon
  - 直接基于正射影像 geotransform 输出地理矢量

  这类方案成熟的原因是：

  - 图像本身已经是地理配准的
  - 像素到地理坐标有明确映射
  - 输出 footprint 天然适合 GIS

  如果你的 UAV 流程能先生成正射影像，这是最成熟路线。

  ---
  方案 B：直接做建筑 footprint 提取模型

  也有很多成熟开源工作直接输出 footprint，而不是先 YOLO 再 SAM。

  比如常见方向：

  - building footprint segmentation
  - instance segmentation for buildings
  - polygon extraction / polygonization
  - 遥感建筑提取模型

  这类方法通常是：

  - 输入影像
  - 输出建筑分割图或实例图
  - 再用 polygonize / contour / vectorization 生成 footprint

  优点：
  - 比“检测框 + SAM + 再修 geometry”更直接

  缺点：
  - 需要更贴合你数据域的训练
  - 对原始斜视 UAV 多视角图像不一定比现有方案更稳

  ---
  方案 C：摄影测量 / SfM / MVS / 点云体系中恢复建筑 footprint

  这是更接近你当前 3DGS / COLMAP 链路的路线。

  成熟做法一般是：

  - 先有 COLMAP / MVS / mesh / DSM / orthomosaic
  - 在正射或 DSM 上做建筑提取
  - 或基于点云/mesh 做建筑分割后投影成 footprint

  这一类也成熟，但重点是依赖真实几何产品：
  - orthomosaic
  - DSM
  - mesh
  - registered point cloud

  而不是直接从原始视角 mask 硬映射。

  ---
  4. 结合你当前链路，最成熟的落地方向

  如果你问“我现在最应该借鉴哪类成熟开源方案”，我建议是：

  优先级 1：正射影像方案

  改成：

  1. UAV 图像 → COLMAP / MVS / 正射影像 / DSM
  2. 在正射影像上做建筑分割
  3. 分割结果直接 polygonize
  4. 输出真实 georeferenced footprint

  这是最成熟、最工程化、最稳定的路线。

  适合原因：
  - footprint 的定义本来就是地面投影边界
  - 正射影像最适合做 footprint
  - GIS 输出自然正确

  ---
  优先级 2：保留 YOLO + SAM，但只把它当“实例分割前端”

  如果短期不改整个流程，可以保留：

  - YOLO 检测
  - SAM 分割

  但要把它只看成生成实例 mask 的手段，而不是直接地理矢量化的依据。

  然后改成：

  - combined_mask 按 instance id 解析
  - 先输出 local/pixel polygon
  - 等拿到正射/可靠配准后再转 geo polygon

  这条路是你现有工程最容易落地的演进方式。

  ---
  优先级 3：用点云 / mesh / DSM 做 footprint

  如果你已经有：
  - 可靠 mesh
  - DSM
  - 或带坐标的点云

  那也可以走：

  - 先做建筑区域识别
  - 再用高度/几何约束提 footprint
  - 再输出 geo vector

  但这比“正射影像上做 footprint”实现复杂。

  ---
  5. 直接回答你的问题

  有没有成熟的开源解决方案？

  有，但成熟的是分段方案，不是你当前 05 这套实现。

  成熟的部分

  - YOLO 检测框提示 SAM / SAM2 做实例分割：成熟
  - 每个检测框输出一个 mask：成熟
  - 合并成 instance label map：合理且常见

  不成熟的部分

  - 把 combined_mask 直接阈值化后提矢量：不成熟
  - 用 EXIF GPS 中心 + 固定 500m 半径做坐标映射：不成熟
  - 无可靠配准仍输出 EPSG:4326：不成熟
  - 用全局 z 范围估每栋建筑高度：不成熟

  ---
  6. 我的建议

  如果你想要“成熟开源方案”的工程效果，建议选下面两条之一：

  路线 1：最推荐

  UAV → 正射影像/DSM → 建筑分割 → polygonize → GIS 输出

  这是最接近成熟遥感生产链的方案。

  路线 2：对你现有代码改动最小

  保留 YOLO + SAM，只重构 05
  - combined_mask 按实例解析
  - 先只输出 local polygon
  - 暂不输出伪地理坐标
  - 后续接 orthomosaic / COLMAP georef 再输出 geo footprint

  这是最现实的重构路径。

  ---
  7. 一句话结论

  有成熟开源方案，但成熟的是“检测/分割”本身，以及“基于正射影像或可靠几何产品生成 footprint”的路线；你当前 05_generate_vectors_VR.py
  这种从原始 mask 直接线性拉伸到 GPS bbox 的矢量化方式，不属于成熟方案。

  如果你愿意，我下一步可以继续帮你做两件事之一：

  1. 列出几类具体可参考的开源项目方向
  2. 按你当前仓库，设计一个“最小改造版成熟路径”

