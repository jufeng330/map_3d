# 无人机与飞行任务对象 - 产品与技术方案

基于 `cesium_feature_simple.md` 中定义的 **2.4 无人机 / 飞行任务对象** 特性，以下是详细的产品方案与基于 Cesium 的技术实现方案。

## 业务对象概览
- **无人机**：三维场景中的动态实体（GLTF/GLB模型），包含位置和姿态（Pitch, Roll, Yaw）。
- **航线**：计划的飞行路径（线数据）。
- **轨迹点**：实际飞行的历史位置点（点集或线数据）。
- **任务航点**：飞行任务中的关键节点（起飞、降落、拍照、悬停等）。
- **飞行阶段**：起飞、爬升、平飞巡航、任务执行、返航、降落等生命周期。

---

## 1. 飞行轨迹可视化

### 产品方案
- **视觉表达**：
  - **计划航线**：使用虚线展示，颜色为浅色（如浅蓝色），表示预期路径。
  - **实际轨迹**：使用实线展示，颜色为醒目色（如绿色/黄色），并可根据高度或速度进行颜色映射（Gradient）。
  - **关键点标记**：在起飞、降落、拍照点等位置显示定制化图标（Icon），点击图标可展示该航点详情（如预定高度、动作指令）。
- **交互**：支持通过图层树一键开关航线、轨迹和关键点。

### 技术方案
- **数据结构**：解析飞行日志（如 GeoJSON, KML, 或自定义 JSON），提取经纬高及时间戳。
- **航线渲染**：使用 `Cesium.Entity` 结合 `PolylineGraphics`。计划航线使用 `PolylineDashMaterialProperty`。
- **轨迹线渲染**：若点位较多，为保障性能推荐使用 `Cesium.Primitive` 结合 `PolylineGeometry` 和 `PolylineColorAppearance`，实现基于属性（如速度）的顶点颜色插值。
- **关键点渲染**：使用 `Cesium.BillboardCollection` 批量渲染关键点图标，提升大批量标绘性能。通过 `ScreenSpaceEventHandler` 监听点击事件（`LEFT_CLICK`），拾取点位并触发UI气泡。

---

## 2. 飞行状态联动

### 产品方案
- **HUD面板/仪表盘**：在屏幕边缘（如左下角或右上角）悬浮显示当前无人机的实时状态：
  - 飞行速度 (m/s)
  - 相对高度 / 绝对海拔 (m)
  - 姿态角（俯仰角 Pitch、横滚角 Roll、偏航角 Yaw）
- **时间轴与阶段联动**：底部提供时间轴，时间轴上使用不同颜色的分段或标记来标识飞行阶段（如：0-2分钟为爬升段，2-10分钟为采集段）。播放时，当前所处阶段在面板上高亮显示。

### 技术方案
- **状态插值与同步**：
  - 将飞行轨迹的时间序列加载到 `Cesium.SampledPositionProperty`（位置）和 `Cesium.SampledProperty(Number)`（标量如速度、高度）。
  - 使用 `Cesium.VelocityOrientationProperty` 自动根据轨迹计算偏航姿态，或直接加载自带姿态数据的 `SampledProperty(Quaternion)`。
- **UI 联动更新**：
  - 注册 `viewer.clock.onTick` 事件，在每一帧获取 `viewer.clock.currentTime`。
  - 通过 `property.getValue(currentTime)` 获取插值后的当前位置、姿态和属性。
  - 将这些数据通过状态管理（如 Redux/Vuex）或直接传递给前端 UI 组件（React/Vue）进行高频更新。

---

## 3. 无人机视角模拟

### 产品方案
- **视角切换菜单**：提供快捷键或 UI 按钮切换三种视角：
  1. **全局自由视角（Free View）**：用户自由控制相机，俯瞰整个任务区。
  2. **第三人称跟随视角（Follow View）**：相机锁定并跟随无人机，保持一定距离和角度（例如从侧后方俯视）。
  3. **第一人称视角（FPV - First Person View）**：相机视点完全绑定在无人机云台上，模拟无人机自身的摄像头视角，体验“跟飞”或“漫游”。

### 技术方案
- **无人机模型加载**：使用 `viewer.entities.add({ model: { uri: 'drone.glb' }})` 加载高精无人机模型。
- **跟随视角实现**：直接设置 `viewer.trackedEntity = droneEntity;`，Cesium 会自动调整相机跟随实体。可以通过调整相机的 `lookAt` 或实体的 `viewFrom` 属性改变跟随的相对距离和角度。
- **第一人称视角实现**：
  - 取消 `trackedEntity`。
  - 在 `onTick` 事件中，强制将 `viewer.camera.position` 设置为无人机的当前位置（可根据云台偏移量微调）。
  - 将 `viewer.camera.orientation` 设置为无人机的当前姿态（转换为相机的 direction, up, right 向量）。

---

## 4. 相机视锥显示

### 产品方案
- **视锥体表达**：以无人机为顶点，向下投射一个半透明的四棱锥/圆锥形体，代表当前相机的拍摄范围。
- **地面投影（Footprint）**：视锥与地面（地形/模型）交汇的区域形成高亮的投影面，直观展示“这一刻拍到了哪片地物”。
- **随动更新**：视锥和地面投影必须随着无人机的移动和云台俯仰（Pitch/Yaw）实时更新。

### 技术方案
- **视锥体渲染**：
  - 方案A（简单形体）：使用 `Cesium.Entity` 加 `CylinderGraphics` 或自定义的 `PolylineVolumeGraphics`，顶点为无人机，底面根据相机FOV和射程计算。
  - 方案B（专业雷达/视锥插件）：引入开源的 `cesium-sensor-volumes` 插件，使用 `Cesium.RectangularSensorGraphics`，能完美呈现带扫描效果的视锥。
- **地面覆盖范围投影**：
  - **基于射线求交**：在 `onTick` 中，根据当前无人机位置、姿态和相机 FOV，发射4条边角射线（Ray），使用 `viewer.scene.pickFromRay` 计算与地形或 3DTiles 的交点。将这4个交点构建成 `Cesium.PolygonGeometry` 或 GeoJSON 面实时更新。
  - **PostProcess 投影**：如果要求极高性能，可考虑编写自定义 PostProcess 后处理 Shader 或 ShadowMap 变体，将视锥作为光源将覆盖区域高亮“打光”。

---

## 5. 飞行任务回放

### 产品方案
- **回放控制面板**：类似视频播放器，提供：播放/暂停、停止、快退、快进（1x, 2x, 4x, 8x）。
- **进度拖动**：底部时间进度条，支持用户随意拖动进度条跳转到历史任意时刻。
- **全局同步**：一旦拖动或播放，无人机模型位置、姿态、HUD状态面板、视锥、当前航点高亮状态均须保持绝对同步。

### 技术方案
- **时钟接管**：充分利用 `Cesium.Clock` 对象。
  - `viewer.clock.startTime` = 任务开始时间
  - `viewer.clock.stopTime` = 任务结束时间
  - `viewer.clock.currentTime` = 当前播放时间
  - `viewer.clock.multiplier` = 播放速度（正数快进，负数倒退）
  - `viewer.clock.shouldAnimate` = 控制播放/暂停
- **前端时间轴组件集成**：
  - 禁用 Cesium 自带的 timeline（样式不易定制），使用前端组件库（如 Ant Design 的 Slider 或基于 D3.js 自定义时间轴）。
  - 将 Slider 的 value 映射为时间戳。当拖动 Slider 时，更新 `viewer.clock.currentTime`；当播放时，在 `onTick` 中将 `viewer.clock.currentTime` 反向同步回 Slider。
- **生命周期控制**：利用 `Cesium.ClockRange.LOOP` (循环) 或 `CLAMPED` (播放到结尾停止) 控制回放结束行为。
