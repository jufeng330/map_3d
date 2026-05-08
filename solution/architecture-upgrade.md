# map_3d 架构级升级技术方案（1~3个月）

## 1. 背景与目标

当前流程以“点标签 + 启发式规则 + 后处理”为主，存在以下瓶颈：
- 对 KNN 传播依赖高，实例边界易扩散，细节保真不足。
- 分组、网格、语义、质量评估之间耦合弱，难以形成闭环优化。
- 缺少稳定的版本化评测基准，改动收益不可量化。
- 当前方案对建筑物切分效果不稳定，对小目标（车、人等）场景效果较差。
- 直接基于 3D Gaussian 做实例切分，工程成熟度和可复用开源生态都偏弱。

本次架构升级目标：
1. 给出两条可执行升级路线，而不是只押注单一路线。
2. 方案一：从“点标签管线”升级为“实例场优化”（Instance Field Optimization, IFO）。
3. 方案二：引入成熟开源 3D 分割 / 几何分割方案，提升建筑和小目标场景可用性。
4. 建立版本化评测基准集，支持持续回归。
5. 保留与当前 Step7~11 的可对接能力，避免推倒重来。

---

## 2. 目标指标（验收口径）

### 2.1 质量指标
- 形状保真：
  - 2D轮廓 IoU（投影后）提升 >= 20%
  - 3D Chamfer Distance 下降 >= 25%
- 分组稳定性：
  - `knn_propagated_count / assigned_after_knn` 下降 >= 40%
  - 跨运行实例数波动（同数据、不同随机种）<= 10%
- 语义一致性：
  - 类别一致率提升 >= 15%
- 业务质量：
  - `high_quality_count / object_count` 提升到 >= 0.3
- 场景适配性：
  - 建筑场景的对象召回率显著提升
  - 小目标（车、人）实例可分离率显著提升

### 2.2 工程指标
- 单场景时长增加不超过 1.8x（基线为当前 Step6~11）。
- 模块可插拔：可在 `legacy`、`ifo`、`open3d_stack` 等模式之间切换。
- 新路线至少可复用当前 Step7~11，或只需轻量适配即可接入。

---

## 3. 两种升级路线对比与总体架构

本次升级不再只保留单方案，而是并行评估两条路线：

### 3.1 方案一：3DGS-native 实例场优化（IFO）

核心思想：
- 保留当前 3DGS 为中心的数据表达。
- 在当前 Step6 的基础上，从“硬标签 + 启发式传播”升级到“软归属概率 + EM + 图优化 + 可微一致性约束”。
- 目标是把当前 `gaussian grouping` 变成统一的实例优化引擎。

新增三层核心能力：

1. **实例场优化层（IFO Core）**
- 输入：高斯点、相机位姿、2D mask/检测、初始实例候选
- 输出：实例参数、点归属概率、实例语义、实例几何
- 方法：EM + 图优化联合

2. **可微一致性层（Differentiable Consistency）**
- 将 3D 实例重投影到多视图，计算 mask/轮廓损失与深度一致性损失。
- 优化目标直接作用于实例参数与点归属。

3. **评测基准层（Benchmark & Regression）**
- 固定数据集、固定指标、固定版本快照。
- 每次改动自动产出对比报告（与上一基线版本比较）。

### 3.2 方案二：成熟开源 3D 分割 / 几何分割路线

核心思想：
- 不把“3D Gaussian 原生实例切分”作为唯一主路线。
- 先把 3DGS 输出转换为更成熟生态可消费的表示，如标准点云、实例点集、mesh。
- 再接入成熟开源方案完成实例切分。

建议拆成两条子路线：

1. **建筑物主路线：几何分割优先**
- 适用：建筑、屋顶、厂房、农业设施、规则结构物
- 核心工具：Open3D / PCL / CGAL
- 核心方法：地面分离、平面分割、区域生长、法向量聚类、连通域合并

2. **小目标主路线：3D 实例分割优先**
- 适用：车、人、设备、密集小目标
- 核心候选：Open3DIS、Mask3D、SoftGroup
- 核心方法：多视角 2D mask 融合到 3D，或在标准点云上做 3D 实例分割

### 3.3 两种方案的优劣势对比

#### 方案一（IFO）的优势
- 最大化复用当前 3DGS 管线与已有资产。
- 更容易与现有 Step6~11 无缝衔接。
- 长期看有机会形成 3DGS-native 的差异化能力。
- 统一在单一实例对象模型下，后续 mesh、footprint、quality 可自然消费。

#### 方案一（IFO）的劣势
- 算法和工程都需要较强自研投入。
- 可微渲染、软归属、EM/图优化调参复杂，落地周期长。
- 对建筑物和小目标问题不一定“一招见效”，仍受 2D 检测 / mask 质量制约。
- 开源可直接复用的成熟实现较少，风险更高。

#### 方案二（成熟开源路线）的优势
- 可直接借助成熟开源生态，起步更快。
- 对建筑、小目标这两类当前痛点更对症。
- 点云 / mesh / 多视角实例分割领域已有较成熟经验和可参考实现。
- 工程验证更快，短期更容易获得可见收益。

#### 方案二（成熟开源路线）的劣势
- 需要把 3DGS 结果转换为标准点云 / mesh 表示，存在额外适配成本。
- 与当前 Step6 的直接兼容性较弱，可能需要重做 Step3~6 的主链。
- 多套方案组合后，整体系统复杂度可能上升。
- 不能直接体现 3DGS-native 的技术壁垒，更偏工程整合。

### 3.4 推荐决策

#### 短期（优先出效果）
优先落地方案二。
- 建筑切分优先采用几何分割路线。
- 小目标优先采用成熟 3D 实例分割路线。
- 尽快构建一条“效果可用”的替代链路，缓解当前 Step6 的效果瓶颈。

#### 中期（形成自有能力）
继续推进方案一。
- 把 IFO 作为 3DGS-native 的长期增强路线。
- 用 benchmark 结果决定是否逐步替换方案二中的部分模块。

#### 最现实的实施策略
采用“双轨制”：
- 方案二负责短期产出可用效果。
- 方案一负责中长期能力建设。

---

## 4. 关键数据模型

无论采用方案一还是方案二，建议统一实例对象模型（JSON Schema），让 Step7~11 只依赖统一对象结构，而不依赖上游具体分割方式。

```json
{
  "instance_id": "obj-000123",
  "class_probs": {"car": 0.72, "truck": 0.21},
  "point_membership": "sparse probs / top-k ids",
  "geometry": {
    "gaussian_subset": "path",
    "point_cloud": "path",
    "mesh": "path",
    "footprint": "path"
  },
  "source": {
    "pipeline_mode": "ifo | open3d_stack | open3dis | mask3d",
    "upstream_inputs": ["2d_mask", "colmap_pose", "3dgs_point_cloud"]
  },
  "optimization": {
    "energy": 12.31,
    "reproj_iou": 0.68,
    "silhouette_loss": 0.23,
    "depth_consistency": 0.11
  },
  "quality": {
    "overall_score": 0.74,
    "issues": []
  }
}
```

说明：
- 点归属由“硬标签”升级为“软概率”或“候选归属”。
- 对方案二，允许 `point_membership` 只保留实例点索引集合，而不是高斯概率。
- 所有下游模块（mesh、footprint、quality）只消费统一实例对象。

---

## 5. 方案一：实例场优化（EM + 图优化）

### 5.1 初始化
- 基于当前 Step6 输出得到初始实例集合。
- 每个点仅保留 top-k 实例候选概率（稀疏化内存）。

### 5.2 E-Step（点归属更新）
- 依据以下分数更新点对实例的后验概率：
  - 投影命中分（mask 支持）
  - 可见性一致分（遮挡冲突惩罚）
  - 语义一致分（实例类别概率先验）
  - 空间连续分（局部图拉普拉斯项）

### 5.3 M-Step（实例参数更新）
- 更新实例中心、尺度、局部几何包络、类别分布。
- 使用图优化对实例合并/拆分决策：
  - 合并条件：几何接近 + 语义一致 + 多视一致
  - 拆分条件：轮廓多峰 + 语义冲突 + 深度不一致

### 5.4 终止条件
- 总能量下降 < epsilon 或达到 max_iters。
- 产出最终点归属、实例语义与几何。

---

## 6. 方案一增强：可微渲染一致性损失

### 6.1 损失项设计
- `L_silhouette`：实例重投影轮廓与2D mask差异（Dice/IoU loss）。
- `L_mask_ce`：像素级实例分类交叉熵（可选）。
- `L_depth`：可见点深度一致性约束（减少前后景错配）。
- `L_semantic`：实例语义分布与2D检测类别一致性。
- `L_smooth`：点归属空间平滑正则。

总损失：

`L = w1*L_silhouette + w2*L_depth + w3*L_semantic + w4*L_smooth`

### 6.2 工程实现建议
- 初期优先使用 PyTorch 自定义 rasterization（简化版）验证收益。
- 二期可切换到更高性能渲染后端（如 nvdiffrast/PyTorch3D）。

---

## 7. 方案二：成熟开源 3D 分割 / 几何分割技术方案

### 7.1 方案目标

方案二的目标不是继续提升 `gaussian grouping` 本身，而是通过更成熟的开源栈，尽快解决以下问题：
- 建筑物实例切分无效或边界不稳定。
- 小目标（车、人）数量多时召回率低、误分高。
- 当前 3DGS-native 方案缺少成熟开源生态支撑。

### 7.2 基本策略

采用“表示转换 + 成熟开源分割”的思路：

1. 保留当前 Step1~2，继续输出 COLMAP 与 3DGS。
2. 增加中间表示转换层：
   - 从 `3dgs/point_cloud.ply` 导出标准点云表示。
   - 必要时输出下采样点云、法向量、mesh、实例候选点集。
3. 按对象类型选择不同分割主路线：
   - 建筑：几何分割优先。
   - 小目标：3D 实例分割优先。
4. 最终把结果统一回写到当前 `grouping/` 与 `twin/` 兼容结构。

### 7.3 子路线 A：建筑物几何分割

#### 适用场景
- 建筑物、屋顶块体、厂房、规则构筑物。
- 目标尺度较大，几何结构明显。

#### 推荐开源栈
- Open3D
- PCL
- CGAL

#### 技术路径
1. 从 3DGS 导出标准点云。
2. 计算法向量和局部几何特征。
3. 进行地面 / 非地面分离。
4. 对非地面点云做：
   - 欧式聚类
   - RANSAC 平面分割
   - 区域生长
   - 法向量 / 高度约束合并
5. 将多个屋顶面、立面片段合并成建筑实例。
6. 输出建筑实例点云、bounds、mesh 候选。

#### 优势
- 对建筑更贴合几何本质。
- 不强依赖 2D mask 质量。
- 对规则结构、块状目标更稳定。

#### 风险
- 对树木贴邻、严重遮挡、建筑粘连场景仍需规则增强。
- 若点云质量不足，平面分割效果会下降。

### 7.4 子路线 B：小目标实例分割

#### 适用场景
- 车、人、设备、密集小目标。
- 多实例、遮挡、尺度变化明显。

#### 推荐开源栈
- Open3DIS
- Mask3D
- SoftGroup

#### 技术路径

**路线 B1：多视角 2D mask 融合到 3D（优先推荐）**
1. 保留现有 YOLO / SAM 或替换为更适合目标类别的 2D 检测分割模型。
2. 利用 COLMAP 位姿把多视角 2D 实例结果融合到 3D 点云。
3. 使用 Open3DIS 风格的融合策略生成 3D 实例。
4. 回写实例点集、instance_info、质量证据。

**路线 B2：标准点云直接做 3D 实例分割**
1. 从 3DGS 导出标准点云特征。
2. 用 Mask3D / SoftGroup 做 3D 实例分割。
3. 对输出实例进行过滤、重编号、质量评估。
4. 回写当前 `grouping/` 与 `twin/` 结构。

#### 优势
- 对小目标比当前 gaussian vote 更有成熟经验支撑。
- 可以充分利用现有 2D 检测 / 分割能力。
- 更适合处理密集实例和类别混杂场景。

#### 风险
- 需要额外做点云特征准备与格式适配。
- 模型训练 / 微调成本高于纯规则方法。
- 若 3DGS 导出的点云质量差，实例边界仍会受影响。

### 7.5 与当前流水线的对接方式

建议在 `run_gpu_pipeline.sh` 中新增模式，例如：
- `--grouping-mode legacy`
- `--grouping-mode ifo`
- `--grouping-mode open3d_stack`
- `--grouping-mode open3dis`
- `--grouping-mode mask3d`

接口约束：
- 无论上游使用哪条路线，Step6 最终都输出统一结构：
  - `grouping/instance_labels.npy` 或等价索引文件
  - `grouping/instance_*.ply`
  - `grouping/instance_info.json`
  - `grouping/grouping_stats.json`
- 这样 Step7~11 可以尽量不改或少改。

### 7.6 首轮建议落地顺序

第一优先级：
- 建筑：Open3D/PCL 几何分割 PoC
- 小目标：Open3DIS 路线 PoC

第二优先级：
- 若 Open3DIS 对当前数据集效果不足，再评估 Mask3D / SoftGroup

第三优先级：
- 将最佳路线统一包装成 Step6 替代实现

---

## 8. 版本化评测基准集

### 8.1 数据组织
- `benchmarks/v1/scene_list.yaml`：固定场景列表与标签来源。
- 分层样本：简单场景 / 遮挡场景 / 密集目标场景 / 建筑主场景 / 小目标主场景。

### 8.2 指标体系
- 几何：Chamfer、mesh连通性、孔洞率。
- 投影：mask IoU、boundary F-score。
- 语义：类别一致率、类别漂移率。
- 稳定性：重复运行方差（对象数、均分、关键指标）。
- 对象级：建筑召回率、小目标实例分离率、误合并率。

### 8.3 持续回归
- 每次提交触发 benchmark 脚本，输出：
  - `reports/<date>/<commit>/summary.json`
  - `reports/<date>/<commit>/delta_vs_baseline.md`

---

## 9. 目录与模块改造建议

建议新增：

```text
src/gpu/ifo/
  config.py
  instance_state.py
  e_step.py
  m_step.py
  losses.py
  optimizer.py
  runner.py

src/gpu/open_stack/
  pointcloud_adapter.py
  geometry_segmentation.py
  open3dis_adapter.py
  mask3d_adapter.py
  instance_export.py

src/gpu/eval/
  benchmark_runner.py
  metrics_geometry.py
  metrics_projection.py
  metrics_semantic.py
  metrics_stability.py

benchmarks/
  v1/
    scene_list.yaml
    baselines/
```

保持兼容：
- `run_gpu_pipeline.sh` 增加 `--grouping-mode legacy|ifo|open3d_stack|open3dis|mask3d`

---

## 10. 分阶段实施计划（1~3个月）

### 阶段 P1（第1~2周）
- 搭建统一实例对象模型与评测框架。
- 完成 `grouping-mode` 接口抽象。
- 搭建方案二的基础数据适配层（3DGS -> 点云/实例输出）。

交付：
- `legacy`、`ifo`、`open_stack` 共用统一下游输出协议。

### 阶段 P2（第3~5周）
- 完成方案二 PoC：
  - 建筑几何分割 PoC
  - Open3DIS 小目标 PoC
- 并行完成方案一 E-Step 骨架（无可微损失）。

交付：
- 至少一条方案二路线在目标数据集上优于 legacy。

### 阶段 P3（第6~8周）
- 完成方案一 M-Step + 合并/拆分图优化。
- 继续优化方案二，沉淀实例导出与质量评估。

交付：
- 形成 `ifo` 与 `open_stack` 的首轮横向评测报告。

### 阶段 P4（第9~12周）
- 方案一接入可微渲染损失（silhouette/depth）。
- 完成 benchmark v1、回归脚本与版本基线。
- 根据 benchmark 结果决定主路线与保底路线。

交付：
- 可持续评测闭环
- 主路线建议结论
- 技术文档与参数手册

---

## 11. 风险与应对

### 11.1 方案一风险
1. 训练/优化耗时增加
- 应对：分辨率分级、top-k稀疏、分批优化、缓存重投影。

2. 可微损失不稳定
- 应对：先固定实例几何只优化归属，再联合优化；梯度裁剪。

3. 指标与主观视觉不一致
- 应对：加入人工抽检集与可视化报告（固定对象清单）。

### 11.2 方案二风险
1. 3DGS 导出点云的质量不足
- 应对：增加过滤、下采样、法线估计和点云增强层。

2. 开源方案接入成本高于预期
- 应对：先做 PoC，再决定是否深度集成。

3. 多条分割路线并存导致工程复杂度上升
- 应对：通过统一实例对象模型与统一 Step6 输出协议做隔离。

### 11.3 通用风险
1. 兼容性风险
- 应对：保留 `legacy` 路径，渐进切流（A/B 比对）。

2. 评测样本代表性不足
- 应对：建筑主场景、小目标主场景、混合场景分层抽样。

---

## 12. 最终交付物

- IFO 分组引擎（可配置、可回退 legacy）
- 成熟开源分割接入层（至少一条建筑路线 + 一条小目标路线）
- benchmark v1 数据与回归框架
- 技术文档与参数手册
- 对比报告：
  - baseline vs ifo
  - baseline vs open_stack
  - ifo vs open_stack

---

## 13. 建议启动配置（首版）

```yaml
grouping_mode: open3d_stack
fallback_grouping_mode: legacy

ifo:
  max_iters: 15
  topk_membership: 3
  use_visibility: true
  use_semantic_prior: true
  split_merge_graph_opt: true

open_stack:
  export_pointcloud_from_3dgs: true
  building_route: geometry_segmentation
  small_object_route: open3dis
  reuse_existing_2d_masks: true

loss:
  w_silhouette: 1.0
  w_depth: 0.5
  w_semantic: 0.3
  w_smooth: 0.2

benchmark:
  version: v1
  run_stability_trials: 3
```

此配置用于首轮可行性验证：
- 短期用 `open3d_stack` 先追求效果可用。
- 中期持续推进 `ifo`，用 benchmark 数据决定是否升级为主路线。
