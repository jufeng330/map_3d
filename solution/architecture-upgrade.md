# map_3d 架构级升级技术方案（1~3个月）

## 1. 背景与目标

当前流程以“点标签 + 启发式规则 + 后处理”为主，存在以下瓶颈：
- 对 KNN 传播依赖高，实例边界易扩散，细节保真不足。
- 分组、网格、语义、质量评估之间耦合弱，难以形成闭环优化。
- 缺少稳定的版本化评测基准，改动收益不可量化。

本次架构升级目标：
1. 从“点标签管线”升级为“实例场优化”（Instance Field Optimization, IFO）。
2. 引入可微渲染一致性损失，直接约束 3D 实例。
3. 建立版本化评测基准集，支持持续回归。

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

### 2.2 工程指标
- 单场景时长增加不超过 1.8x（基线为当前 Step6~11）。
- 模块可插拔：可在 `legacy` 和 `ifo` 模式之间切换。

---

## 3. 总体架构设计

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

---

## 4. 关键数据模型

新增统一实例对象（建议 JSON Schema）：

```json
{
  "instance_id": "obj-000123",
  "class_probs": {"car": 0.72, "truck": 0.21},
  "point_membership": "sparse probs / top-k ids",
  "geometry": {
    "gaussian_subset": "path",
    "mesh": "path",
    "footprint": "path"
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
- 点归属由“硬标签”升级为“软概率”，避免边界抖动。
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

## 6. 方案二：可微渲染一致性损失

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

## 7. 方案三：版本化评测基准集

### 7.1 数据组织
- `benchmarks/v1/scene_list.yaml`：固定场景列表与标签来源。
- 分层样本：简单场景 / 遮挡场景 / 密集目标场景。

### 7.2 指标体系
- 几何：Chamfer、mesh连通性、孔洞率。
- 投影：mask IoU、boundary F-score。
- 语义：类别一致率、类别漂移率。
- 稳定性：重复运行方差（对象数、均分、关键指标）。

### 7.3 持续回归
- 每次提交触发 benchmark 脚本，输出：
  - `reports/<date>/<commit>/summary.json`
  - `reports/<date>/<commit>/delta_vs_baseline.md`

---

## 8. 目录与模块改造建议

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
- `run_gpu_pipeline.sh` 增加 `--grouping-mode legacy|ifo`。

---

## 9. 分阶段实施计划（1~3个月）

### 阶段 P1（第1~2周）
- 搭建 IFO 框架与数据结构。
- 接入 legacy 输出作为初始值。
- 完成 E-Step（无可微损失版本）。

交付：
- `grouping_mode=ifo` 可跑通，输出可对接 Step7~11。

### 阶段 P2（第3~5周）
- 完成 M-Step + 实例合并/拆分图优化。
- 接入可见性约束与语义先验。

交付：
- `knn` 依赖显著下降，分组稳定性提升。

### 阶段 P3（第6~8周）
- 引入可微渲染损失（silhouette/depth）。
- 完成损失权重自动搜索（小规模网格）。

交付：
- 轮廓 IoU 与 Chamfer 指标显著提升。

### 阶段 P4（第9~12周）
- 建立 benchmark v1、回归脚本与版本基线。
- 完成性能优化与文档。

交付：
- 可持续评测闭环，防止质量回退。

---

## 10. 风险与应对

1. 训练/优化耗时增加
- 应对：分辨率分级、top-k稀疏、分批优化、缓存重投影。

2. 可微损失不稳定
- 应对：先固定实例几何只优化归属，再联合优化；梯度裁剪。

3. 指标与主观视觉不一致
- 应对：加入人工抽检集与可视化报告（固定对象清单）。

4. 兼容性风险
- 应对：保留 `legacy` 路径，渐进切流（A/B 比对）。

---

## 11. 最终交付物

- IFO 分组引擎（可配置、可回退 legacy）
- 可微一致性优化模块（至少 silhouette + depth）
- benchmark v1 数据与回归框架
- 技术文档与参数手册
- 对比报告（baseline vs ifo，按场景分层）

---

## 12. 建议启动配置（首版）

```yaml
grouping_mode: ifo
ifo:
  max_iters: 15
  topk_membership: 3
  use_visibility: true
  use_semantic_prior: true
  split_merge_graph_opt: true
loss:
  w_silhouette: 1.0
  w_depth: 0.5
  w_semantic: 0.3
  w_smooth: 0.2
benchmark:
  version: v1
  run_stability_trials: 3
```

此配置用于首轮可行性验证，后续按 benchmark 结果做权重与阈值迭代。
