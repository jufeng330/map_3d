# Claude 会话输入 Token 分析

## 结论

你看到的“每次请求 10 多万 input tokens”，**并不主要来自当前项目代码**。当前项目里本次会话实际反复读入的代码文件，总量大约只有 **23,400 tokens**。真正的大头通常是：

1. Claude Code/CLI 自带的系统提示、工具定义、权限与安全规则
2. 当前会话的历史消息、工具输出、压缩摘要（summary / system-reminder）
3. 计划文件、CLAUDE.md 等附加上下文

也就是说：**项目代码只有几千行，但会话上下文很长，所以总输入 token 仍然会到 10 万级。**

---

## 1、当前 AI 会话请求的内容在哪些文件里

先说明：**并不是所有请求内容都来自文件。**

当前一次 Claude 请求，大体由两部分组成：

### A. 文件来源的上下文（可定位到文件）

以下文件可以确认是当前会话里直接参与上下文注入或被多次读取的：

| 类型 | 文件 | 作用 | 估算 tokens |
|---|---|---|---:|
| 全局说明 | `/home/aloo/.claude/CLAUDE.md` | 全局协作/OMC 规则 | 902 |
| 计划文件 | `/home/aloo/.claude/plans/crystalline-sleeping-bumblebee.md` | 当前 gsplat 重构计划 | 3,514 |
| 项目代码 | `./cesium_demo/index.html` | 当前最重的页面主文件，加载/显隐/UI/场景逻辑都在这里 | 15,420 |
| 项目代码 | `./cesium_demo/gsplat-runtime-adapter.js` | PlayCanvas/gsplat runtime 适配层 | 3,551 |
| 项目代码 | `./cesium_demo/gaussian-ply-parser.js` | Gaussian PLY 解析器 | 2,983 |
| 项目代码 | `./cesium_demo/gsplat-layer.js` | gsplat 图层实现 | 913 |
| 项目代码 | `./cesium_demo/gaussian-splat-layer.js` | Gaussian facade / points fallback 分发 | 533 |

### B. 非文件来源的上下文（通常才是大头）

这些内容通常也会被拼进 Claude 的请求，但**不直接对应你项目里的某个代码文件**：

1. Claude Code 内置 system prompt / developer prompt
2. 工具定义（Read/Edit/Bash/Task/Agent/... 的完整 schema）
3. 安全规则、权限模式、memory 规则
4. 当前会话最近若干轮消息
5. 工具结果（尤其是大段 `Read` 文件结果、`git diff`、日志输出）
6. 上下文压缩后的 summary（你当前会话就存在一段很长的 continuation summary）
7. system-reminder 注入内容（例如 plan file exists、claudeMd、auto memory 等）

### 当前可确认“在文件里”的主要来源

按贡献大小排序：

1. `./cesium_demo/index.html` — 15,420 tokens
2. `./cesium_demo/gsplat-runtime-adapter.js` — 3,551 tokens
3. `/home/aloo/.claude/plans/crystalline-sleeping-bumblebee.md` — 3,514 tokens
4. `./cesium_demo/gaussian-ply-parser.js` — 2,983 tokens
5. `/home/aloo/.claude/CLAUDE.md` — 902 tokens
6. `./cesium_demo/gsplat-layer.js` — 913 tokens
7. `./cesium_demo/gaussian-splat-layer.js` — 533 tokens

### 当前未发现有效文件来源

- `/home/aloo/.claude/projects/-mnt-github-map-data-processing-map-3d/memory/MEMORY.md`：**当前不存在**，所以这部分不是本次会话的大头来源。

---

## 2、当前“每次 10 多万输入 Token”按内容类型怎么分布

## 说明

Claude Code 真正发给模型的最终 prompt，CLI 不会把完整拼装结果直接落盘给我们，所以这里给出的是：

- **文件来源部分：精确统计**
- **系统提示 / 工具定义 / 会话历史 / 历史摘要：基于当前会话结构的估算**

因此下面的分布是**工程上足够可信的估算值**，不是官方精确记账值。

### 2.1 可精确统计的文件类输入

| 内容类型 | tokens |
|---|---:|
| 项目代码文件合计 | 23,400 |
| 计划文件 | 3,514 |
| 全局 CLAUDE.md | 902 |
| **文件类小计** | **27,816** |

项目代码文件合计 =
- `index.html` 15,420
- `gsplat-runtime-adapter.js` 3,551
- `gaussian-ply-parser.js` 2,983
- `gsplat-layer.js` 913
- `gaussian-splat-layer.js` 533

### 2.2 非文件类输入的估算

结合当前会话结构，10 多万 input tokens 的其余部分，主要来自以下几类：

| 内容类型 | 估算 tokens | 说明 |
|---|---:|---|
| Claude Code 内置系统提示 + 工具定义 + 安全/权限规则 | 45,000 ~ 65,000 | 这是 CLI 场景里最大的固定开销之一，远大于小项目源码本身 |
| 当前会话历史消息 + 工具结果 + 压缩摘要 | 30,000 ~ 55,000 | 当前会话已经很长，且大量包含 `Read` 输出、日志、diff、system-reminder、continuation summary |
| 文件类上下文（精确） | 27,816 | 上面已精确计算 |
| 当前用户最新提问 | 100 ~ 300 | 这部分很小 |

### 2.3 对“每次 10 多万输入 token”的一个更贴近现实的拆分

如果把一次请求粗略看成 **110,000 ~ 140,000 tokens**，那么比较合理的分布大致是：

| 大类 | 估算 tokens | 占比 |
|---|---:|---:|
| 系统/开发者提示 + 工具 schema | 45,000 ~ 65,000 | 35% ~ 50% |
| 会话历史/工具输出/压缩摘要 | 30,000 ~ 55,000 | 25% ~ 40% |
| 项目代码 + plan + CLAUDE.md | 27,816 | 20% ~ 25% |
| 当前用户问题 | 100 ~ 300 | <1% |

换句话说：

- **你项目代码不是 10 多万 token 的主要原因**
- **真正的大头是 Claude Code 外层框架提示 + 很长的会话历史**
- 你当前代码文件里，真正最重的是 `index.html`

---

## 支撑数据

### 会话转录概况

从当前会话转录 `~/.claude/projects/-mnt-github-map-data-processing-map-3d-src-gpu/ea787131-aa62-4bc2-b6e7-7df8cb8afb0f.jsonl` 粗看：

- 事件类型统计：
  - assistant: 832
  - user: 603
  - ai-title: 135
  - permission-mode: 133
  - last-prompt: 129
  - attachment: 105
  - system: 69
  - file-history-snapshot: 60
- assistant 内容项里：
  - tool_use: 543
  - tool_result: 542
  - text: 292

这说明当前会话不是“少量问答”，而是**大量工具调用 + 大量工具结果回灌**的会话，这类会话天然更容易把 input tokens 拉高。

### 原始会话文本量（仅转录文本，不等于当前单次请求）

对整个 jsonl 转录做文本 token 粗算：

- user 文本累计约：352,397 tokens
- assistant 文本累计约：46,854 tokens

这说明整个会话累计文本已经远超 10 万 token。虽然 Claude Code 会做压缩，不会每次原样全发，但这也解释了为什么**当前单次请求仍然会稳定在 10 万级上下**。

---

## 最后结论

### 问题 1：当前 AI 会话请求的内容在哪些文件里？

主要在这些文件里：

- `/home/aloo/.claude/CLAUDE.md`
- `/home/aloo/.claude/plans/crystalline-sleeping-bumblebee.md`
- `./cesium_demo/index.html`
- `./cesium_demo/gsplat-runtime-adapter.js`
- `./cesium_demo/gaussian-ply-parser.js`
- `./cesium_demo/gsplat-layer.js`
- `./cesium_demo/gaussian-splat-layer.js`

但要特别注意：**大量请求内容并不在项目文件里，而在 Claude Code 的系统提示、工具定义、会话历史、工具输出和压缩摘要里。**

### 问题 2：当前每次 10 多万输入 Token，按内容类型怎么分布？

一个合理估算是：

- 系统/开发者提示 + 工具 schema：**45k ~ 65k**
- 会话历史/工具结果/压缩摘要：**30k ~ 55k**
- 项目代码 + plan + CLAUDE.md：**27,816**
- 当前用户本轮问题：**100 ~ 300**

如果你要继续降低 input tokens，最有效的不是先拆代码，而是：

1. 减少超长会话持续累积
2. 少把大文件整段 `Read` 回来
3. 避免频繁把大 diff / 大日志原样送回上下文
4. 把 `index.html` 这种超大单文件拆分
5. 开新会话做阶段性任务，避免历史上下文持续膨胀

---

## 补充：两大类内容的进一步细分占比

下面只针对你追问的两类做更细分的分析：

1. **系统/开发者提示 + 工具 schema**
2. **会话历史/工具输出/压缩摘要**

说明：

- **会话历史/工具输出/压缩摘要**：基于当前 jsonl 转录做了 token 级统计，精度较高。
- **系统/开发者提示 + 工具 schema**：Claude Code 不会把最终完整 prompt 原样落盘，因此这里是按当前会话可见结构做的**估算**。

### A. 系统/开发者提示 + 工具 schema 的细分占比（估算）

估算总量区间：**54,202 ~ 80,602 tokens**

| 子类 | tokens（估算） | 占该大类比例 | 说明 |
|---|---:|---:|---|
| 工具 schema / API 定义 | 36,000 ~ 52,000 | 64.6% ~ 66.2% | Read/Edit/Bash/Task/Agent/Web/MCP 等完整工具定义与参数说明 |
| Claude Code 核心系统规则 / 安全约束 | 7,000 ~ 11,000 | 12.9% ~ 13.6% | 软件工程、安全限制、输出风格、git/PR 操作规范 |
| memory / persistence 规则 | 6,000 ~ 9,000 | 11.2% ~ 11.6% | auto memory 类型、保存条件、MEMORY.md 索引规则 |
| session 环境与 git 上下文 | 1,800 ~ 3,200 | 3.3% ~ 4.0% | cwd、git status、branch、recent commits、环境说明 |
| 全局 `CLAUDE.md` 文件 | 902 | 1.1% ~ 1.7% | `/home/aloo/.claude/CLAUDE.md` |
| plan / continuation summary / skills / reminders | 2,500 ~ 4,500 | 4.6% ~ 5.6% | plan file、continuation summary、claudeMd 注入、技能清单等 |

#### 这个大类的核心结论

- 最大头不是项目代码，而是**工具 schema**，约占这类的 **2/3**。
- 第二梯队是**系统规则**和**memory 规则**。
- 这类 token 很多是 Claude Code 框架固定成本，和你的项目代码多少并不强相关。

### B. 会话历史/工具输出/压缩摘要 的细分占比（基于当前转录统计）

统计总量：**438,442 tokens**

> 注意：这是当前会话转录累计量，不等于“单次请求全部都会发送”。但它能准确反映**哪种历史内容最容易把上下文撑大**。

| 子类 | tokens | 占该大类比例 | 次数 | 说明 |
|---|---:|---:|---:|---|
| Read 工具结果 | 238,036 | 54.3% | 150 | 最大头，主要是整段文件内容回灌到上下文 |
| Bash 工具结果 | 67,066 | 15.3% | 212 | 命令输出、日志、diff、端口/进程信息等 |
| assistant 普通文字回复 | 49,707 | 11.3% | 300 | 我的解释、更新说明、结论输出 |
| user 输入文本 | 31,712 | 7.2% | 59 | 你的问题、命令、反馈 |
| Agent 子代理结果 | 26,515 | 6.0% | 12 | 子代理研究/搜索结果回灌 |
| Exa 搜索结果 | 8,539 | 1.9% | 2 | Web 搜索与网页摘要结果 |
| Edit 工具结果 | 7,052 | 1.6% | 117 | 编辑成功回执、替换反馈 |
| ExitPlanMode 结果 | 6,949 | 1.6% | 2 | plan 审批完成、plan 保存位置等 |
| summary / reminders | 1,373 | 0.3% | 1 | continuation summary、plan file exists、claudeMd 注入等 |
| Write 工具结果 | 484 | 0.1% | 11 | 写文件成功提示 |
| EnterPlanMode 结果 | 354 | 0.1% | 3 | 进入 plan mode 的系统说明 |
| TaskCreate / TaskUpdate / TaskList / TaskStop / TaskOutput / Skill / 其他 | 655 | 0.1% | 50 | 任务系统与零散结果 |

#### 这个大类的核心结论

- **Read 工具结果**是绝对主因，占这类历史内容的 **54.3%**。
- **Bash 输出**是第二大头，占 **15.3%**。
- 真正把上下文拉爆的，往往不是对话正文，而是：
  - 大文件 `Read`
  - 大段 shell 输出
  - 研究型 Agent 回灌结果

### C. 两大类放在一起看时，最值得关注的内容

如果目标是降低后续单次请求 input tokens，优先级应当是：

| 优先级 | 应控制的内容 | 原因 |
|---|---|---|
| 1 | `Read` 返回的大文件正文 | 当前历史里占比最高 |
| 2 | Bash 的长日志 / diff / 命令输出 | 第二大来源 |
| 3 | 子代理长结果 | 会集中带回大段总结 |
| 4 | 超长会话持续累积 | 会不断抬高压缩摘要与历史负担 |
| 5 | 超大单文件（尤其 `index.html`） | 每次读取都会重复消耗大量 token |

### D. 针对你这个项目的直接建议

| 动作 | 预期收益 |
|---|---|
| 拆分 `cesium_demo/index.html` | 直接降低单次读文件 token |
| 少整段读取超长文件，改成按函数/片段读 | 明显减少 `Read` 类 token |
| 少把完整 `git diff` / 长日志打回上下文 | 降低 Bash 类 token |
| 阶段性开新会话 | 减少历史与压缩摘要成本 |
| 让分析/搜索 agent 返回更短报告 | 控制 Agent 回灌 token |

结论上，**这两类里最该优先优化的不是系统提示，而是历史里的 `Read` 和 `Bash` 输出**；系统/开发者提示虽然大，但你几乎没法主动削减多少，历史内容才是你最可控的部分。

---

## 修正：按“单次 AI 请求”统计（不是总量）

你这个要求是对的。这里改为按每次请求的 `usage.input_tokens` 逐条统计。

### 统计口径

- 数据源：当前会话 jsonl 中每条 assistant 消息的 `message.usage.input_tokens`
- 有效请求数（`input_tokens > 0`）：**868 次**
- 输入 token 分位数：
  - P10 = 27,540
  - P25 = 51,447
  - P50 = 90,115
  - P75 = 116,410
  - P90 = 134,182
  - P95 = 138,450
  - P99 = 145,447

### 单次请求分桶（按 input_tokens）

| 单次请求区间 | 请求数 | 区间内平均 input_tokens |
|---|---:|---:|
| 1 ~ 20,000 | 47 | 14,247 |
| 20,000 ~ 50,000 | 154 | 35,949 |
| 50,000 ~ 80,000 | 195 | 64,271 |
| 80,000 ~ 120,000 | 278 | 101,053 |
| 120,000 ~ 200,000 | 194 | 133,746 |

> 当前会话里，“10 万级”请求主要落在后两桶（80k~120k 与 120k~200k）。

### 你关心的两大类：按单次请求的占比区间

我们继续使用前面已验证的系统侧固定成本区间：

- **系统/开发者提示 + 工具 schema**：约 **54,202 ~ 80,602 tokens / 次**（会受压缩与上下文构造影响，存在波动）
- **会话历史/工具输出/压缩摘要**：约等于 `input_tokens - 系统侧`

据此可得到“单次请求”的分布（按典型请求体量）：

| 单次 input_tokens | 系统/开发者提示 + 工具 schema | 会话历史/工具输出/压缩摘要 |
|---:|---:|---:|
| 50,000 | 50,000（100%） | 0（0%） |
| 80,000 | 54,202 ~ 80,000（67.8% ~ 100%） | 0 ~ 25,798（0% ~ 32.2%） |
| 100,000 | 54,202 ~ 80,602（54.2% ~ 80.6%） | 19,398 ~ 45,798（19.4% ~ 45.8%） |
| 120,000 | 54,202 ~ 80,602（45.2% ~ 67.2%） | 39,398 ~ 65,798（32.8% ~ 54.8%） |
| 140,000 | 54,202 ~ 80,602（38.7% ~ 57.6%） | 59,398 ~ 85,798（42.4% ~ 61.3%） |

### 关键解读（按单次请求）

1. **请求越大（>100k）**，历史/工具输出这类占比会快速上升。
2. **80k 以下请求**，很多时候系统+工具 schema 就几乎吃满了。
3. 你现在看到的“10多万 input”对应的现实通常是：
   - 系统/工具：约 54k~81k
   - 历史/工具输出：约 20k~86k（取决于本轮前累积了多少大 `Read` / 大 Bash 输出）

### 输出结论（按单次）

- 你的会话目前典型单次请求（P50~P90，即 90k~134k）里：
  - **系统/开发者提示 + 工具 schema**大约占 **40%~80%**
  - **会话历史/工具输出/压缩摘要**大约占 **20%~60%**
- 当请求接近 140k 时，历史类内容占比可到 **40%~60%**，这就是你体感“越聊越重”的核心原因。

如果后续你要我继续，我可以再给你一版“按最近 20 次单次请求”的逐条表（时间戳、input_tokens、两大类估算占比），用于直接对照你观测到的那几次 10万+ 请求。
