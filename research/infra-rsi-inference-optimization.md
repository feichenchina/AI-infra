# RSI 专项研究：面向 NVIDIA 与昇腾的推理系统递归自我改进

> **文档类型：** RSI 项目调研、技术对比与工程验证方案  
> **分析日期：** 2026-12-22  
> **研究主线：** Recursive Self-Improvement（RSI）在 LLM 推理服务中的系统化应用  
> **重点生态：** NVIDIA GPU 与华为昇腾 NPU  
> **读者：** 推理引擎、AI Infra、算子、编译器和性能工程师。

## 研究结论先行

RSI 专项研究的核心不是罗列推理框架、算子库或硬件产品，而是回答：**Agent 能否在真实推理服务中，基于性能证据持续提出优化、修改系统、自动验证，并在质量和 SLA 约束下形成可复用的改进？**

当前最值得优先深入研究的是 **[RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve)**。它不是只面向某一种芯片的实验框架，而是将多 Agent RSI 工作流与 Serving Runtime 结合，公开支持 SGLang、vLLM、vLLM-Ascend，并覆盖 NVIDIA GPU 与昇腾 NPU 场景。

**核心研究判断：**
- **第一优先级：RedRSI-Serve。** 同时覆盖 NVIDIA + 昇腾，重点研究双层自进化 Agent 工作流、受控代码修改、Serving 热更新/验证运行时，以及跨硬件场景的优化闭环。
- **第二优先级：InferRSI。** 重点研究标准化实验 Harness、冻结基线、质量门禁、独立复测、知识库和实验追踪；它适合作为 RSI 实验可信度与可复现性的重点参照。
- **第三优先级：ARSI。** 重点研究通用 RSI 的模块抽象、插件和策略组织方式，判断哪些设计适合内部平台化。
- **第四优先级：Apple RSI-Inference Bench。** 重点研究推理优化任务与 Agent 能力的评测方法，不把其特定 GPU 测试结果直接外推到其他硬件。

推理引擎、算子库、Profiler 和通信库在本文中是 **RSI 的优化对象、执行环境或观测工具**，不是本文的研究主角。NVIDIA 与昇腾将围绕相同 RSI 问题进行对照，不再采用“昇腾为主、NVIDIA 仅作补充”的组织方式。

---

## 一、最值得关注的 RSI 仓库

### 1. RedRSI-Serve

<badge color="success">第一优先级｜NVIDIA + 昇腾</badge>

[GitHub / RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve)

这是当前最值得重点研究的项目。它将多 Agent RSI 工作流与生产推理 Serving Runtime 联合设计，目标不是单纯生成 Kernel 或搜索参数，而是在真实服务运行过程中持续发现瓶颈、生成修改、快速验证并沉淀优化结果。

**为什么优先级最高：**
- **跨生态覆盖：** README 明确列出 NVIDIA Hopper（H800、H20 等）和昇腾（910C、950DT）场景；引擎适配包含 SGLang、vLLM、vLLM-Ascend。
- **研究对象完整：** 同时包含多 Agent 工作流、代码修改沙箱、验证任务调度、Serving 热更新运行时，不只是一个 Agent Prompt 或 Benchmark。
- **关注优化闭环效率：** 其 Tier-1/2/3 热更新机制试图减少候选验证的重启、编译和缓存开销，这直接影响 RSI 能否进行高频迭代。
- **具备跨硬件研究价值：** 可以比较相同 RSI 控制流程在 CUDA GPU 与 Ascend NPU 上的执行差异，以及不同 Serving Engine 的适配成本。

**建议优先阅读：**
1. [README / Architecture Overview](https://github.com/redai-studio/RedRSI-Serve#architecture-overview)：先理解双循环 Agent 工作流和系统组件。
2. [Open-Source Engines](https://github.com/redai-studio/RedRSI-Serve/tree/main/engines)：检查 SGLang、vLLM、vLLM-Ascend 的适配边界和 Patch。
3. [AGENTS.md](https://github.com/redai-studio/RedRSI-Serve/blob/main/AGENTS.md)：理解 Agent 的任务约束和操作流程。
4. [Technical Report](https://arxiv.org/abs/2612.18163)：核对系统设计、实验设置、结果与限制。

**需要重点验证的问题：**
- NVIDIA 与昇腾是否使用同一套 RSI 策略，还是仅共享控制平面、底层执行分别适配？
- 热更新覆盖哪些修改类型：调度策略、Python 代码、CUDA/NPU Kernel、Graph、权重或编译缓存？
- 不同 Tier 的切换是否影响请求连续性、数值一致性和尾延迟？
- 报告中的性能提升分别来自 RSI 搜索效率、Serving Runtime 优化，还是特定场景 Patch？基线是否一致？
- 对目标硬件、驱动、CUDA/CANN、引擎版本的依赖是什么？哪些结果能够独立复现？

> **证据口径：** 上述硬件覆盖和功能描述来自项目 README / 仓库材料；其中的 speedup 属于项目方报告，不等于本仓库已独立复现的结果。必须按硬件、模型、引擎版本和负载逐项核验。

### 2. InferRSI

[GitHub / InferRSI](https://github.com/InferMatrixLab/InferRSI)

重点研究它如何把优化任务、基线、质量检查、性能测量、独立复测和知识沉淀组织成标准化 Harness。尤其关注其 CUDA、Ascend 等 Backend 的抽象边界，以及不同任务的质量门禁如何配置。

### 3. ARSI

[GitHub / ARSI](https://github.com/ARSI-LAB/ARSI)

重点研究通用 RSI 框架的 Application、Plugin、Policy、Recipe 等抽象。关注其可插拔机制是否能支撑多引擎、多硬件和不同优化任务，而不是将通用框架误认为开箱即用的推理优化系统。

### 4. Apple RSI-Inference Bench

[GitHub / RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench)

重点研究如何定义推理优化任务、固定评测协议、验证输出质量并衡量 Agent 的优化能力。它更适合作为 Benchmark 方法论参考，而不是跨硬件性能对照结论。

### 项目优先级总览

| 优先级 | 项目 | 核心研究问题 | NVIDIA | 昇腾 |
|---|---|---|---|---|
| P0 | RedRSI-Serve | 多 Agent + Serving Runtime 如何构成可持续 RSI 闭环 | 项目明确覆盖 | 项目明确覆盖 |
| P1 | InferRSI | 如何保证实验可信、可复现、可审计 | 支持 CUDA Backend，需按版本核验 | 支持 Ascend Backend，需按版本核验 |
| P2 | ARSI | 通用 RSI 框架如何抽象和扩展 | 需验证具体适配 | 需验证具体适配 |
| P2 | Apple RSI-Inference Bench | 如何评价推理优化 Agent | 以项目任务环境为准 | 不能默认支持 |

这份排序表达的是**本研究的跟踪优先级**，不是对项目整体质量或性能的排名。

## 1. RSI 在推理优化中解决什么问题

传统性能优化通常依赖工程师手工完成：构造稳定压测负载、采集 Profile / Trace、识别瓶颈、修改配置或代码、编译测试、对比基线并记录经验。RSI 将其中可标准化的环节交给 Agent 和自动化 Harness（实验执行与验证框架），让优化可以持续迭代。

它不意味着可以跳过工程师判断：瓶颈归因、实验设计、正确性边界和生产准入仍需要明确约束。

### 1.1 一个优化闭环需要哪些输入

| 输入 | 必须固定的内容 | 为什么重要 |
|---|---|---|
| 模型 | 模型版本、权重、Tokenizer、精度 | 模型结构和精度会改变算子路径 |
| 软件栈 | vLLM、vLLM-Ascend、PyTorch、torch_npu、CANN、驱动/固件 | 版本变化可能改变实现、编译结果和性能 |
| 硬件 | 芯片型号、卡数、互联拓扑、内存容量 | 结果不能随意跨代际或拓扑外推 |
| 请求负载 | 输入/输出长度分布、并发、到达率、请求混合 | Prefill-heavy 与 Decode-heavy 的瓶颈不同 |
| 服务配置 | TP/DP/EP、Batch、KV Cache、Graph 等参数 | 配置本身会显著影响性能 |
| 验收条件 | 正确性、精度容差、TTFT/TPOT、P95/P99、错误率 | 防止用性能换取不可接受的质量或 SLA |

如果这些输入没有冻结，两个实验之间就不具备可靠可比性。

### 1.2 RSI 不是普通参数搜索

| 方式 | 搜索对象 | 典型动作 | 能力边界 |
|---|---|---|---|
| 参数搜索 | 启动参数、并行度、Batch 等 | 扫描配置组合 | 不会自动修复底层实现 |
| Kernel Auto-Tuning | Tile、Layout、流水、切分策略 | 生成并测量 Kernel 候选 | 通常聚焦单算子，未必带来端到端收益 |
| Coding Agent | 源码和配置 | 阅读代码、生成 Patch | 没有可靠 Harness 时容易产生不可复现结果 |
| RSI | 优化假设、代码/参数候选、实验策略 | 分析 → 修改 → 验证 → 记忆 → 再迭代 | 依赖严格的任务协议、资源预算和质量门禁 |

---

## 二、RSI 系统架构：Agent、Harness、Serving Runtime 与优化对象

下图是面向 NVIDIA 与昇腾推理优化的**建议组合架构**，用于说明职责边界，不代表某个单一开源项目已经完整实现了所有模块。

![面向昇腾推理的 RSI 技术栈](assets/rsi-inference-stack.svg)

*图 1：RSI 工作流、推理引擎、算子研发和质量评测之间的关系。*

### 2.1 项目定位与选型

| 项目 | 所在层 | 适合借鉴什么 | 不能据此推断什么 |
|---|---|---|---|
| [InferRSI](https://github.com/InferMatrixLab/InferRSI) | 实验工作流 / Benchmark | 基线冻结、候选评测、质量检查、独立复测、实验记录 | 不能假定所有模型、引擎和 Ascend 设备开箱即用 |
| [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve) | 多 Agent / Serving RSI | Agent 分工、受控 Patch、实验调度、Serving 集成思路 | 项目方性能数字不等于目标生产环境收益 |
| [ARSI](https://github.com/ARSI-LAB/ARSI) | 通用 RSI 框架 | Application、Plugin、Policy、Recipe 的可插拔抽象 | 通用框架不等于现成的推理优化系统 |
| [Apple RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench) | Agent 能力评测 | 标准化推理任务、正确性门禁、speedup 评价方法 | 其 H100/B200 等任务不能直接代表 Ascend |
| [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) | 推理引擎 | 昇腾上的模型执行、调度、Attention、KV 和通信路径 | main 分支能力不代表所有 release 均支持 |
| [CANN Ops](https://gitcode.com/cann/cann-ops) | 算子实现 | 算子实现、测试和工程贡献入口 | 不能假定目标热点算子都由该仓库提供 |
| [CATLASS](https://gitcode.com/cann/catlass) | 算子模板 | 矩阵乘、Tiling、流水和融合算子实现参考 | 不是覆盖所有算子类型的通用库 |
| [TileLang](https://github.com/tile-ai/tilelang) / [TileLang-Ascend](https://github.com/tile-ai/tilelang-ascend) | Kernel DSL / 编译路径 | DSL 描述、候选生成、Tile/Layout 等参数探索 | 不同芯片代际和后端的支持不能混为一谈 |

### 2.2 选型建议

- **先搭建可复现实验：** 从 InferRSI 的任务定义和实验闭环入手。
- **研究多 Agent 如何协同：** 重点阅读 RedRSI-Serve 的架构、Agent 指南、补丁交付和验证脚本。
- **设计内部 RSI 平台：** 参考 ARSI 的插件化抽象，将优化对象、策略、评估器和执行环境解耦。
- **评价 Agent 的优化能力：** 参考 Apple Benchmark 的任务组织方式，补充自己的 Ascend 任务集。
- **真正做性能优化：** 把 vLLM-Ascend 的 Profile 证据作为起点，按瓶颈选择引擎层或算子层方案。

---

## 三、RSI 从 Agent 到硬件：一次优化如何发生

![RSI 优化迭代流程](assets/rsi-optimization-loop.svg)

*图 2：候选优化从基线冻结到接受、拒绝或回滚的完整路径。*

### 3.1 一次迭代的八个阶段

1. **冻结基线：** 固定模型、软件栈、硬件、请求集和启动配置，保存基线 commit。
2. **采集证据：** 使用服务指标、Trace、算子 Profile 和资源指标定位热点。
3. **形成假设：** 例如 Decode 阶段受 KV 访存限制、TP 通信等待偏高，或某个算子存在重复访存。
4. **生成候选：** Agent 只能在授权范围内调整参数、提交源码 Patch 或生成 Kernel 候选。
5. **正确性门禁：** 执行编译、单测、数值校验和模型质量评估。
6. **性能验证：** 在相同负载下测吞吐、延迟、资源占用和 SLA。
7. **独立复测：** 使用干净进程或独立环境重复测量，避免热身、缓存和残留状态造成假收益。
8. **决策与沉淀：** 接受、拒绝或回滚；保存 Patch、环境、日志、Profile 和结论。

### 3.2 Agent、Harness 与设备的交互

下面是建议的控制流。Agent 负责提出候选和解释结果；Harness 负责执行命令、采集数据并执行门禁；设备只运行受控的测试任务。

```mermaid
sequenceDiagram
    autonumber
    participant O as 优化任务/工程师
    participant A as RSI Agent
    participant H as Experiment Harness
    participant G as Git Worktree
    participant D as NVIDIA GPU / Ascend NPU 测试环境
    participant R as 结果与知识库

    O->>H: 提交冻结的模型、环境、负载与 SLA
    H->>D: 运行基线 Benchmark / Profile
    D-->>H: 指标、Trace、日志
    H->>R: 保存基线和环境指纹
    H->>A: 提供瓶颈证据与任务约束
    A->>G: 生成候选 Patch（隔离分支）
    G-->>H: 候选代码与 Diff
    H->>H: 编译、单测、数值/质量门禁
    alt 正确性通过
        H->>D: 执行固定负载 Benchmark
        D-->>H: 吞吐、延迟、资源指标
        H->>D: 干净进程独立复测
        D-->>H: 复测结果
        H->>R: 记录接受/拒绝原因和证据
        H-->>A: 返回结构化结果
    else 门禁失败
        H->>R: 记录失败原因并保留日志
        H-->>A: 返回失败信息
    end
    A->>A: 更新假设或结束本轮
```

**工程边界：** Agent 不应直接获得生产集群写权限。编译、测试、设备资源分配和 Patch 准入应由 Harness 控制；生产发布需要独立审批、灰度和回滚机制。

### 3.3 建议的 Agent 分工

| 角色 | 主要职责 | 输出 |
|---|---|---|
| Planner | 根据 SLA 和基线证据拆解优化任务、分配预算 | 优化计划、停止条件 |
| Profiler Analyst | 分析 Trace、算子耗时、通信和内存数据 | 瓶颈假设及证据 |
| Runtime Agent | 研究 Scheduler、Worker、Model Runner、KV Cache | 引擎 Patch |
| Kernel Agent | 研究算子实现、Tiling、Layout、流水 | Kernel 候选及测试 |
| Benchmark Agent | 运行固定工作负载、汇总性能和波动 | 可比较的实验报告 |
| Reviewer / Gatekeeper | 检查 Diff、正确性、质量、SLA 和风险 | 接受/拒绝结论 |

角色可以合并，但职责不能缺失。尤其不能让提出 Patch 的 Agent 自己决定跳过验证或宣布优化成功。

---

## 四、RSI 在推理引擎中的落地：NVIDIA 与昇腾对照

### 4.1 两类硬件生态中的 Serving Engine

RSI 框架本身不等于推理引擎。它需要接入实际运行的 Engine，读取运行证据，并在受控边界内修改和验证引擎。RedRSI-Serve 的研究价值之一，就是把这种接入做成了可交付的 Runtime / Engine 适配。

| 维度 | NVIDIA GPU | 昇腾 NPU | RSI 研究重点 |
|---|---|---|---|
| 主要 Serving Engine | vLLM、SGLang | vLLM-Ascend、MindIE、SGLang（需核验适配版本） | 同一优化任务如何跨引擎表达和执行 |
| Kernel / 算子路径 | CUDA、Triton、CUTLASS、FlashInfer 等 | CANN、Ascend C、CATLASS、TileLang-Ascend 等 | Agent 能否识别后端差异并选择正确的修改入口 |
| 通信与并行 | NCCL、NVLink / NVSwitch、InfiniBand | HCCL、灵衢及 RoCE 等 | 通信瓶颈的证据采集、优化候选与复测 |
| Graph / Runtime | CUDA Graph、CUDA Runtime | ACL Graph、CANN Runtime | 热更新、Graph 重建、缓存生命周期和服务连续性 |
| 性能观测 | Nsight Systems / Compute、框架指标 | msprof、MindStudio、框架指标 | Profile 是否可被 Agent 稳定解析并形成可验证假设 |

表中列出的是两类生态的典型技术入口，不代表所有组合均被 RedRSI-Serve 原生支持。必须以对应 Engine Release、项目 Patch 和硬件环境实测为准。

### 4.2 NVIDIA：优先研究的优化入口

在 NVIDIA 环境中，建议以 RedRSI-Serve 的 SGLang / vLLM 适配为入口，重点追踪：
- Scheduler、Continuous Batching、Prefill / Decode 调度与请求队列；
- Attention、Paged KV Cache、Speculative Decoding 等热点路径；
- CUDA Graph 捕获与重放、Kernel Launch、编译和缓存；
- TP / PP / EP 通信及 NCCL、NVLink 等链路开销；
- CUDA / Triton / CUTLASS / FlashInfer 的算子候选如何被 RSI 工作流生成、验证和集成。

不要把某个 Kernel 的 microbenchmark 加速直接视为服务收益；必须回到固定负载的端到端 Serving 测试。

### 4.3 昇腾：优先研究的优化入口

[vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) 是重点观察对象。沿请求执行路径定位：


| 模块 | 需要回答的问题 | 典型观测 |
|---|---|---|
| Scheduler | 请求何时进入运行、Batch 如何组织、是否发生排队 | Queue time、Batch size、调度耗时 |
| Worker / Model Runner | CPU 侧是否有调度或 Python 开销，设备任务是否连续 | Host gap、设备空洞、Graph 执行情况 |
| Attention Backend | Prefill / Decode 走哪个实现，是否受访存或算力限制 | Kernel latency、HBM 带宽、shape 分布 |
| KV Cache | Block 如何分配、复用、回收和传输 | KV block 利用率、分配耗时、传输量 |
| 并行通信 | TP / EP 集合通信是否成为关键路径 | 通信耗时、等待占比、链路利用率 |
| Graph / Runtime | Graph 是否命中，是否存在频繁捕获或同步 | Graph capture、launch、同步开销 |

不要只凭模块名称判断瓶颈。需要把端到端指标与 Trace、算子级数据关联起来，确认耗时确实落在目标路径。

### 4.4 昇腾算子工具链如何选择

| 工具 | 适合的工作 | 开始前需要确认 |
|---|---|---|
| [CANN Ops](https://gitcode.com/cann/cann-ops) | 查找现有算子实现、测试和贡献方式 | 目标算子是否存在、引擎是否调用该实现、接口和版本是否匹配 |
| [CATLASS](https://gitcode.com/cann/catlass) | 矩阵乘、矩阵类融合算子和模板化优化 | 算子是否适合矩阵模板；Tiling、数据搬运和 Cube/Vector 协同如何设计 |
| [TileLang](https://github.com/tile-ai/tilelang) | 用 DSL 描述 Kernel，探索 Tile、Layout 和调度组合 | 目标后端、芯片型号、编译器和算子覆盖是否支持 |
| [TileLang-Ascend](https://github.com/tile-ai/tilelang-ascend) | 研究 Ascend 适配实现和实验路径 | 与主线 TileLang 的版本、能力和维护状态是否一致 |

**推荐决策顺序：**

1. 先从 Profile 确认热点算子及其输入 shape、dtype、layout。
2. 检查引擎当前调用的实现，确认替换点和接口约束。
3. 如果已有合适实现，先做配置和调用路径优化，避免重复造轮子。
4. 对矩阵类算子评估 CATLASS；对适合 DSL 探索的算子评估 TileLang；需要通用算子实现和工程集成时检查 CANN Ops。
5. 单算子正确性通过后，接回真实引擎测端到端收益。

### 4.5 硬件和版本兼容不能想当然

Ascend A2/A3/910 系列与 950 系列可能在指令能力、编译器、算子实现和软件配套方面存在差异。每个实验必须记录芯片型号、卡数、服务器和互联拓扑；CANN、驱动、固件和编译器版本；PyTorch、torch_npu、vLLM、vLLM-Ascend 版本或 commit；算子库、TileLang 及适配器版本；模型、精度、并行策略和完整启动参数。

以对应项目的 release、官方兼容矩阵和目标环境实测为准。不能把某个分支上的支持状态推广到所有稳定版本，也不能把 Ascend 950 的后端支持当成 A2/A3 的兼容承诺。

---

## 五、如何证明 RSI 优化有效

### 5.1 必须通过的质量门禁

| 门禁 | 检查项 | 失败处理 |
|---|---|---|
| 代码 | Diff 白名单、构建、静态检查、依赖完整性 | 拒绝候选 |
| 算子 | shape、dtype、layout、边界输入、数值误差 | 拒绝候选 |
| 模型质量 | 固定评测集、输出一致性或任务质量 | 拒绝候选 |
| 性能 | 多轮测量、同配置对比、统计波动 | 无可靠收益则不接受 |
| SLA | TTFT、TPOT、P95/P99、吞吐、错误率 | 任一硬指标越界即拒绝 |
| 稳定性 | 长稳、请求取消、异常恢复、资源回收、OOM | 拒绝候选 |
| 独立复测 | 干净进程、独立运行、重复验证 | 复测不成立则不接受 |
| 可回滚 | 基线 commit、Patch、配置、日志和回滚路径 | 不允许进入下一阶段 |

### 5.2 指标必须有明确口径

| 维度 | 建议指标 | 使用注意 |
|---|---|---|
| 延迟 | TTFT、TPOT、E2E、P50/P95/P99 | 明确统计对象、时间窗口和是否包含排队 |
| 吞吐 | Input TPS、Output TPS、Aggregate TPS、QPS | 明确是请求吞吐、Token 吞吐还是活跃生成阶段吞吐 |
| 资源 | NPU 利用率、HBM 使用量/带宽、功耗、CPU 使用率 | 利用率高不等于有效吞吐高 |
| KV Cache | 命中率、Block 利用率、分配/回收耗时、传输量 | 明确分母、统计窗口和缓存层级 |
| 算子 | Kernel latency、有效带宽、计算利用率 | Microbenchmark 不能代替端到端验证 |
| 并行 | 通信量、通信等待占比、扩展效率 | 区分节点内和跨节点通信 |
| 可靠性 | 错误率、OOM、重试率、长稳时间 | 性能收益不能以可靠性回退为代价 |

### 5.3 性能对比的基本要求

一个可采信的性能结论至少应提供：基线和候选的 commit / 版本；硬件、软件、模型、精度、并行策略；输入/输出长度分布、并发、请求到达方式；完整启动参数和 Benchmark 工具版本；预热策略、测量轮数、统计口径；吞吐、延迟、资源和错误率；是否独立复测，是否经过长稳验证。

项目 README、论文或演示视频中的数字应标记为“项目方报告”或“论文结果”。没有相同环境的独立复测，不应写成内部已实现收益。

---

## 六、RSI 工程落地路线

### 阶段 1：建立可重复基线

- 选定目标硬件与软件栈，保存版本和环境指纹。
- 选择代表性模型和负载：短上下文、高并发、长上下文、Prefill-heavy、Decode-heavy、MoE。
- 固定请求集、并发、输入输出长度、采样参数和 SLA。
- 同时建立服务级 Benchmark 与热点算子 Microbenchmark。
- 保存日志、Trace、Profile 和资源指标。

**交付物：** 环境清单、基线配置、原始数据和可重复执行脚本。

### 阶段 2：接入 RSI 实验管理

- 验证 InferRSI 的安装、Backend、任务定义和质量检查。
- 把内部 vLLM-Ascend 场景封装成标准任务。
- 规定 Agent 可修改范围、设备资源预算、候选数量和停止条件。
- 先开放参数优化和低风险代码路径。

**交付物：** 能够自动执行基线、生成候选、运行验证并输出报告的 PoC。

### 阶段 3：引擎级优化

- 根据 Profile 选择有明确证据的瓶颈。
- 按 Scheduler、Model Runner、Attention、KV Cache、通信划分专项任务。
- 使用独立 Git Worktree 隔离候选 Patch。
- 建立编译、单测、质量、端到端 Benchmark 和回滚流程。

**交付物：** 可审计的引擎 Patch 和独立复测报告。

### 阶段 4：算子级自动优化

- 从 shape 固定、语义明确、可独立测量的热点算子开始。
- 按算子类型接入 CANN Ops、CATLASS 或 TileLang。
- 生成多个候选实现或参数组合，自动执行编译、正确性和性能测试。
- 将候选接入真实引擎，再验证端到端收益。

**交付物：** 算子候选库、测试报告和引擎集成 Patch。

### 阶段 5：形成可复用的优化知识

每轮实验沉淀以下信息：

```text
experiment/
├── environment.yaml     # 芯片、驱动、CANN、框架版本
├── workload.yaml       # 模型、请求分布、并发和 SLA
├── baseline/           # 基线日志、指标、Profile
├── candidates/         # 候选 Patch、Diff 和构建结果
├── validation/         # 正确性、精度、稳定性测试
├── benchmark/          # 原始数据、统计结果和图表
└── decision.md         # 接受/拒绝原因、限制和回滚方式
```

经验必须关联硬件型号、软件版本、模型和负载。不能把某个模型或芯片上的经验无条件复用到其他环境。

---

## 七、风险与工程边界

1. **不要把 Agent 自我评价当作验收结果。** 结论必须来自 Harness 的原始测量和门禁结果。
2. **不要无限循环。** 每轮设置时间、候选数、设备占用和收益阈值；连续无收益时停止。
3. **不要绕过正确性。** 数值错误、模型质量下降、请求丢失、内存泄漏均属于失败。
4. **不要把微基准加速等同于服务加速。** 调度、通信、内存和框架开销可能抵消 Kernel 收益。
5. **不要直接自动修改生产环境。** 先隔离验证，再人工审批、灰度和回滚。
6. **不要混用不同软硬件环境的数据。** 跨代际、跨版本对比必须说明差异并重新验证。
7. **不要用单一平均值掩盖尾延迟。** 报告必须同时呈现吞吐、TTFT/TPOT、P95/P99 和错误率。

---

## 八、参考资料与后续核验入口

以下为本专题跟踪的项目入口。项目活跃度、release 和兼容状态会变化，使用前应检查对应分支、文档和版本矩阵。

### RSI 框架与评测（核心跟踪对象）

- [InferRSI](https://github.com/InferMatrixLab/InferRSI) — P1：实验工作流、Benchmark 和质量检查。
- [InferRSI Architecture](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/architecture.md) — 架构说明。
- [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve) — **P0：跨 NVIDIA 与昇腾的多 Agent 推理服务 RSI 系统，本文首要研究对象。**
- [ARSI](https://github.com/ARSI-LAB/ARSI) — 可插拔 RSI 框架。
- [ARSI Architecture](https://github.com/ARSI-LAB/ARSI/blob/master/docs/users/concepts/architecture.md) — 架构概念。
- [Apple RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench) — 推理优化任务与评价方法。
- [RedRSI-Serve Technical Report](https://arxiv.org/abs/2612.18163) — 项目技术报告。

### RSI 的执行环境与优化对象（辅助跟踪）

- [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) — 昇腾推理插件；与 NVIDIA 侧 vLLM / SGLang 对照研究。
- [vLLM](https://github.com/vllm-project/vllm) — 上游推理引擎。
- [CANN Ops](https://gitcode.com/cann/cann-ops) — 昇腾算子实现入口。
- [CATLASS](https://gitcode.com/cann/catlass) / [CATLASS 文档](https://catlass.readthedocs.io/en/latest/) — 矩阵类算子模板。
- [TileLang](https://github.com/tile-ai/tilelang) / [TileLang-Ascend](https://github.com/tile-ai/tilelang-ascend) — Kernel DSL 与 Ascend 适配。
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) — NVIDIA 侧推理 Kernel 参考；用于理解 RSI 可操作的算子优化对象，不作为 RSI 框架。

### 后续更新检查清单

- [ ] RSI 项目是否出现新版本、新架构或新的推理优化框架。
- [ ] InferRSI 的 Ascend Backend、任务定义、质量门禁和引擎支持是否变化。
- [ ] RedRSI-Serve 的 Ascend 场景包、补丁、运行时机制和复现实验是否变化。
- [ ] vLLM-Ascend 的 release、硬件支持、CANN 兼容矩阵和关键性能路径是否变化。
- [ ] CANN Ops、CATLASS、TileLang / TileLang-Ascend 是否增加关键算子、编译器或硬件支持。
- [ ] Apple Benchmark 是否新增任务、模型、硬件或评价规则。
- [ ] RedRSI-Serve 在 NVIDIA 与昇腾上的新引擎适配、场景包、Runtime 机制和独立复测证据。\n- [ ] 是否出现可复现的 NVIDIA 与昇腾端到端 RSI 优化案例。
- [ ] 更新时明确区分官方实现、项目方报告、论文主张和内部复测结论。

> **维护原则：** 只在有可核验的新信息时修改结论；不以堆砌链接、复制宣传数字或单纯增加篇幅作为更新成果。
