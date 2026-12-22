# RSI 驱动的推理引擎与算子自动优化调研

> **分析日期：** 2026-12-22  
> **研究范围：** Recursive Self-Improvement（RSI，递归自我改进）在 LLM 推理引擎、运行时和高性能算子优化中的应用，重点关注 Huawei Ascend / CANN / vLLM-Ascend，同时兼顾 NVIDIA 生态。  
> **结论摘要：** 当前最值得优先验证的组合是 **InferRSI 或 RedRSI-Serve 作为 RSI 工作流参考 + vLLM-Ascend 作为引擎目标 + CANN Ops / CATLASS / TileLang 作为算子研发工具 + 自建端到端评测与质量门禁**。不建议把任何单一 RSI 仓库视为开箱即用、覆盖所有昇腾型号的完整自动优化平台。

---

## 1. 结论与选型建议

### 1.1 优先级

| 优先级 | 项目 | 定位 | 推荐理由 | 主要限制 |
|---|---|---|---|---|
| P0 | [InferRSI](https://github.com/InferMatrixLab/InferRSI) | 推理优化 RSI 工作流 / CLI / Benchmark | 有基线冻结、候选评测、质量检查、独立复测和结果留档；文档明确列出 Ascend backend | 需要按目标引擎、模型和硬件补充任务协议；不能假定所有任务都已适配 |
| P0 | [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) | 昇腾推理引擎插件 | 直接承载调度、执行器、Attention、KV Cache、通信和模型适配等优化 | 与 vLLM、CANN、驱动固件版本有严格兼容关系 |
| P0 | [CATLASS](https://gitcode.com/cann/catlass) | 昇腾矩阵/融合算子模板库 | 适合研究和实现 GEMM、融合算子及硬件特化优化 | 需要理解 Ascend C、Tiling、流水和目标芯片差异 |
| P0 | [CANN Ops](https://gitcode.com/cann/cann-ops) | 昇腾算子实现与贡献入口 | 可作为算子实现、测试和贡献的工程入口 | 具体算子覆盖、版本状态和可替换路径需逐项核验 |
| P1 | [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve) | 多 Agent Infra RSI + 热更新 Serving Runtime | 直接面向生产推理服务优化，公开支持 vLLM-Ascend、vLLM、SGLang 的工作流与实验 | 公开性能数据是项目方特定环境结果；需要自行复现 |
| P1 | [TileLang](https://github.com/tile-ai/tilelang) | 多后端 Kernel DSL / 编译器 | 提供统一的算子描述和编译路径；主仓库已公开 Ascend 950 后端信息 | 不同 Ascend 代际、后端和适配器的支持状态不同 |
| P1 | [TileLang-Ascend](https://github.com/tile-ai/tilelang-ascend) | Ascend TileLang 适配实现 | 可作为 Ascend 算子生成和实验的补充路线 | 与主线 TileLang 的能力边界、维护节奏需持续跟踪 |
| P1 | [ARSI](https://github.com/ARSI-LAB/ARSI) | 可插拔通用 RSI 框架 | Application、Plugin、Policy、Recipe 分层，适合抽象优化策略与实验编排 | 通用框架，不等于现成的昇腾推理优化方案 |
| P1 | [RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench) | Coding Agent 推理优化基准 | 提供真实引擎任务和 correctness-gated speedup 评价思路 | 当前任务集以 vLLM/SGLang 和 NVIDIA H100/B200 为主，不能直接代表昇腾能力 |
| P2 | [vLLM](https://github.com/vllm-project/vllm) | 上游推理引擎 | 追踪上游调度、KV Cache、Attention、并行和模型支持演进 | 昇腾专属实现通常位于 vLLM-Ascend 插件或 CANN 算子层 |

### 1.2 一句话建议

- **想先搭建能跑起来的 RSI 优化闭环：** 从 InferRSI 入手，先跑通 profile → propose → patch → correctness → benchmark → independent retest。
- **想研究生产级多 Agent 与运行时热更新：** 深入 RedRSI-Serve，重点检查其 Agent 指南、架构文档、Engine Patch、验证脚本和 Ascend 场景包。
- **想真正优化昇腾引擎：** 以 vLLM-Ascend 为主仓，沿调用链定位到 CANN Ops / CATLASS / TileLang，不要只做参数搜索。
- **想建立可比较的 Agent 能力评测：** 参考 Apple RSI-Inference Bench 的任务定义和 correctness gate，再补充 Ascend A2/A3/950 的任务集。

---

## 2. RSI 项目分析

### 2.1 InferRSI：优先作为实验闭环和评测工作流参考

仓库：[InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI)

项目 README 将其定位为帮助 Coding Agent 和工程师分析推理负载、对照基线测试优化候选，并在采纳变更前验证输出质量的工具。使用者需要提供引擎 checkout、工作负载和质量检查条件。

值得重点研究的机制：

1. **冻结实验协议：** 固定模型、引擎版本、输入输出长度、并发、采样参数、硬件和质量门槛，减少候选之间不可比的问题。
2. **外层优化循环：** Agent 分析 Profile，提出修改，Harness 执行候选，Benchmark 反馈结果，按证据决定下一轮。
3. **独立最终复测：** 最终候选在新进程中重新运行，降低仅在优化进程或缓存状态下偶然变快的风险。
4. **质量先于性能：** 输出质量、数值正确性或任务合同检查不通过时，不应把性能提升记为有效收益。
5. **知识库闭环：** 将有来源的技能、历史测量和实现经验沉淀下来，并可比较知识库开关对优化效果的影响。

仓库文档明确列出 Ascend backend，并展示过 Ascend 910B1 相关任务/结果。需要注意：项目展示的特定语音或多模态任务收益，不等同于通用 LLM 文本生成收益；部分公开结果也明确标注了质量指标回退或目标未达成。应以对应任务的原始报告、质量检查和复测结果为准。

**建议的使用方式：** 先将 InferRSI 用于实验管理、任务协议、结果留档和 Agent 工作流；再逐步将内部的 vLLM-Ascend 性能场景封装为可重复 Benchmark。不要在没有验证任务协议前，直接把它的默认任务结果外推到自有模型或硬件。

### 2.2 RedRSI-Serve：重点研究全栈 Infra RSI 与热更新运行时

仓库：[redai-studio/RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve)

项目自述为面向生产 LLM/VLM Serving 的多 Agent Infra RSI 系统，覆盖 SGLang、vLLM 和 vLLM-Ascend，并将 Agent 工作流与可热更新的 Serving Runtime 协同设计。

公开材料中值得关注的设计：

- 多个领域 Agent 并行探索不同优化方向，例如调度、Attention Kernel、运行时等。
- 通过受控修改范围约束 Agent，不允许无边界修改任意服务代码。
- 将 CPU 侧验证、编译等工作与设备侧运行重叠，减少试验等待。
- 以正确性/数值保真检查作为接受优化的前置条件。
- 使用持久化权重、编译图等缓存减少每轮验证开销。
- 提供实验记录、接受/拒绝账本和补丁交付物。

仓库公开了若干 Ascend 场景包和吞吐对比数据。上述结果应视为**项目方报告的特定配置实验**，而不是可直接承诺的生产收益。正式采用前至少需要：
- 核对场景包对应的基础引擎 commit、补丁文件和依赖版本；
- 在目标设备、目标模型和目标工作负载上复现基线；
- 用相同请求分布、并发和 SLA 做对照；
- 验证输出一致性、服务稳定性和长时间运行；
- 检查补丁是否适用于目标 vLLM-Ascend release，而非只适用于项目指定分支。

**建议：** 将 RedRSI-Serve 作为多 Agent 编排、热更新、试验调度和补丁交付的重点架构参考；先做隔离环境 PoC，不直接把生产服务接入无人审核的自动改码流程。

### 2.3 ARSI：通用 RSI 插件化架构参考

仓库：[ARSI-LAB/ARSI](https://github.com/ARSI-LAB/ARSI)

ARSI 的核心思想是将 RSI 实验拆分为配置、Application、Plugin、Policy 和 Recipe：
- Application 定义优化对象、允许修改范围、候选初始化/提交和执行实例获取/释放。
- Plugin 实现提议、评估、选择、维护记忆和反思等能力。
- Policy 编排状态、条件、循环和停止规则。
- Recipe 组合 Application、Policy、配置和实验预算。

适合借鉴的点：
- 将“优化目标”和“优化算法”解耦；
- 为参数搜索、源码补丁、Kernel 搜索、调度策略搜索设计不同 Plugin；
- 将资源预算、停止条件、候选筛选规则配置化；
- 让同一实验核心可以服务多个优化目标。

**定位：** 更适合做内部 RSI 平台的架构参考，不应与专门面向推理工作负载的 InferRSI 或 RedRSI-Serve 混为一谈。

### 2.4 Apple RSI-Inference Bench：评估 Agent 是否真的会优化推理系统

仓库：[apple-aiml-research/ml-rsi-inference-bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench)

这是长周期推理系统自我改进 Benchmark。仓库公开信息显示任务覆盖 vLLM、SGLang，硬件任务以 H100/B200 为主，并覆盖 Prefill-heavy、Decode-heavy、高负载、长上下文、MoE、MLA、稀疏注意力、并行策略和低精度等维度。

其评估思路值得借鉴：
- Day-0 模型支持任务：以完整任务通过率衡量；
- 推理优化/回归修复任务：以相对基线的 speedup 衡量；
- correctness check 失败的优化不能计为有效加速；
- 通过标准化任务和统一运行框架，比较不同 Coding Agent 的能力。

**局限：** 任务集的硬件与软件分布不能代表 Ascend。建议保留其任务组织和评价思想，自建 Ascend 任务集，而不是直接把其榜单分数作为昇腾优化能力结论。

---

## 3. 昇腾推理引擎与算子仓库

### 3.1 vLLM-Ascend：主要优化目标

仓库：[vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend)

vLLM-Ascend 是 vLLM 的昇腾硬件插件，是本研究建议的主要引擎目标。重点关注：
- Model Runner / Worker 执行路径；
- Scheduler、Continuous Batching 和请求生命周期；
- Attention Backend、Paged KV Cache 和 KV Block 管理；
- Prefill/Decode、PD 分离和 KV Transfer；
- TP/DP/EP/CP 等并行执行和集合通信；
- Graph Capture / ACL Graph、算子调用和运行时开销；
- 模型适配、量化、Speculative Decoding 和多模态路径。

RSI 不应直接把整个仓库开放给 Agent 任意修改。建议先定义允许修改的子目录、接口和候选类型，限制对调度状态机、内存生命周期、通信协议等高风险模块的修改范围。

**版本纪律：** 以 vLLM-Ascend 官方版本兼容矩阵、release branch 和 CANN/驱动/固件组合为准。不要把 main 分支的功能描述当作所有稳定版本均已具备。

### 3.2 CANN Ops：底层算子实现入口

仓库：[cann/cann-ops](https://gitcode.com/cann/cann-ops)

可作为昇腾算子实现、测试和贡献的入口。适合围绕推理热点建立候选替换：
- GEMM / Matmul；
- Attention / FlashAttention 相关计算；
- RMSNorm、RoPE、激活和量化；
- MoE 路由、专家矩阵计算和融合；
- KV Cache 相关数据搬运、量化和布局转换；
- 与算子相关的内存访问、同步和流水。

需要先确认目标算子是否确实由该仓库提供、运行时是否实际调用，以及是否已有更合适的专用 Kernel。不要仅凭仓库名称假定所有推理热点都能在 CANN Ops 中找到。

### 3.3 CATLASS：矩阵类和融合算子模板

仓库：[cann/catlass](https://gitcode.com/cann/catlass)  
文档：[CATLASS 文档](https://catlass.readthedocs.io/en/latest/)

CATLASS 是昇腾矩阵乘类算子模板库，适合研究模板化的矩阵计算和融合算子实现。重点关注：
- GEMM / Matmul 的 Tiling 和流水；
- Cube / Vector 协同；
- 数据搬运、双缓冲和同步；
- 量化 Matmul 和融合后处理；
- 面向不同硬件代际的特化实现；
- 示例、测试和性能调试工具。

**边界：** CATLASS 不是通用的所有算子库。对于 Attention、MoE 或 KV Cache 等场景，需要结合具体实现、算子接口和运行时调用链判断是否适合用 CATLASS 开发或替换。

### 3.4 TileLang 与 TileLang-Ascend：探索 DSL 化算子研发

- 主仓库：[tile-ai/tilelang](https://github.com/tile-ai/tilelang)
- Ascend 适配仓库：[tile-ai/tilelang-ascend](https://github.com/tile-ai/tilelang-ascend)

TileLang 通过 Pythonic DSL 描述高性能 Kernel，目标覆盖 GPU/CPU/NPU 等后端。主仓库已公开 Ascend 950 后端相关能力；独立 TileLang-Ascend 项目提供 Ascend 适配路线。

适合 RSI 探索：
- 在固定算子语义下搜索 Tile Size、Layout、流水和并行策略；
- 生成多个 Kernel 候选并自动编译、运行和测量；
- 将算子正确性与性能结果绑定；
- 对比 DSL 生成实现与手写 Ascend C / CATLASS 实现。

**注意：** Ascend 950 原生后端、A2/A3 适配路线和社区适配器不是同一个兼容承诺。必须按仓库版本、目标芯片、CANN、编译器和实测结果分别确认。

### 3.5 NVIDIA 对照路线

- [vLLM](https://github.com/vllm-project/vllm)：上游引擎实现和调度设计参考。
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)：NVIDIA 侧 Attention、Sampling 和推理 Kernel 参考。
- [RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench)：NVIDIA 推理优化任务和评价协议参考。

这些项目可以用于理解通用推理优化方法，但不能直接将 CUDA Kernel 或 NVIDIA 性能结论迁移到 Ascend。

---

## 4. 面向 vLLM-Ascend 的 RSI 系统设计

### 4.1 推荐闭环

定义场景与 SLA  
↓  
冻结模型 / 引擎 / CANN / 硬件 / 请求分布  
↓  
建立端到端基线 + 算子基线  
↓  
采集 Profile / Trace / 资源利用率  
↓  
Agent 定位瓶颈并提出假设  
↓  
选择优化类型：参数/调度、引擎源码、算子 Kernel、通信/内存  
↓  
生成候选 Patch（隔离 Worktree）  
↓  
编译 + 单测 + 数值/质量验证  
↓  
固定负载 Benchmark + 端到端 SLA 验证  
↓  
独立进程复测 + 长稳回归  
↓  
接受 / 拒绝 / 回滚 + 记录经验  
↓  
进入下一轮 RSI

### 4.2 优化层次与 Agent 职责

| 优化层 | 典型问题 | Agent 可执行动作 | 必须的验证 |
|---|---|---|---|
| 参数与配置 | TP/DP/EP、Batch、KV Cache、Graph 参数不合理 | 搜索配置、生成部署方案 | 相同负载下测吞吐、TTFT、TPOT、内存等资源 |
| 调度与运行时 | 排队、Batch 组织、调度开销、Worker 空转 | 分析 Trace，提出受限源码 Patch | 并发阶梯、尾延迟、稳定性、请求公平性 |
| Attention / KV | Prefill/Decode 算力或访存瓶颈、KV 读写效率低 | 分析 Backend、布局和 Kernel 候选 | 数值一致性、不同 SeqLen/Batch、端到端收益 |
| GEMM / MoE | Cube 利用率低、专家负载不均、融合不足 | CATLASS / CANN Ops / TileLang 候选生成 | 形状覆盖、精度误差、吞吐、长尾专家负载 |
| 通信 | TP/EP 集合通信、跨节点通信占比高 | 分析通信 Trace、调整分组或通信实现 | 多卡扩展效率、链路利用率、端到端 TPOT |
| 内存与 KV Cache | 内存碎片、KV 搬运、分层存储和缓存命中问题 | 分析内存生命周期和传输路径 | OOM、回收正确性、并发容量、P99 延迟 |

### 4.3 必须建立的质量门禁

每个候选 Patch 至少经过以下检查，任何硬门槛失败都不能接受：

1. **代码门禁：** Diff 范围符合白名单；无越权文件修改；可重复构建。
2. **算子正确性：** 对比参考实现，覆盖边界 shape、dtype、layout、精度和异常输入。
3. **模型质量：** 固定评测集，比较输出一致性或任务质量；对非确定性场景定义合理容差。
4. **性能门禁：** 同一硬件、软件版本、请求分布和服务配置；多轮运行，报告中位数及波动。
5. **SLA 门禁：** TTFT、TPOT、P95/P99、吞吐、错误率均满足目标；不能以牺牲尾延迟换取单一平均吞吐。
6. **稳定性门禁：** 长时间压测、并发变化、请求取消、异常恢复和资源回收。
7. **独立复测：** 在干净进程或独立环境复测最佳候选，防止缓存、热身和进程状态造成虚假收益。
8. **可回滚：** 保留基线 commit、候选 Patch、运行配置、日志、Profile 和拒绝原因。

### 4.4 关键指标

| 类别 | 指标 |
|---|---|
| 服务体验 | TTFT、TPOT、E2E Latency、P50/P95/P99 |
| 吞吐 | Input TPS、Output TPS、Aggregate TPS、活跃生成 TPS、QPS |
| 资源 | NPU 利用率、HBM 带宽、显存占用、功耗、通信带宽 |
| KV Cache | KV 命中率、Block 利用率、KV 传输量、分配/回收耗时 |
| 算子 | Kernel Latency、TFLOPS、有效带宽、Launch 开销、访存效率 |
| 并行 | TP/EP 通信量、通信等待占比、扩展效率 |
| 可靠性 | 错误率、OOM、重试率、长稳运行时间 |

对外报告应同时给出吞吐、延迟和 SLA，不要只使用一个综合 speedup 作为优化结论。

---

## 5. 推荐落地路线

### 阶段一：搭建可重复的基线（先做）

- 选定一套目标设备和固定软件栈，例如目标 Ascend 型号、驱动/固件、CANN、PyTorch、torch_npu、vLLM 与 vLLM-Ascend。
- 选定代表性模型和工作负载：短上下文、高并发、长上下文、Prefill-heavy、Decode-heavy、MoE 等。
- 固化启动参数、请求集、并发、输入输出长度、采样参数和 SLA。
- 建立服务级 Benchmark 与算子级 Microbenchmark。
- 采集 msprof、运行日志、Trace 和关键资源指标。

**交付物：** 可复现基线、环境清单、工作负载定义和性能报告。

### 阶段二：接入 RSI 工作流

- 先验证 InferRSI 的安装、Backend 检测、任务定义和质量检查机制。
- 以 RedRSI-Serve 为参考，设计 Agent 角色、受限修改区、试验队列和补丁账本。
- 将内部性能场景封装成 Benchmark Task。
- 每轮限制修改范围、时间预算、候选数和设备占用。
- 先只允许参数优化和低风险模块修改。

**交付物：** 能够自动执行基线、生成候选、评测和输出报告的 RSI PoC。

### 阶段三：引擎级源码优化

- 从 Profile 中选择有明确证据的瓶颈。
- 为 Scheduler、Model Runner、Attention Backend、KV Cache、通信等方向建立专项 Agent。
- 使用独立 Git Worktree 隔离候选修改。
- 引入单测、质量门禁、端到端 Benchmark 和自动回滚。

**交付物：** 可审计的 vLLM-Ascend 优化 Patch 和复测报告。

### 阶段四：算子级自动优化

- 先从形状固定、语义明确、可独立测量的算子开始。
- 对接 CANN Ops、CATLASS、TileLang 的开发与编译工具链。
- 由 Agent 生成多个候选实现或参数组合。
- 自动执行 correctness、精度、性能和形状覆盖测试。
- 将通过的算子接入真实引擎，再验证端到端收益。

**交付物：** 可复现的算子候选库、性能数据库和引擎集成 Patch。

### 阶段五：形成知识积累和持续演进

- 记录每次实验的环境、瓶颈假设、Patch、Profile、结果和拒绝原因。
- 区分硬件型号、CANN 版本、模型、并行策略和负载，避免错误复用经验。
- 定期回归上游 vLLM-Ascend、CANN 和算子仓库变更。
- 通过成对实验评估历史知识是否真的提升优化成功率。

**交付物：** 面向不同硬件和模型的可检索优化经验库。

---

## 6. 风险与边界

1. **项目方性能数据不可直接外推。** 必须复现相同硬件、模型、版本、负载和指标口径。
2. **正确性比性能优先。** 数值错误、模型质量回退、请求丢失或内存泄漏均应判定失败。
3. **硬件代际差异显著。** A2/A3/910 系列与 950 系列在指令、编译器、算子实现和软件配套方面可能不同。
4. **引擎和算子版本必须锁定。** vLLM、vLLM-Ascend、CANN、驱动、固件和 PyTorch 组合不兼容时，实验结论无效。
5. **不要默认启用生产热更新。** 先在隔离环境验证，生产变更必须经过人工审批、灰度和回滚机制。
6. **微基准不等于端到端收益。** Kernel 加速可能被调度、通信、内存和服务开销抵消。
7. **RSI 不应无限循环。** 必须有预算、停止条件、收益阈值和回归策略。

---

## 7. 参考资料

以下链接为本次调研直接核验的项目主页、README 或官方文档入口。项目能力和兼容状态会变化，后续更新时应重新检查。

### RSI 与 Benchmark
- [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve)
- [InferRSI](https://github.com/InferMatrixLab/InferRSI)
- [InferRSI Architecture](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/architecture.md)
- [ARSI](https://github.com/ARSI-LAB/ARSI)
- [ARSI Architecture](https://github.com/ARSI-LAB/ARSI/blob/master/docs/users/concepts/architecture.md)
- [Apple RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench)
- [RedRSI-Serve Technical Report (arXiv)](https://arxiv.org/abs/2612.18163)

### 推理引擎与算子
- [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend)
- [vLLM](https://github.com/vllm-project/vllm)
- [CANN Ops](https://gitcode.com/cann/cann-ops)
- [CATLASS](https://gitcode.com/cann/catlass)
- [CATLASS Documentation](https://catlass.readthedocs.io/en/latest/)
- [TileLang](https://github.com/tile-ai/tilelang)
- [TileLang-Ascend](https://github.com/tile-ai/tilelang-ascend)
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)

---

## 8. 后续更新检查清单

每次更新本专题时，至少检查：

- [ ] RSI 项目是否仍活跃，是否出现新的推理优化框架或重要版本。
- [ ] InferRSI 的 Ascend backend、Benchmark、质量门禁和引擎支持是否变化。
- [ ] RedRSI-Serve 的 Ascend 场景、补丁、运行时机制和复现实验是否变化。
- [ ] vLLM-Ascend 的 release、支持硬件、CANN 兼容矩阵和关键性能特性。
- [ ] CANN Ops、CATLASS、TileLang / TileLang-Ascend 的新算子、编译器和硬件支持。
- [ ] Apple RSI-Inference Bench 是否新增任务、模型、硬件或评测规则。
- [ ] 是否有可复现的 Ascend 端到端 RSI 优化案例。
- [ ] 更新项目状态、分析日期、结论和来源；对未复现的性能数据明确标记为项目方报告。

> **维护原则：** 只在出现可验证的新信息时修改结论；单纯增加链接或复制宣传性性能数字不算有效更新。
