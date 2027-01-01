# RSI 专项研究：让推理系统具备可验证的自我改进能力

> **研究日期：** 2027-01-01  
> **研究范围：** 面向 LLM Serving 的 Infrastructure Recursive Self-Improvement（Infra RSI）  
> **重点硬件生态：** NVIDIA GPU、华为昇腾 NPU  
> **核心案例：** RedRSI-Serve  
> **读者：** 推理系统、AI Infra、性能工程、算子与编译器工程师

---

## 0. 先给结论：应该研究什么，为什么

**首要研究对象是 [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve)，优先推荐 NVIDIA + 昇腾双生态。** 它把多 Agent 优化流程与 Serving Runtime 的快速验证机制放在同一个系统中，公开提供 SGLang、vLLM、vLLM-Ascend 的适配实现，并给出 NVIDIA Hopper 与昇腾 910C / 950DT 场景材料。它最值得研究的不是 README 中的某个 speedup 数字，而是：**Agent 如何在真实推理服务上提出修改、隔离执行、快速热更新、验证数值正确性，再决定接受还是回滚。**

**最新后端判断（2027-01-01）：** vLLM-Ascend v0.35.0rc2 已发布，优先作为隔离实验候选，重点验证 MegaMoE 同步、EPLB 迁移、DeepSeek 首请求与 950DT FlashMLA；详见文末跟踪更新。

### 研究项目优先级

| 优先级 | 项目 | 研究定位 | 为什么值得看 | 本文建议 |
|---|---|---|---|---|
| **P0** | [RedRSI-Serve](https://github.com/redai-studio/RedRSI-Serve) | 面向 Serving 的 Infra RSI 系统 | 多 Agent 双循环 + 受控修改 + 多级 Hot-Swap Runtime；覆盖 NVIDIA 与昇腾 | **主线深挖：架构、源码、热更新、跨硬件验证** |
| **P1** | [InferRSI](https://github.com/InferMatrixLab/InferRSI) | 推理优化实验 Harness | 冻结实验协议、质量门禁、独立复测、知识库与实验记录 | 对照研究：如何让 RSI 结果可信、可复现 |
| **P1** | [RSInfer](https://github.com/open-agent-infra/RSInfer) | RSI 原生 Serving Engine | 状态与逻辑分离、依赖驱动热更新、事务回滚 | NVIDIA 架构对照；昇腾适配待验证 |
| **P2** | [ARSI](https://github.com/ARSI-LAB/ARSI) | 可插拔通用 RSI 框架 | Application / Policy / Plugin / Recipe 抽象，支持不同优化对象与策略 | 架构参考：如何平台化和扩展 |
| **P2** | [Apple RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench) | 长周期推理优化 Agent Benchmark | 覆盖模型适配、推理优化、回归修复，独立 verifier 评分 | 评测参考：如何衡量 Agent 的真实工程能力 |

> P0–P2 是**本专题的研究投入顺序**，不是项目质量排名。各项目承担的角色不同，不能只用 Star 数或单一性能数字横向排名。

### 这些项目不是同一类东西

- **RedRSI-Serve：** 研究“怎样让推理服务在运行过程中快速、安全地尝试优化”。
- **RSInfer：** 研究如何从引擎架构层面降低安全变更成本。
- **InferRSI：** 研究“怎样把每轮实验做成可审计、可复测、可比较的证据链”。
- **ARSI：** 研究“怎样把优化对象、策略、评估器和插件抽象成可组合框架”。
- **Apple Benchmark：** 研究“怎样用真实工程任务检验 Agent 是否真的能改进推理系统”。

因此，本文不把 vLLM、SGLang、CANN、CUDA、算子库或 Profiler 当作 RSI 研究主角。它们是 RSI 的**被优化系统、执行后端和观测工具**。

---

## 0.1 本轮跟踪更新（2026-12-23）

本轮实质变化集中在昇腾推理软件栈与算子工具链。RedRSI-Serve、InferRSI、ARSI、Apple RSI-Inference Bench 的研究分工和优先级暂不调整；但 vLLM-Ascend、CATLASS、TileLang-Ascend 的新版本和兼容信息，已经改变 RSI Agent 在昇腾侧可搜索、可验证的优化空间。

### 本轮确认的变化

| 项目 | 本轮观察 | 证据级别 | 对 RSI 研究的影响 |
|---|---|---|---|
| vLLM-Ascend | v0.34.0 版本线对齐 vLLM 0.34.0；官方说明列出 CANN 9.3.0、PyTorch 2.10.0、torch_npu 2.10.0.post7、Triton Ascend 3.6.0.post2 等组合。A2/A3 增加 GQA INT8 KV Cache，950 增加 HIF8 C8 KV Cache 与原生 Block-wise FP8 | 官方 Release Notes / 兼容文档 | 将 KV dtype、量化路径和卡型纳入 RSI 搜索空间；不能仅凭“Ascend 支持”判断能力 |
| vLLM-Ascend main / v0.35.0rc1 | 官方矩阵列出 v0.35.0rc1 与 CANN 9.3.0、PyTorch 2.13.0 / torch_npu 2.13.0.post1+dev、Triton Ascend 3.6.0+dev 的开发组合 | 官方版本矩阵；RC / main 开发组合 | 实验必须锁定完整版本行，不能混装不同版本的依赖 |
| CATLASS v2.2.0 | 2026-10-30 官方发布：Python 增加 SIMT 线程编程、量化能力与推理样例；C++ 增加 Ascend 950 HSTU 推理样例，并修复 MLA 精度边界及 950 Flash Attention Chunk Prefill 多 KV Head 精度问题 | 昇腾官方发布信息 | 将 SIMT、量化、HSTU / Attention 样例纳入候选空间；把精度边界与非法输入回归纳入 verifier |
| TileLang-Ascend v0.1.2.000-release | GitHub Releases 列出的最新正式标签；增加 AI Core 异常 dump，要求 CANN 9.3.0+，并改善 editable install 与设备探测 | GitHub Release | 有助于 Kernel 失败诊断；异常 dump 默认关闭，不能据此推断所有卡型均已验证 |
| CANN Ops | 官方软件包索引按 910B、A3、950 等硬件提供独立 Ops 包和版本轨迹 | 官方 Ascend 软件包索引 | 环境指纹必须记录具体硬件 Ops 包，不能只记录 CANN Toolkit 主版本 |

### 兼容性边界：不能把一个版本号当成整套环境

截至本轮核查，vLLM-Ascend 官方版本策略给出的组合包括：

- **v0.34.0rc1：** vLLM 0.34.0、CANN 9.3.0_20261128161700、PyTorch 2.10.0 / torch_npu 2.10.0.post7、Triton Ascend 3.6.0.post2。
- **v0.35.0rc1：** vLLM 0.35.0、CANN 9.3.0_20261203200000、PyTorch 2.13.0 / torch_npu 2.13.0.post1+dev20261216、Triton Ascend 3.6.0+dev20261215。

这两行是不同的 RC / 开发组合，不应拼接。官方安装说明还区分 HDK、CANN Toolkit + Ops、NNAL、TorchNPU、Triton Ascend、FLA NPU、KV 传输和 KV Pool 依赖；Triton Ascend 的适用硬件并不覆盖所有 Atlas 产品。部署应以目标卡型对应版本的完整兼容矩阵为准。

**对 A2 / A3 / 910 / 950 的研究建议：**

1. 将 A2、A3、910C、950DT / 950PR 分开建环境与任务标签，不把“910 系列”视为完全同质目标。
2. KV Cache 优化分别记录 KV dtype、量化方式、GQA / MLA 结构、分页策略、Prefill/Decode 角色及卡型支持。
3. Kernel 优化记录 CANN Toolkit 与具体硬件 Ops 包、Triton Ascend、CATLASS / TileLang 版本及编译目标。
4. 将编译通过、单算子正确、模型正确、服务可用、性能可复现作为不同门槛；CPU-only 构建或单算子通过不代表 NPU Serving 已验证。

### 核心 RSI 项目状态复核

本轮重新检查了四个核心 RSI 仓库入口，均可访问，暂未发现足以改变项目优先级的一手证据。RedRSI-Serve 当前公开列出 910C / 950DT 与 NVIDIA 场景、Engine Patch 和 scenario release；这些性能结果仍属于项目方公开材料，应按基线 commit、模型、负载和 verifier 独立复测。InferRSI 与 ARSI 继续作为 Harness 和可插拔框架对照；Apple Benchmark 应按自身任务环境理解，不能外推为昇腾原生支持。

本轮没有找到足够一手证据证明另一个新项目在“真实推理引擎 / Kernel 修改 + 独立验证 + 递归优化”完整链路上优于或补足现有四项，因此不新增项目、不调整 P0–P2 排序。

## 0.2 本轮跟踪更新（2026-12-24）

本轮出现了会改变昇腾侧 RSI 研究范围的实质变化：**vLLM-Ascend 的 0.35.0rc1 兼容组合已进入官方版本矩阵，main 分支文档开始覆盖 A5；上游 TileLang v0.1.16 已加入 Ascend 950 PTO 后端；Foretoken 则成为值得观察的新 RSI 推理编排项目。** 这些信息不改变 RedRSI-Serve 的 P0 地位，但要求将 A5、950 PTO 和“推理集群控制面 RSI”纳入跟踪。

### 0.2.1 vLLM-Ascend：从 0.34 RC 继续推进到 0.35 RC，并出现 A5 主线能力

| 项目变化 | 一手来源所示内容 | 证据状态 | RSI 影响 |
|---|---|---|---|
| v0.35.0rc1 | 官方版本矩阵记录 vLLM 0.35.0、CANN 9.3.0_20261203200000、PyTorch 2.13.0 / TorchNPU 2.13.0.post1+dev20261216、Triton Ascend 3.6.0+dev20261215 | 官方 RC 兼容组合；不是稳定版承诺 | 新建实验时将其作为独立候选环境，禁止与 v0.34 RC 依赖拼装 |
| A5 主线 | main / latest 发布说明新增 A5 UBX、A5 PCIe 镜像；A5 UBX 镜像包含目标平台 CANN 950 Ops 包 | 官方文档 / 镜像构建变更 | 将 A5 镜像、Ops 包、运行时和算子可见性纳入新后端适配验证 |
| 原生 MXFP4 | 对 weight-only `mxfp4-pack-quantized`（group size 32、无 activation recipe）检查点，支持通过 W4A8 MXFP 后端和动态 MXFP8 activation 运行，文档提及原生 Kimi-K3 checkpoint | 官方 Release Notes；支持条件明确 | 增加权重格式识别、量化路径选择和模型质量回归任务 |
| A5 分层 MC2 | A5 支持通过 `enable_mc2_hierarchy_comm=true` 或 `mc2_comm_alg="hierarchy"` 开启层次通信，要求 `enable_fused_mc2=0` | 官方 Release Notes | RSI 的通信策略搜索应把配置约束与硬件代际绑定 |
| 非 root Ops 可读 | 发布镜像中的算子库权限调整，避免非 root 服务进程因缺少算子访问权限而失败 | 官方 Release Notes | 将容器 UID / GID 与 Ops 文件权限作为部署验证项 |

**版本边界要特别注意：** v0.35.0rc1 是 2026-12-22 的 Release Candidate，不是 GA 稳定版。官方版本策略明确要求 main 使用其指定的 vLLM commit，不能随意搭配 PyPI / tag 版本。main / latest 文档中 A2、A3、310P 与 A5 镜像的 CANN 版本描述，和 RC 矩阵中的 CANN 9.3.0 组合属于不同分支 / 镜像目标；A5 UBX、A5 PCIe 也列有不同的 CANN 基础镜像标签。部署必须选取目标版本行和卡型镜像，不能把不同文档行合并成一个“通用 CANN 版本”。

### 0.2.2 设备支持边界：910、910C、A2/A3 与 950 不能混称

官方 vLLM-Ascend FAQ 当前列出 A2、A3、950PR / 950DT 产品系列，以及实验性 Atlas 推理系列产品；同时明确写出 **Ascend 910 和 910 Pro B 尚未规划支持**。这与 910C 不同：vLLM-Ascend 的模型 / Release 验证材料中存在 910C 场景，但不能把 910C 证据外推到经典 Ascend 910 或 910 Pro B。

建议在 RSI 任务元数据中使用明确设备标签：

- `A2`、`A3`：按具体产品与 CANN / TorchNPU / Triton Ascend 组合区分。
- `910C`：作为已出现在 vLLM-Ascend 场景材料中的独立设备标签；每个模型和功能仍需单独核验。
- `Ascend 910`、`910 Pro B`：当前 FAQ 标注未规划支持，不得从 910C 支持推断。
- `950DT`、`950PR`：区分产品型号和功能 / 镜像覆盖；950DT 的 v0.34 RC 模型验证不等于所有 950PR 产品组合都已通过相同验证。
- `A5`：目前应标记为 main / latest 文档中的新开发与镜像覆盖线；不能自动标记为 v0.35.0rc1 全功能验证通过。

### 0.2.3 TileLang：上游 950 PTO 与 TileLang-Ascend 不能视为同一发布线

本轮最值得纳入的算子开发变化是 **TileLang 上游 v0.1.16（2026-11-27）**：发布说明加入 Ascend 950 PTO backend，支持 `target="pto"`、以 `tvm_ffi` 为默认执行后端、`T.vmi` 虚拟机指令、SIMD VF 向量化、独立 AIV 执行、共享标量存储和片上地址布局等能力，并列出 FlashMLA 等调度 Kernel。

这与独立仓库 **TileLang-Ascend v0.1.2.000-release** 是不同技术路线 / 发布线。后者面向 Ascend NPU，支持 Ascend C & PTO 和 NPU-IR 路线；其 v0.1.2 release 增加 AI Core 异常 dump（需要 CANN 9.3.0+，默认关闭），并包含 Sparse Attention、MLA Decode、GQA/MHA、MoE、W4A8 GEMM 等大量 Kernel 样例与测试。不要把上游 TileLang 950 PTO 的能力表述为 TileLang-Ascend v0.1.2 已经提供，也不要把 v0.1.2 的 A2/A3 Kernel 样例直接外推为上游 TileLang 950 后端能力。

**对 RSI 的直接影响：** 950 的候选 Kernel 搜索空间应同时跟踪上游 PTO 和 TileLang-Ascend 独立路线；每个候选需记录 DSL 仓库、分支 / tag、编译器后端、CANN 版本、芯片目标和运行时 ABI。对 AI Core dump，应将异常输入留存、可复现重放和 verifier 集成作为调试闭环，而不是将“支持 dump”视为性能提升。

### 0.2.4 新项目观察：Foretoken 暂列观察名单，不调整 P0–P2

[Foretoken](https://github.com/shiweijiezero/foretoken) 是本轮检索发现的公开仓库，README 将其定位为基于 vLLM / SGLang 的生成式推理集群编排框架，统一部署、评测和 Profile，并明确提出由 Agent 修改推理系统、测量结果、驱动下一轮 RSI。它的 RSI、Evaluation、Profiling 和硬件支持状态均标记为 **In development**；请求路由和分布式推理仍标记为 Research。README 当前描述的硬件共用接口面向 NVIDIA 与 MetaX，未提供昇腾原生支持证据。

| 评估维度 | 当前观察 |
|---|---|
| 与 RSI 的关系 | 明确面向 inference RSI 的集群编排与优化闭环 |
| 主要价值 | 将部署、实例管理、路由、自动扩缩、Benchmark 与 Profile 放入同一控制面 |
| 当前成熟度 | README 将 RSI / Evaluation / Profiling 标记为 In development |
| 硬件范围 | README 提及 NVIDIA 与 MetaX；没有证据表明支持 Ascend |
| 许可证 | 仓库提供 Apache-2.0 LICENSE |
| 本专题处理 | **观察名单，不进入核心项目排名**；待出现可复现的 Agent 优化任务、独立验证结果和更明确的硬件适配证据后再评估 |

Foretoken 与 RedRSI-Serve 的差异值得继续观察：前者偏推理集群编排、部署和控制面，后者的研究重点是 Agent 工作流与 Serving Runtime 热更新的协同。二者可能互补，但目前没有一手证据证明它们已经集成。

### 0.2.5 核心项目与许可证状态复核

本轮核对了核心仓库入口及其 LICENSE 文件：RedRSI-Serve、InferRSI、ARSI 均提供 Apache-2.0；TileLang 与 TileLang-Ascend 提供 MIT；Foretoken 提供 Apache-2.0；Apple RSI-Inference Bench 使用 Apple Sample Code License，不能简单按 Apache / MIT 项目对待。Apple 仓库当前 README 描述 37 个任务，评测基于 vLLM / SGLang 和真实 GPU；仓库页面显示历史提交数有限，本轮没有发现足以改变其 Benchmark 定位的新增发布证据。

许可证存在不代表所有依赖、模型权重、子模块或第三方 Kernel 都自动采用相同许可；正式集成前仍需检查依赖树和各子目录声明。

### 0.2.6 本轮结论与落地优先级

1. **不调整 RSI 核心项目优先级：** RedRSI-Serve 仍为 P0，InferRSI 为 P1，ARSI 与 Apple Benchmark 为 P2。
2. **新增 Foretoken 观察项：** 先跟踪其 RSI / evaluation 功能从 In development 走向可复现状态的证据，不因 README 的目标描述就认定已形成完整闭环。
3. **昇腾硬件矩阵增加 A5，并显式排除错误外推：** 910C 不等于 Ascend 910；A5 main 文档不等于 v0.35 RC 已全量支持；950DT 案例不等于 950PR 全面验证。
4. **950 算子优化增加 TileLang 上游 PTO 路线：** 与 TileLang-Ascend 独立发布线并行研究，分别锁定工具链和运行时版本。
5. **增加量化与通信优化任务：** 对 vLLM-Ascend 的 MXFP4 → W4A8/MXFP8 路径、A5 hierarchical MC2 分别建立正确性、模型质量、通信与端到端性能验收。
6. **把安装 / 运行时可见性纳入 verifier：** CANN Ops 包型号、容器基础镜像、非 root 权限和多 Rank 设备状态均应成为环境预检项。

## 1. P0 深挖：RedRSI-Serve

### 1.1 项目为什么值得优先研究

RedRSI-Serve 将自己定位为生产推理服务的 Infra RSI 系统。根据其仓库 README 和代码架构文档，系统由四个主要子系统构成：

1. **Multi-Agent Workflow：** 多个领域 Agent 并行分析不同类型的瓶颈；外层流程再根据优化轨迹调整 Agent 组合、工作流和经验。
2. **Zero-Trust Governance：** 用数据契约、写入 ACL、AST 检查和修改边界限制候选代码的影响范围。
3. **Verification Scheduler：** 调度不同耗时的验证任务，减少 CPU 编译、设备测试之间的等待。
4. **RSI-Adapted Serving Runtime：** 将候选修改映射到不同级别的热更新路径，降低每轮验证成本。

它不只是“Agent 生成 Kernel”。它试图优化的是**整个推理服务的迭代速度**：候选生成得再快，如果每次验证都要冷启动、重新加载权重、重新编译和重建 Graph，RSI 的有效迭代次数仍然会被验证开销限制。

### 1.2 先看系统架构，而不是先跑一键脚本

~~~mermaid
flowchart TB
    U["优化目标 / SLA / 资源预算"] --> C["控制面：任务与实验状态"]
    C --> A["多 Agent 工作流"]
    A --> P["候选修改与隔离 Worktree"]
    P --> G["治理层：契约 / ACL / AST 边界"]
    G --> S["验证任务调度器"]
    S --> R["RSI Serving Runtime"]
    R --> N["NVIDIA：SGLang / vLLM"]
    R --> H["昇腾：vLLM-Ascend"]
    N --> E["正确性、数值保真、性能与稳定性验证"]
    H --> E
    E --> D{"候选是否满足门禁与目标？"}
    D -->|"通过"| L["接受 Patch / 更新最佳版本"]
    D -->|"失败"| X["拒绝 / 回滚 / 记录失败证据"]
    L --> M["实验账本与硬件范围知识库"]
    X --> M
    M --> A
~~~

*图 1：根据 RedRSI-Serve 的公开代码架构归纳。图中是职责关系，不表示每个步骤都由独立进程或独立 Agent 承担。*

**读图重点：** Agent 不直接把修改发布到线上。它提出候选；治理层约束可修改范围；调度器决定何时使用设备验证；Runtime 执行候选切换；门禁根据证据决定接受或回滚。这个边界决定了系统是否可控。

### 1.3 最值得研究的机制：双循环与三层热更新

**双循环（Dual-Loop）**

| 循环 | 优化对象 | 主要动作 | 关键问题 |
|---|---|---|---|
| 内层执行循环 | 当前推理服务 | 多个领域 Agent 并行分析、修改、验证 | 如何避免 Agent 重复劳动、资源争抢和互相覆盖？ |
| 外层进化循环 | 优化工作流本身 | 分析历史轨迹，增删 Agent、调整步骤、沉淀经验 | 如何证明工作流变好，而不是只对某次任务过拟合？ |

外层循环很关键：如果系统只会反复调用固定 Agent，它更像自动化优化流水线；只有当系统能基于历史实验改进“如何优化”，才真正触及 RSI 的递归改进问题。但外层进化必须有版本、评测集和回滚机制，不能让 Agent 自行修改评分标准。

**三层热更新（Hot-Swap）**

| Tier | README / 代码材料描述 | 主要适用对象 | 研究时必须确认 |
|---|---|---|---|
| Tier-1 | 约 1 秒级策略刷新 | 调度策略、低风险运行时策略 | 是否只更新策略状态？是否影响在途请求？ |
| Tier-2 | 约 10 秒级代码与 Graph 切换 | 代码、Kernel 绑定、Graph 相关变更 | 多 Rank 是否原子切换？Graph 和缓存如何失效与重建？ |
| Tier-3 | 约 30 秒级、利用驻留缓存的重启/切换路径 | 更深层的运行时或权重/编译产物变更 | 哪些数据真正驻留？是否有完整回退路径？ |

这些时间是**项目材料给出的近似设计/实验描述**，不能直接视为所有模型、硬件和修改类型的固定耗时。尤其 Tier-3 不是“零成本热更新”：进程生命周期、设备同步、权重状态、Graph 兼容性仍然需要验证。

### 1.4 代码入口：从架构图落到真实实现

RedRSI-Serve 的 docs/ARCHITECTURE.md 给出了清晰的包结构。建议按下面顺序阅读：

| 顺序 | 代码入口 | 重点看什么 | 要回答的问题 |
|---|---|---|---|
| 1 | [docs/ARCHITECTURE.md](https://github.com/redai-studio/RedRSI-Serve/blob/main/docs/ARCHITECTURE.md) | 模块边界和依赖关系 | 哪些模块属于治理、Agent 编排、Runtime？ |
| 2 | redrsi_serve/governance/ | contracts.py、sandbox.py、roofline.py | Agent 的写权限如何限制？修改对象如何分类？ |
| 3 | redrsi_serve/orchestration/ | scheduler.py、team.py、workflow_helpers.py | Agent 如何分工？验证任务如何排队？ |
| 4 | redrsi_serve/runtime/ | hotswap.py、evaluation.py、profiling.py | 修改如何应用、数值门禁如何执行、Profile 如何归因？ |
| 5 | workflow_evolution.py / outer_evolution.py | 动态增删 Agent、轨迹审计、知识蒸馏 | 外层循环如何改变下一轮优化策略？ |
| 6 | engine_taxonomy.py、vllm_worker_extension.py、sglang_hot_hook.py | 修改类型分类和引擎接入点 | 不同 Engine 的热更新边界在哪里？ |
| 7 | [AGENTS.md](https://github.com/redai-studio/RedRSI-Serve/blob/main/AGENTS.md) | 复现状态机和硬约束 | 项目要求怎样做环境检查、运行和结果验收？ |

**建议先读源码，不要先执行自动优化。** 先搞清楚 sandbox 允许修改什么、evaluation 如何判定 lossless、hotswap 对各类修改走哪条路径，再决定是否在真实设备上运行。

### 1.5 NVIDIA 与昇腾：相同控制逻辑，不同执行边界

RedRSI-Serve 的仓库公开列出三类 Hot-Swap Engine 包：SGLang、vLLM、vLLM-Ascend。代码入口包括 SGLang 的 ZMQ Hook、vLLM 的 Worker Extension，以及 vLLM-Ascend 的 ACL Graph / Triton-Ascend 相关适配。

| 维度 | NVIDIA GPU | 昇腾 NPU | RSI 需要解决的共同问题 |
|---|---|---|---|
| Serving 接入 | SGLang、vLLM | vLLM-Ascend | 如何对不同 Engine 暴露统一的候选应用与验证接口？ |
| Worker / 控制通道 | SGLang Hook、vLLM Worker Extension | vLLM-Ascend Worker Extension / Runtime 适配 | 多 Worker、多 Rank 如何一致切换？ |
| Graph | CUDA Graph 相关包装与重捕获 | ACL Graph 相关包装与 Graph Pool 重建 | 变更后 Graph 何时失效、如何重建、如何回滚？ |
| Kernel 绑定 | CUDA / Triton 等实现路径 | CANN / Triton-Ascend 等实现路径 | Kernel 替换如何保证 ABI、shape、dtype 与数值语义？ |
| 缓存 | CUDA IPC / 编译产物等 | CANN StaticKernel / NPU 侧缓存 | 缓存键是否包含硬件、编译器、shape 和代码版本？ |
| 验证 | GPU 端数值和性能门禁 | NPU 端数值和性能门禁 | 是否采用同一验收协议，还是存在后端特有容差？ |

**关键判断：跨平台不等于底层实现相同。** 更合理的架构是共享 RSI 控制面、实验协议、候选账本和质量门禁；底层 Engine Hook、Graph 生命周期、Kernel 编译和设备缓存按后端分别实现。

这也是本专题后续最值得做的验证：同一个优化任务在 NVIDIA 和昇腾上，哪些部分可以复用，哪些必须写成 Backend Adapter？

### 1.6 项目报告中的性能数字应该怎样读

项目 README 报告了多组结果，例如 H800 场景的在线吞吐提升、910C 场景的 Serving 提升，以及 950DT 多模态长周期演进结果。这里不把这些数字直接写成已独立验证的事实。

读这些结果时，至少拆成四个问题：

1. **比较对象是否一致？** 是原始上游 Engine、项目 Hot-Swap Engine，还是已优化的 Scenario Release？
2. **负载是否一致？** 请求数、并发、输入/输出长度、到达方式、上下文分布是否一致？
3. **指标是否同口径？** Online TPS、Batch TPS、QPS、设备忙碌率不能混为一谈。
4. **正确性是否独立验证？** 是否使用独立 verifier、固定黄金输出、数值容差和长稳测试？

特别注意：项目 README 同时展示了控制实验、批量吞吐、长周期演进等不同实验类型。它们不能直接拼成一个“跨硬件统一排行榜”。要复现某条结果，应进入对应的 engines/releases/<scenario>/，检查基线 Engine commit、Patch、启动脚本、验证脚本和工作负载定义。

**P0 阶段交付建议：** 形成一份 RedRSI-Serve 源码阅读笔记，至少回答：候选如何生成、修改边界如何执行、Tier 如何分类、热更新如何同步到各 Rank、lossless 如何计算、失败如何回滚、每次实验如何留证。

---

## 2. P1 对照：InferRSI 如何保证实验可信

[InferRSI](https://github.com/InferMatrixLab/InferRSI) 的定位与 RedRSI-Serve 不同。它更适合作为 RSI 实验协议和 Harness 的参照，而不是拿来替代 RedRSI-Serve 的热更新 Runtime。

### 2.1 两层循环：优化系统与优化优化器

InferRSI README 当前描述了两层循环：

- **Outer loop：** Agent 对推理工作负载进行 Profile，提出引擎修改；Harness 在冻结的协议下检查质量并测量候选与基线；每轮结果用于下一轮，最终通过新进程独立复测最佳候选。
- **Inner loop：** 对比开启和关闭 Knowledge 的配对实验，衡量知识库是否真的帮助 Agent 提高优化效果；经过审查的结果再沉淀到知识库。

其价值在于将“Agent 说自己优化成功”转换成“固定实验协议下的测量结果”。

### 2.2 当前值得关注的能力

| 模块 | 公开材料体现的能力 | 对本研究的价值 |
|---|---|---|
| Harness | 冻结实验输入、预算、轮次、门禁和结果 | 防止每轮实验条件漂移 |
| Benchmark | 封装任务、测量方法和接受规则 | 将不同优化任务标准化 |
| Knowledge | 来源可追溯的经验、测量和实现笔记 | 判断经验复用是否提升优化质量 |
| Evaluator | 检查每轮候选并做最终独立复测 | 降低候选 Agent 自评偏差 |
| Dashboard | 对照基线和候选 Profile，回溯实验记录 | 便于工程师审查证据 |

InferRSI 当前 README 列出的 Backend 包括 CPU、CUDA、ROCm、Ascend 和 MLX。**Backend 被列出不等于所有任务、模型、Engine 和设备组合都已验证**，需要按具体任务执行 readiness probe 和目标设备验证。

### 2.3 建议重点检查的入口

- [README / How It Works](https://github.com/InferMatrixLab/InferRSI)：理解 outer / inner loop 和 Quickstart。
- [Modular Architecture](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/architecture.md)：理解 Apps、Harness、Benchmark、Knowledge 的职责边界。
- [Benchmark Tasks](https://github.com/InferMatrixLab/InferRSI/tree/main/benchmark)：检查任务协议、评测规则和后端要求。
- [Harness](https://github.com/InferMatrixLab/InferRSI/tree/main/harness)：检查预算、轮次状态、候选执行和最终复测。

**对 RedRSI-Serve 的补充价值：** 不要只研究如何加速热更新，也要借鉴 InferRSI 对冻结协议、独立复测和 Knowledge Ablation 的强调。快速迭代与可信验证必须同时成立。

---

## 3. P2 对照：ARSI 与 Apple Benchmark 分别解决什么问题

### 3.1 ARSI：把 RSI 能力做成可组合框架

[ARSI](https://github.com/ARSI-LAB/ARSI) 的核心抽象是：

| 抽象 | 职责 | 在推理优化中的对应物 |
|---|---|---|
| Application | 定义优化对象、允许修改范围、候选初始化与实例生命周期 | vLLM / SGLang / vLLM-Ascend 或某个 Kernel |
| Policy | 编排步骤、条件、循环与停止规则 | 参数搜索、Kernel 搜索、引擎代码优化策略 |
| Plugin | 实现提议、评估、选择、Memory、Reflection 等能力 | Agent、Profiler、Benchmark、Selector |
| Recipe | 绑定 Application、Policy、插件配置和预算 | 一个可复现的推理优化实验配方 |

它的价值在于把“优化什么”和“怎么优化”分离：同一个 RSI Core 可以通过不同 Recipe 运行不同任务。项目 README 也列出推理参数优化、Triton-Ascend / Ascend C 算子优化等策略。

**研究问题：** 如果内部需要同时优化 NVIDIA 与昇腾，Application 是否能表达统一的任务接口，同时把 Backend 专属实现放到 Plugin？Policy 是否能复用而不掩盖后端差异？

### 3.2 Apple RSI-Inference Bench：把 Agent 放进真实工程考试

[Apple RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench) 是长周期 Benchmark，不是通用 RSI Runtime。

当前 README 描述了 37 个任务，分为三类：

| 任务轨道 | 任务数 | 测试目标 | 评分方向 |
|---|---:|---|---|
| Day-0 Model Support | 10 | 让新模型能够在生产 Engine 上运行 | Pass@1 |
| Inference Optimization | 20 | 优化已支持模型的推理性能 | 相对基线 speedup |
| Regression Fix | 7 | 修复 Engine 变更引入的性能回退 | 相对基线 speedup |

其测试环境以 vLLM / SGLang 和 H100 / B200 GPU 为主，Agent 在固定时间预算内修改真实 Engine，再由独立 verifier 构建、部署和测量。**不能据此声称它原生支持昇腾。**

它对昇腾研究的价值是评测方法：可以借鉴 Day-0 适配、性能优化、回归修复三类任务设计，另行构建 Ascend 任务集，而不是直接移植或外推其 GPU 分数。

---

## 4. 把四个项目放在同一张技术地图上

~~~mermaid
flowchart LR
    A["RedRSI-Serve<br/>多 Agent + Serving Runtime"] --> O["候选生成与系统修改"]
    B["ARSI<br/>Application / Policy / Plugin / Recipe"] --> O
    O --> H["Harness：冻结协议、预算、隔离执行"]
    C["InferRSI<br/>实验管理、质量门禁、独立复测"] --> H
    H --> V["独立验证器 / Benchmark"]
    D["Apple RSI-Inference Bench<br/>任务集与评分协议"] --> V
    V --> K["证据、知识、回归集"]
    K --> A
    K --> B
~~~

*图 2：四个项目的互补关系，是研究者可以组合借鉴的能力地图，不代表它们之间存在官方集成。*

| 能力 | RedRSI-Serve | InferRSI | ARSI | Apple Benchmark |
|---|---|---|---|---|
| 多 Agent / 工作流 | 核心能力 | 对接外部 Agent | Policy / Plugin 可组合 | 被测 Agent |
| Serving Runtime 热更新 | **核心特色** | 非主要定位 | 由 Application / Plugin 实现 | 不负责 |
| 实验冻结与门禁 | 有项目内实现 | **核心特色** | 由 Evaluator / Plugin 组合 | **固定评测协议** |
| Knowledge / 经验复用 | 硬件范围经验库 | **Knowledge + 配对实验** | Memory 插件 | 非核心定位 |
| 多硬件后端 | NVIDIA、昇腾为重点案例 | README 列 CUDA、ROCm、Ascend 等 Backend | 通过 Application / Plugin 扩展 | 主要是 H100 / B200 |
| 最适合回答 | 如何在 Serving 中快速迭代？ | 如何证明实验可信？ | 如何抽象成通用框架？ | 如何衡量 Agent 工程能力？ |

---

## 5. NVIDIA 与昇腾的 RSI 研究方法

本节不做通用硬件知识介绍，只讨论 RSI 如何在两个生态中获得证据、选择修改点并完成验证。

### 5.1 统一的是实验协议，不是底层实现

建议将一个优化任务拆成三层：

1. **公共任务层：** 模型、输入输出分布、并发、SLA、验收标准、候选预算。
2. **Backend Adapter 层：** 负责连接不同 Engine、Profile 格式、构建方式、设备运行与热更新接口。
3. **硬件执行层：** NVIDIA 或昇腾实际执行候选，输出设备 Trace、算子耗时、通信与资源数据。

~~~mermaid
flowchart TB
    T["统一任务定义<br/>模型 / Workload / SLA / 预算"] --> P["RSI Policy 与 Agent"]
    P --> A["Backend Adapter"]
    A --> N["NVIDIA Adapter"]
    A --> H["Ascend Adapter"]
    N --> NE["SGLang / vLLM<br/>CUDA / CUDA Graph"]
    H --> HE["vLLM-Ascend<br/>CANN / ACL Graph"]
    NE --> NV["Nsight / Engine Metrics / Benchmark"]
    HE --> HV["msprof / Engine Metrics / Benchmark"]
    NV --> R["统一实验账本与验收协议"]
    HV --> R
~~~

*图 3：建议采用的跨硬件 RSI 适配架构。它是工程设计建议，不是现有开源项目的完整实现图。*

### 5.2 按相同瓶颈类别做横向对照

| 优化对象 | NVIDIA 侧观测 / 修改入口 | 昇腾侧观测 / 修改入口 | RSI 的验证重点 |
|---|---|---|---|
| 调度与 Batch | Engine Scheduler、请求队列、Batch 形成 | vLLM-Ascend Scheduler / Worker 路径 | 相同请求集下排队时间、吞吐和尾延迟 |
| Attention / KV | CUDA Kernel、Attention Backend、KV Block | Ascend Attention Backend、CANN 算子、KV Block | shape 覆盖、数值误差、访存与端到端 TPOT |
| Graph / Launch | CUDA Graph、Kernel Launch、Graph Cache | ACL Graph、Graph Pool、CANN Runtime | 捕获/重建成本、Graph 命中率、切换连续性 |
| 并行通信 | NCCL、NVLink / NVSwitch、跨节点网络 | HCCL、灵衢 / RoCE 等互联 | 通信等待占比、Rank 同步、扩展效率 |
| Kernel 优化 | CUDA、Triton、CUTLASS 等 | CANN、Ascend C、CATLASS、TileLang-Ascend 等 | 单算子正确性 + 引擎端到端收益 |
| 性能归因 | Nsight Systems / Compute、Engine Metrics | msprof、MindStudio、Engine Metrics | Profile 能否形成可验证、可重复的瓶颈假设 |

这里列出的是典型工具与实现入口，不意味着 RedRSI-Serve 已对表中每一种工具、芯片和 Engine 组合提供现成集成。

### 5.3 一个跨平台优化任务应如何设计

以“降低 Decode 阶段 TPOT”为例：

- **任务定义固定：** 同一模型版本、精度、Tokenizer、输入输出长度分布、并发和 SLA。
- **先采集基线：** 记录 TPOT 分布、Output TPS、排队时间、KV 使用情况、设备利用率和关键算子 Trace。
- **形成可证伪假设：** 例如瓶颈在 Attention Kernel、KV 访存、调度空洞或 TP 通信；每轮只验证一个主要假设。
- **Backend 分别执行：** NVIDIA 与昇腾可以选择不同 Kernel 或 Runtime 修改，但必须遵循同一任务定义和验收规则。
- **统一判定：** 正确性、质量、TPOT、吞吐、P95/P99、错误率和资源占用全部进入结果账本。
- **避免错误归因：** 某个后端的 Kernel 加速，不等于另一个后端也能获得同样收益；单算子收益也不等于服务收益。

---

## 6. RSI 的验收协议：什么情况下才算“真的变好了”

RSI 系统最危险的失败模式，不是找不到优化，而是**把不可比较的实验、错误输出或偶然波动当成优化成果**。

### 6.1 每轮实验必须冻结的输入

| 类别 | 必须记录 |
|---|---|
| 模型 | 模型仓库 / 权重版本、Tokenizer、精度、量化方式 |
| 硬件 | 芯片型号、卡数、节点数、互联拓扑、设备健康状态 |
| 软件 | OS、驱动、固件、CUDA 或 CANN、PyTorch、Engine、算子库版本 |
| 负载 | 请求集、输入/输出长度分布、到达方式、并发、采样参数 |
| 服务 | TP / PP / DP / EP、Batch、KV 配置、Graph、启动参数 |
| 验收 | 正确性阈值、模型质量集、TTFT / TPOT / P95 / P99、吞吐、错误率 |
| 资源 | 设备独占情况、CPU / 内存 / HBM 状态、并发实验数量 |

### 6.2 接受候选的硬门禁

~~~mermaid
flowchart TD
    A["候选 Patch / 参数"] --> B["代码边界与构建检查"]
    B -->|失败| X["拒绝并留证"]
    B -->|通过| C["算子与模型正确性"]
    C -->|失败| X
    C -->|通过| D["固定负载性能测试"]
    D -->|SLA 越界或无可靠收益| X
    D -->|通过| E["干净进程独立复测"]
    E -->|复测不成立| X
    E -->|通过| F["长稳 / 回滚检查"]
    F -->|失败| X
    F -->|通过| G["接受候选并记录适用范围"]
~~~

### 6.3 指标口径

| 指标 | 必须说明的口径 | 常见误区 |
|---|---|---|
| TTFT | 是否包含排队；按请求还是按 Token 统计 | 只看平均值 |
| TPOT | 统计区间、是否剔除首 Token、按请求聚合方式 | 把 Decode 活跃时间和请求总时长混淆 |
| Output TPS | Token 总数 / 时间窗口；是否包含空闲时间 | 不说明分母，导致不同实验不可比 |
| QPS | 成功完成请求数 / 时间 | 把请求吞吐与 Token 吞吐混为一谈 |
| P95 / P99 | 样本范围、窗口、请求类型 | 用均值掩盖尾延迟退化 |
| 数值保真 | 对比对象、误差定义、容差、样本覆盖 | 把“没有崩溃”当作数值正确 |
| 设备利用率 | 采样方式、活跃窗口、设备侧或进程侧 | 利用率高不代表有效吞吐高 |

### 6.4 最小可采信实验报告

每个被接受的优化至少保存：

- 基线与候选的 Git commit、Patch 和完整 Diff；
- 硬件、软件、模型、负载和启动参数；
- 基线与候选原始数据，不只保存汇总值；
- 正确性、模型质量、性能、稳定性测试结果；
- Profile / Trace 和瓶颈归因；
- 独立复测记录、统计波动和接受理由；
- 失败原因、回滚方式和已知适用边界。

**没有原始证据、没有独立复测、没有适用范围的 speedup，不应进入知识库作为可复用结论。**

---

## 7. 工程落地建议：从研究 RedRSI 到形成自己的 RSI 能力

建议按风险从低到高分四个阶段推进，不建议一开始就开放 Agent 修改生产引擎或任意 Kernel。

| 阶段 | 目标 | 工作内容 | 退出条件 |
|---|---|---|---|
| **阶段 A：源码与机制验证** | 确认 RedRSI 的关键设计真实存在且可理解 | 阅读 Governance、Orchestration、Runtime；画出实际调用链；核对 Tier 分类 | 能解释候选从生成到回滚的完整路径 |
| **阶段 B：离线复现实验** | 验证实验协议和基础结果 | 选一个 NVIDIA 场景和一个昇腾场景；固定模型、负载和版本；复跑基线与候选 | 结果可重复，原始证据完整 |
| **阶段 C：受控 RSI PoC** | 让 Agent 自动完成低风险优化闭环 | 先开放参数和调度策略，再逐步开放 Engine Patch；使用隔离 Worktree 与独立 verifier | 候选可自动生成、验证、接受/拒绝和回滚 |
| **阶段 D：跨平台扩展** | 验证公共控制面与 Backend Adapter | 同一任务协议接入 NVIDIA、昇腾；对比适配成本、验证开销和收益 | 两个后端都有可复测案例，且不会混用环境结论 |

### 第一批建议做的验证任务

1. **参数级：** 在固定 SLA 下搜索 Batch / 并行 / 调度参数，建立最简单的 Agent 优化闭环。
2. **调度级：** 对请求队列或调度策略做受控修改，重点验证 Tier-1 的低风险热更新。
3. **Graph 级：** 选择一个可重复的 Graph 相关变更，测量 Tier-2 切换耗时、在途请求影响和回滚行为。
4. **Kernel 级：** 选择一个输入 shape 固定、正确性容易验证的热点算子，比较候选 Kernel 的单算子和端到端收益。
5. **知识复用：** 对比启用 / 禁用历史经验的配对实验，判断 Knowledge 是否真的提升成功率或缩短收敛时间。

### 建议的实验目录

~~~text
rsi-experiment/
├── task.yaml             # 优化目标、SLA、预算、允许修改范围
├── environment.yaml      # 硬件、驱动、CUDA/CANN、Engine 版本
├── workload.yaml         # 模型、请求集、并发、长度分布
├── baseline/
│   ├── metrics.json
│   ├── profile/
│   └── logs/
├── candidates/
│   └── <candidate-id>/
│       ├── patch.diff
│       ├── build.log
│       └── validation.json
├── final/
│   ├── independent-rerun.json
│   └── decision.md
└── artifacts/            # 原始 trace、图表、运行记录
~~~

---

## 8. 风险边界与研究中需要持续追问的问题

### 必须设置的工程边界

- Agent 只能在显式授权的代码路径和资源预算内工作，不能修改黄金参考、评测脚本或验收阈值。
- 候选必须在隔离分支 / Worktree 中构建和验证，禁止直接写生产 Engine。
- 多 Rank / 多 Worker 更新必须考虑原子性、超时、部分失败和全局回滚。
- 缓存必须有完整版本键，至少考虑硬件、编译器、Kernel、shape、dtype 和依赖版本。
- 正确性门禁和性能门禁分离；性能提升不能抵消正确性失败。
- 长周期实验必须有停止条件、设备占用上限、异常清理和可审计日志。

### RedRSI-Serve 后续最值得跟踪的 8 个问题

1. Tier-1 / 2 / 3 的分类规则是否覆盖所有实际修改类型？哪些修改必须冷重启？
2. 多 Rank 热更新如何保证原子性？部分 Rank 更新失败如何恢复？
3. 热更新期间在途请求如何处理？是否可能产生请求丢失、重复执行或尾延迟尖峰？
4. 数值保真门禁如何区分调度修改、FP 精度 Kernel 修改和非确定性算子？
5. CUDA 与 ACL Graph 的生命周期差异如何封装？是否有统一的 Runtime Contract？
6. Knowledge 的作用如何通过配对实验量化？是否存在对单一模型或硬件的过拟合？
7. Agent 生成的优化是否能在不同模型、输入 shape、并发和硬件代际之间泛化？
8. 项目报告中的性能提升，分别有多少来自搜索策略、Runtime 热更新、场景专属 Patch 和基线选择？

---

## 9. 参考资料与跟踪入口

### 核心 RSI 项目

- [RedRSI-Serve Repository](https://github.com/redai-studio/RedRSI-Serve) — P0 主研究对象；README、代码、Engine Patch 和场景 Release。
- [RedRSI-Serve Code Architecture](https://github.com/redai-studio/RedRSI-Serve/blob/main/docs/ARCHITECTURE.md) — Governance、Orchestration、Runtime 等源码结构。
- [RedRSI-Serve Agent Reproduction Protocol](https://github.com/redai-studio/RedRSI-Serve/blob/main/AGENTS.md) — 环境探测、复现步骤和结果验收。
- [RedRSI-Serve Open-Source Engines](https://github.com/redai-studio/RedRSI-Serve/tree/main/engines) — SGLang、vLLM、vLLM-Ascend 热更新实现和场景优化包。
- [RedRSI-Serve Technical Report](https://arxiv.org/abs/2612.18163) — 系统设计与项目实验报告；结果需按原始设置核验。
- [InferRSI](https://github.com/InferMatrixLab/InferRSI) — P1 实验 Harness、Benchmark、Knowledge 和独立复测。
- [InferRSI Architecture](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/architecture.md) — 模块职责和依赖边界。
- [ARSI](https://github.com/ARSI-LAB/ARSI) — P2 可插拔 RSI 框架。
- [ARSI Architecture](https://github.com/ARSI-LAB/ARSI/blob/master/docs/users/concepts/architecture.md) — Application、Plugin、Policy、Recipe 抽象。
- [Apple RSI-Inference Bench](https://github.com/apple-aiml-research/ml-rsi-inference-bench) — P2 长周期推理优化 Benchmark。

### 作为被优化对象 / 后端的项目

- [vLLM](https://github.com/vllm-project/vllm) — NVIDIA 侧主要 Serving Engine 之一。
- [SGLang](https://github.com/sgl-project/sglang) — NVIDIA 侧主要 Serving Engine 之一，也是 RedRSI-Serve 的适配对象。
- [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) — 昇腾侧主要 Serving Engine 适配对象。
- [CANN](https://www.hiascend.com/software/cann) — 昇腾软件栈；在本专题中作为 Kernel / Runtime 执行后端。
- [TileLang](https://github.com/tile-ai/tilelang) / [TileLang-Ascend](https://github.com/tile-ai/tilelang-ascend) — Kernel DSL 与 Ascend 后端研究入口。

### 2026-12-23 新增跟踪来源

- [vLLM-Ascend Release Notes](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/release_notes.html) — v0.34.0 版本线、A2/A3/950 新增能力、依赖升级与弃用项。
- [vLLM-Ascend Versioning Policy](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html) — v0.34.0rc1、v0.35.0rc1 的依赖组合；区分 release 与 main。
- [vLLM-Ascend v0.34.0 Release Feedback](https://github.com/vllm-project/vllm-ascend/issues/26812) — RC 验证信息与测试环境字段；Feedback Issue 不是稳定版发布证明。
- [vLLM-Ascend v0.34.0rc Installation](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/getting_started/installation.html) — HDK、CANN Toolkit + Ops、NNAL、TorchNPU、Triton Ascend 等组合与硬件适用范围。
- [CATLASS v2.2.0 发布说明](https://www.hiascend.com/activities/dynamic-news/815) — 2026-10-30 发布；SIMT、量化、950 HSTU 样例和精度修复。
- [CATLASS v2.2.0 源码标签](https://gitcode.com/cann/catlass/tree/v2.2.0) — 官方源码入口。
- [TileLang-Ascend Releases](https://github.com/tile-ai/tilelang-ascend/releases) — v0.1.2.000-release 与 CANN 9.3.0+ AI Core dump 等变化。
- [Ascend Conda 软件包索引](https://repo.huaweicloud.com/ascend/repos/conda/linux-64/) — 按 910B、A3、950 等型号区分的 CANN Ops 软件包版本与时间戳。

### 更新与证据维护规则

- RSI 项目本身的架构、代码、版本、任务和实验机制变化，优先级高于底层工具的普通版本更新。
- NVIDIA 与昇腾必须围绕同一优化问题持续对照，不以某一生态的单边更新代替跨平台研究。
- 项目 README 的性能数字标注为“项目方报告”；论文结果标注为“论文报告”；只有具备原始数据和独立复测的结果才能标注为“已复现”。
- 不因工具链出现新版本就扩展成泛化 AI Infra 知识库；只有当变化影响 RSI 的观测、候选生成、执行、验证或回滚时，才纳入本专题。
- 没有实质变化时不制造更新；每次更新应记录来源、变化点、影响判断和验证状态。

### 2026-12-24 新增跟踪来源

- [vLLM-Ascend v0.35.0rc1 版本矩阵](https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html) — 2026-12-22 RC 依赖组合与 main / release 分支约束。
- [vLLM-Ascend v0.35.0rc 安装指南](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/getting_started/installation.html) — A2、A3、950DT 等目标平台的 CANN 9.3.0 镜像选择。
- [vLLM-Ascend 最新 Release Notes](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/release_notes.html) — A5 镜像、MXFP4、hierarchical MC2、CANN Ops 和非 root 权限变化。
- [vLLM-Ascend Hardware FAQ](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/faqs.html) — A2 / A3 / 950PR / 950DT 范围及 Ascend 910 / 910 Pro B 未规划支持说明。
- [vLLM-Ascend v0.34.0rc1 Release Feedback](https://github.com/vllm-project/vllm-ascend/issues/23465) — DeepSeek-V4.1-Flash、Kimi-K3.1-Pro 的模型 / 产品范围及对应依赖；Issue 中的范围不等于所有组合均已独立复现。
- [TileLang v0.1.16 Releases](https://github.com/tile-ai/tilelang/releases) — 2026-11-27 Ascend 950 PTO backend 与 VMI / SIMD / AIV 能力。
- [TileLang-Ascend v0.1.2.000-release](https://github.com/tile-ai/tilelang-ascend/releases) — AI Core dump、CANN 9.3.0+ 要求及 Attention / MLA / MoE / 量化 Kernel 样例。
- [Foretoken Repository](https://github.com/shiweijiezero/foretoken) — 新发现的 RSI-friendly inference orchestration；当前 RSI / Evaluation / Profiling 标记为 In development，README 提及 NVIDIA / MetaX。
- [Foretoken License](https://github.com/shiweijiezero/foretoken/blob/main/LICENSE) — Apache-2.0。
- [InferRSI Reference Matrix](https://github.com/InferMatrixLab/InferRSI/blob/main/docs/reference-matrix.md) — 当前项目的 Ascend / MindIE-SD 等知识与技能参考矩阵。
- [ARSI Built-in Components](https://github.com/ARSI-LAB/ARSI/blob/master/docs/users/guides/built-in-components.md) — inference parameter search 与 Triton-Ascend / Ascend C operator-search 能力说明。


---

## 10. 2026-12-25 跟踪更新：实验门禁与昇腾算子后端进展

> 本节只记录本轮核验到、且会影响 RSI 优化工作流或昇腾候选执行/验证路径的变化。项目发布说明不等于本研究已独立复现。

### 10.1 本轮结论变化

1. **InferRSI v0.4.17（2026-12-23，预发布版）**增加候选多阶段正确性筛查与反作弊预检、对冻结 Ascend 原始 Kernel 的对照、KV/调度 Workload 的 Host Module Replay，以及 Agent Trace。它将“候选筛查—原始算子对照—回放—独立测量”的证据链进一步具体化。Release notes 明确声明：构建与 scaffold 检查不能证明 campaign PASS、模型质量或服务性能；相关结论仍需冻结证据和验收 Issue。**这是软件功能变化，不是性能结果。**
2. **RedRSI-Serve v1.2**在 2026-12-22 的主线提交中，将 Day-0 lossless 优化预集成到 Hot-Swap 基础引擎，涉及 Kunlun P800 XPU Graph/C++ Ops、SGLang、vLLM 与 vLLM-Ascend。候选来源因此扩展为“Agent 搜索 + 已知优化基线”；但提交标题不能证明所有后端、芯片和场景均通过数值与性能验收。
3. **ARSI**于 2026-12-24 合并 PR #147，改进结构化 Agent 结果，并让 Memory 角色聚焦相关经验。值得跟踪其是否改善经验检索与跨任务复用；目前没有足够证据将其解释为推理性能提升。
4. **vLLM-Ascend KV Pool / AscendStore**在 2026-12-25 主线提交 #27605 修复 bulk save 暂时持有 KV Block 引用导致长 Prefill 反复抢占的问题：仅当待完成保存确实可能释放 Block 时才延迟抢占。PR 给出四卡 DeepSeek-V4 DSpark 复现背景及 144 组引用组合测试，但测试说明本地 pytest 收集因缺少 NumPy 未完成；应标为提交方报告的回归测试，不视为完整端到端复测。
5. **TileLang v0.1.16**正式包含 Ascend 950 PTO backend：支持 PTO target、VMI、T.SimdVF 内自动向量化、独立 AIV 执行、共享标量存储和精确片上 Buffer 地址布局。它与 TileLang-Ascend 独立仓库的 v0.1.2.000-release 不是同一发布线。
6. **新增观察项目 flash-linear-attention-npu**。公开 README 列出 A2/A3/A5 SoC 选择、KDA/GDN 算子与 CANN 依赖门槛；它可成为 RSI 候选实现和对照基线，但本身不是 RSI Agent 或 Harness。
7. **Apple RSI-Inference Bench**于 2026-12-21 增加 Leaderboard 页面入口；README 当前描述 37 项任务，Engine 为 vLLM 20 / SGLang 17，硬件 H100 17 / B200 20。该评测仍不能外推为昇腾分数。

### 10.2 本轮项目状态与优先级

| 项目 | 本轮核验到的变化 | 对 RSI 的影响 | 状态 / 证据边界 |
|---|---|---|---|
| RedRSI-Serve | 2026-12-22 提交 3fe886c：v1.2 Day-0 lossless 优化预集成至 Kunlun、SGLang、vLLM、vLLM-Ascend Hot-Swap Base Engines | 研究已知优化如何成为初始基线，以及如何与 Agent 搜索归因隔离 | 主线提交存在；不推导所有硬件均验证 |
| InferRSI | v0.4.17，2026-12-23，Pre-release；候选多级筛查、Ascend Frozen Kernel Compare、KV/调度 Host Replay、Agent Trace | 实验协议与候选门禁价值上升，建议与 RedRSI 同步深入跟踪 | 软件变更记录；性能和 campaign PASS 仍需独立证据 |
| ARSI | 2026-12-24 合并 PR #147：结构化 Agent 结果、Memory 角色聚焦相关经验 | 研究 Agent 输出契约与经验污染控制 | 已合并；效果尚未量化 |
| Apple RSI-Inference Bench | 2026-12-21 增加 Leaderboard 页面；README 描述 37 项任务，H100/B200、vLLM/SGLang | 评测任务与排行榜可用于比较 Agent | NVIDIA GPU 评测范围；不能外推昇腾 |
| vLLM-Ascend | v0.35.0rc1 于 2026-12-22 发布；12-25 主线修复 AscendStore/KV Pool 长 Prefill 抢占 | 候选应覆盖 KV Block 生命周期、保存引用、抢占和 Graph 对可用 KV 容量的影响 | RC 与主线修复分开记录 |
| TileLang | v0.1.16 正式版含 Ascend 950 PTO backend | 950 算子候选可研究 PTO/VMI/AIV 执行模型和片上布局 | Release 说明；需按芯片和工具链复现 |
| TileLang-Ascend | 最新可核验 Release 仍为 v0.1.2.000-release；AI Core 异常 dump 要求 CANN 9.3.0+ | 增强失败诊断与 Kernel 输入留存 | 独立项目/版本线，不等同上游 PTO |
| CANN Ops / CATLASS | 上游主入口应指向 GitCode 的 cann/ops-nn、cann/ops-transformer、cann/catlass；错误 GitHub 猜测路径返回 404 | 以真实仓库、芯片专属 Ops 包和实际版本为准 | GitCode 上游；本轮未确认对应 GitHub Release |
| flash-linear-attention-npu | README 描述 A2/A3/A5 SoC 路径、KDA/GDN 算子及 CANN 依赖 | 新增线性注意力候选库和正确性基线 | 项目 README 声明；逐芯片验证仍需执行 |
| Foretoken | 仓库存在，Apache-2.0；定位为 vLLM/SGLang 集群编排、部署、评测、Profile 与 Agent RSI | 观察 Serving Cluster 层闭环如何与 Engine/Kernel RSI 衔接 | 仓库元数据最后推送 2026-11-25；未发现原生昇腾支持证据 |

**优先级建议：** RedRSI-Serve 仍为 P0；InferRSI 的实验治理能力足以维持 P1，并作为 P0 级机制对照深入跟踪；ARSI、Apple Benchmark 维持 P2。Foretoken 与 flash-linear-attention-npu 是观察项，不替代 RSI 核心框架。

### 10.3 昇腾 A2 / A3 / 910 / 950 与 CANN 边界

| 目标 | 本轮可引用的公开证据 | RSI 实验必须固定的变量 |
|---|---|---|
| A2 / 910B 产品线 | vLLM-Ascend v0.34.0 RC 的 DeepSeek-V4.1-Flash 支持范围列出 A2；InferRSI v0.4.17 增加 Ascend Frozen Original Kernel Compare | 产品 SKU、CANN/HDK、芯片专属 Ops 包、torch_npu、Triton Ascend、量化格式 |
| A3 / 910_93 产品线 | v0.34.0 RC 列出 A3；主线 #27605 的 KV Pool 问题给出 A3 环境复现 | SoC 名称、驱动/固件、KV Pool/Mooncake 组合、并行配置 |
| 经典 Ascend 910 | 本轮没有找到足以证明其与 910B/A2 或 910_93/A3 等价的支持矩阵证据 | 不得将“910”笼统等同 A2/A3；单独核验具体产品和官方矩阵 |
| Ascend 950 / 950DT / 950PR | TileLang v0.1.16 PTO backend 明确指向 Ascend 950；vLLM-Ascend v0.35.0rc1 模型支持重点为 950DT | 950 子型号、PTO/CANN Ops/编译器版本、模型与算子组合 |
| CANN Ops | 官方上游包括 GitCode 的 cann/ops-nn、cann/ops-transformer；CATLASS 使用 cann/catlass | Toolkit、芯片专属 Ops 包、算子仓 Commit、编译器、运行时和驱动一并记录 |

不能把某个模型在某个产品上的支持声明解释为该产品上的所有算子、量化、并行和 KV 功能均可用。版本化支持矩阵和模型部署指南才是准入依据。

### 10.4 新增观察项目

**flash-linear-attention-npu**（[GitHub](https://github.com/flashserve/flash-linear-attention-npu)）提供 Ascend 线性注意力 Kernel。README 列出 A2=ascend910b、A3=ascend910_93、A5=ascend950 的 SoC 选择，并描述 KDA 正反向与 GDN 融合实现。其运行与编译最低 CANN 版本有区分，不能只按一个版本号判断可用性。建议固定模型和序列长度，完成数值对照、算子级 Profile、服务级 TPOT/吞吐复测，再判断是否形成可复用优化经验。

**Foretoken**（[GitHub](https://github.com/shiweijiezero/foretoken)）是 RSI-friendly 推理集群编排项目，README 声明围绕 vLLM/SGLang 提供实例路由、自动扩缩容、部署、评测和 Profile，仓库许可证为 Apache-2.0。其最后推送时间为 2026-11-25；本轮未将其视为近期高活跃项目，也未发现可据以声称原生昇腾支持的证据。适合作为 Serving Cluster / Orchestration 层观察对象。

### 10.5 本轮建议增加的工程验证

1. **InferRSI 候选门禁复现：** 使用 v0.4.17 多阶段筛查，在同一冻结任务上比较筛查前后误收率；分别记录编译通过、算子正确、模型质量和服务性能，筛查通过不等于优化成功。
2. **Ascend 原始 Kernel 对照：** 利用 Frozen Original Kernel Compare，在 A2、A3、950 各选一个固定算子任务；记录原始算子仓 Commit、CANN Ops 包、SoC、shape/dtype 和误差分布。
3. **KV Pool / AscendStore 回归：** 复现 vLLM-Ascend #27605 的请求引用与多保存引用组合，验证仅当保存完成后确实能释放 Block 才推迟抢占；进一步测长 Prefill 端到端超时、P95/P99 和可用 KV Block。
4. **950 PTO 候选路径：** 将 TileLang v0.1.16 PTO 与现有 950 算子对照，分别测编译时间、Kernel 正确性、单算子性能和端到端收益；不要把 PTO 上游支持等同 vLLM-Ascend 已集成。
5. **线性注意力算子：** 以 flash-linear-attention-npu 的 KDA/GDN 为候选，做算子正确性、长序列稳定性和真实模型服务验证。
6. **跨层 RSI：** 将 Foretoken 的集群级调度/实例管理与 RedRSI-Serve 的 Engine/Kernel 优化分层比较，避免把请求路由收益误归因为 Kernel 加速。

### 10.6 本轮一手来源

- [RedRSI-Serve commit 3fe886c（2026-12-22）](https://github.com/redai-studio/RedRSI-Serve/commit/3fe886c99e183d4bc37497876c088717d0f8f9e3)
- [InferRSI v0.4.17 Release（2026-12-23，Pre-release）](https://github.com/InferMatrixLab/InferRSI/releases/tag/v0.4.17)
- [ARSI commit 791be8e（2026-12-24）](https://github.com/ARSI-LAB/ARSI/commit/791be8e7fb9c537e9bf19796a1db289028b24141)
- [Apple RSI-Inference Bench leaderboard commit（2026-12-21）](https://github.com/apple-aiml-research/ml-rsi-inference-bench/commit/1f2cabe7932dbe54725518496e18d18d36005a70)
- [vLLM-Ascend releases](https://github.com/vllm-project/vllm-ascend/releases)
- [vLLM-Ascend PR #27605：AscendStore/KV Pool 抢占修复](https://github.com/vllm-project/vllm-ascend/pull/27605)
- [vLLM-Ascend KV Pool / AscendStore HDK 与 CANN 兼容说明](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md)
- [TileLang v0.1.16 Release](https://github.com/tile-ai/tilelang/releases/tag/v0.1.16)
- [TileLang-Ascend releases](https://github.com/tile-ai/tilelang-ascend/releases)
- [CANN CATLASS 上游地址与 msOpProf 使用说明](https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_usage.md)
- [CANN Ops / CATLASS 第三方来源及许可证记录](https://github.com/Ascend/MindIE-SD/blob/dev/THIRD_PARTY_LICENSES.txt)
- [flash-linear-attention-npu README](https://github.com/flashserve/flash-linear-attention-npu)
- [Foretoken README 与 Apache-2.0 项目声明](https://github.com/shiweijiezero/foretoken)


---

## 2026-12-26 跟踪更新：vLLM-Ascend RC、KV Pool 正确性与 950 PTO

> **分析日期：** 2026-12-26  
> **证据边界：** 本节依据项目官方 Release、官方文档和仓库材料；本轮未执行真实 A2/A3/950 设备测试。版本兼容声明不等于本地部署验证。

### 本轮结论

本轮最有实质意义的变化集中在 vLLM-Ascend 运行时与 KV 生命周期正确性，而不是 RSI 核心框架排名变化：

1. vLLM-Ascend 已发布 v0.35.0rc1（2026-12-22），验证栈推进到上游 vLLM 0.35.0、CANN 9.3.0、PyTorch 2.13.0 / torch_npu 2.13.0 开发构建。该版本是预发布候选，不应作为稳定生产基线。
2. v0.30.0.post2（2026-12-08）是可确认的稳定 post-release：A2/A3/310P/A5 镜像使用 CANN 9.2.1；A5 UBX/PCIe 镜像另有平台专属构建时间戳和 Ops 包差异。该版本修复滑动窗口模型在 chunked prefill 下的 KV Pool slot 发布问题，并修正 bulk save 源块生命周期。
3. v0.34.0rc1 反馈材料列出 A2/A3 GQA INT8 KV Cache、950 HIF8 C8 KV Cache、原生 block-wise FP8，以及 RecoverSSM speculative decoding 等候选能力。它们是具体版本/硬件组合的功能声明，不可泛化到所有型号。
4. TileLang 上游 v0.1.16 已列出 Ascend 950 PTO、VMI、AIV 独立执行和片上存储布局能力；TileLang-Ascend 独立发布线可见最新 tag 为 v0.1.2.000-release，新增 AI Core 异常 dump 要求 CANN 9.3.0+。两个项目版本不可互换。

### 版本与硬件兼容性核对

| 项目 / 版本 | 官方材料可确认的组合 | 对 RSI 的意义 | 证据边界 |
|---|---|---|---|
| vLLM-Ascend v0.35.0rc1（12-22） | 上游 vLLM 0.35.0；CANN 9.3.0；PyTorch 2.13.0；torch_npu 2.13.0.post1 开发构建；面向 950DT 的模型驱动优化 | 将候选搜索扩展到新模型路径、KV Cache、稀疏注意力和新运行时组合 | RC；按 Release 对应硬件和模型指南核验，非稳定版 |
| vLLM-Ascend v0.30.0.post2（12-08） | vLLM 0.30.0；CANN 9.2.1；torch_npu 2.10.0.post7；Triton Ascend 3.6.0.post2；A2/A3/310P/A5 镜像，A5 另有平台专属 CANN 镜像 | 可作为与 RC 分离的稳定比较基线；KV Pool 修复适合作为 RSI 回归任务 | 镜像与平台专属 Ops 包不能仅凭主版本号视为完全相同 |
| vLLM-Ascend v0.34.0rc1 反馈材料 | A2/A3 GQA INT8 KV Cache；950 HIF8 C8 KV Cache、native block-wise FP8；CANN 9.3.0 开发栈 | 适合建立按芯片/精度/Cache 格式划分的候选矩阵 | Release feedback / RC 证据；须以最终 tag、release notes 和设备测试确认 |
| TileLang v0.1.16（11-27） | Ascend 950 PTO backend、target=pto、VMI、AIV、SS storage、精确片上 buffer placement | 为 950 Kernel Agent 提供更明确的生成和调优目标 | 上游项目发布说明；不代表 A2/A3 支持同一 PTO 路径 |
| TileLang-Ascend v0.1.2.000-release | AI Core 异常 dump；要求 CANN 9.3.0+ | 为 Kernel 候选失败提供设备侧输入证据，改善失败归因 | 独立发布线；不能与 TileLang 上游版本混用 |

官方安装指南列出 A2、A3、310P、950DT 的 CANN 9.3.0 容器镜像标签。镜像包含对应目标硬件的 Toolkit、算子包和 NNAL；部署记录应保留完整镜像 tag，而不是只记录 CANN 9.3.0。本轮来源没有证明经典 Ascend 910、910B、910C 与 A2/A3 的兼容性完全等价，必须按产品型号和 SoC 分开验证。

### 新增 RSI 回归任务：KV Pool 生命周期与外部 KV 同步加载

v0.30.0.post2 官方 Release Notes 明确记录两类修复：

- 滑动窗口模型在 chunked prefill 期间，不再以历史 key 发布已释放的滑动窗口 slot；bulk save 的源 block 保持存活，直到所有 worker 完成读取。
- balance / dyntra load-balancing scheduler 传播 has_sync_kv_loads，避免 layerwise loading 场景下同步 external KV load 被推迟到 forward 之后。

建议把它们转化为确定性 RSI Benchmark：

1. 固定滑动窗口长度、chunk size、并发请求与 KV Pool 容量，构造 slot 释放后立即复用的压力序列。
2. 并发执行 bulk save 与 worker read，检查引用计数、释放时机和历史 key 是否可见。
3. 在 balance / dyntra 调度器下启用 layerwise external KV loading，记录 load 完成时刻与 forward 开始时刻。
4. 除功能正确性外，测量抢占次数、KV block 重用率、保存等待时间、TPOT/P99 和服务错误率。
5. 将固定种子、请求轨迹、日志和失败 trace 纳入回归集；候选优化必须在干净进程中独立复测。

以上是从官方修复行为推导出的测试设计，不是本轮已经执行的实测结果。

### 对项目优先级的影响

| 项目 | 本轮判断 | 调整 |
|---|---|---|
| RedRSI-Serve | 仍是多 Agent + Hot-Swap Serving Runtime 的核心研究对象 | P0 不变 |
| InferRSI | 仍是冻结实验协议、候选验证和独立复测的重要参照 | P1 不变 |
| ARSI | 仍适合作为 Policy / Plugin / Memory 抽象参考 | P2 不变 |
| Apple RSI-Inference Bench | 仍是长周期工程任务评测参考；当前公开任务主要基于 NVIDIA H100/B200 | P2 不变 |
| vLLM-Ascend | 本轮最重要的后端变化源；应把 KV 生命周期、外部 KV 同步加载和版本矩阵加入任务集 | 后端验证重点，不等同于 RSI 框架 |
| TileLang / TileLang-Ascend | 950 PTO 与 AI Core dump 增强 Kernel Agent 的候选生成和失败诊断能力 | 算子后端重点跟踪 |

本轮没有找到足以改变 RedRSI-Serve、InferRSI、ARSI、Apple Benchmark 核心排序的新 RSI 框架，也没有将单一设备性能数据外推为跨硬件结论。

### 更新后的落地建议

- **基线分层：** 同时维护稳定基线（如 v0.30.0.post2 对应镜像）和实验候选基线（v0.35.0rc1），不得将两者结果直接混算。
- **硬件矩阵：** 至少区分 A2、A3、950DT；记录完整 CANN 镜像 tag、Ops 包、torch_npu、Triton Ascend、vLLM 与 vLLM-Ascend commit。经典 910 / 910B / 910C 需独立确认，不从产品系列名称推断兼容。
- **RSI 候选类型：** 增加 KV slot 生命周期、KV Pool 引用计数、external KV load 调度、GQA INT8 / HIF8 Cache、PTO Kernel 生成与 AI Core dump 诊断等任务类别。
- **验收协议：** 将功能正确性、数值保真、性能、长稳和回滚分开门禁；KV 生命周期类问题加入并发/时序压力测试，不能只跑静态单请求。
- **版本复现：** RC 只进入隔离实验环境；升级前用固定工作负载比较稳定版与 RC，保留原始 trace 和镜像 digest。

### 本轮一手来源

- [vLLM-Ascend Releases：v0.35.0rc1（2026-12-22）及历史版本](https://github.com/vllm-project/vllm-ascend/releases)
- [vLLM-Ascend v0.30.0.post2 Release Notes（2026-12-08）](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/release_notes.html)
- [vLLM-Ascend 官方安装指南：CANN 9.3.0 平台镜像矩阵](https://docs.vllm.ai/projects/ascend/en/main/getting_started/installation.html)
- [vLLM-Ascend v0.34.0 Release Feedback：A2/A3 与 950 KV Cache / FP8 能力](https://github.com/vllm-project/vllm-ascend/issues/26812)
- [TileLang v0.1.16 Releases：Ascend 950 PTO / VMI](https://github.com/tile-ai/tilelang/releases/tag/v0.1.16)
- [TileLang-Ascend Releases：v0.1.2.000-release](https://github.com/tile-ai/tilelang-ascend/releases/tag/v0.1.2.000-release)
- [CATLASS v2.2.0 官方发布说明（2026-10-30）](https://www.hiascend.com/activities/dynamic-news/815)
- [RedRSI-Serve 官方仓库](https://github.com/redai-studio/RedRSI-Serve)
- [Apple RSI-Inference Bench 官方仓库与 License](https://github.com/apple-aiml-research/ml-rsi-inference-bench)

## 2026-12-27 跟踪更新：RSI 原生引擎 RSInfer 与 InferRSI 多级筛选

**结论：新增 RSInfer 为 P1 架构对照，RedRSI-Serve 仍为昇腾 + NVIDIA 的 P0 主线。** RSInfer 的论文初版发表于 12 月 3 日、v3 于 12 月 11 日修订，本轮首次纳入专题，并非今日发布。

### RSInfer：从适配既有引擎转向原生可变更引擎

[RSInfer](https://github.com/open-agent-infra/RSInfer)（Apache-2.0）公开 README 描述独立 Serving Engine、微内核和模块化包机制。与 RedRSI-Serve 对既有引擎增加热更新能力不同，RSInfer 将权重、KV Pool、通信器等驻留状态与可重载的调度、模型和 Kernel 逻辑分离，通过依赖分析确定最小变更范围、Graph 重捕获及流量排空要求，并以跨 Rank 事务控制提交与回滚。

~~~mermaid
flowchart LR
    A["候选代码 / 配置"] --> B["core.deps 依赖分析"]
    B --> C["Action Ladder 变更级别"]
    C --> D["Prepare / 编译"]
    D --> E["跨 Rank 提交或回滚"]
    E --> F["Logic Units 重载"]
    S["State Units：权重 / KV / 通信器"] --> F
    F --> V["独立冷启动验收"]
    classDef control fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef state fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef verify fill:#fef3c7,stroke:#d97706,color:#78350f
    class A,B,C,D,E control
    class S,F state
    class V verify
~~~

图：依据项目 README 和论文归纳的逻辑关系；状态是否保留取决于变更类型，不表示所有修改均可无损热切换。

| 对照维度 | RedRSI-Serve | RSInfer |
|---|---|---|
| 引擎路线 | 适配 SGLang / vLLM / vLLM-Ascend | 独立微内核与模块包 |
| 变更决策 | 三层 Hot-Swap | 依赖图与七级 Action Ladder |
| 状态管理 | 驻留权重及编译缓存 | 显式 State / Logic Unit 契约 |
| 验收研究重点 | 多 Agent 调度、数值门禁 | 事务一致性、版本身份、冷启动复测 |
| 昇腾证据 | 910C / 950DT 项目案例 | 本轮未找到 A2/A3/910/950 CANN 原生适配证据 |

项目论文报告单 GPU 修改耗时 1.00–2.22 秒、四 GPU Graph 重载中位数 5.18 秒；这些是作者实验，不是本研究实测，也不是 TPOT。公开包目录包含 ds1017、CUDA/Triton Kernel、KV/GDN/SWA 状态与调度策略；不能因存在 TileLang 包就推断支持 NPU。包的第三方许可须逐项核验。

### InferRSI v0.4.18：筛选与计量可信度

12 月 25 日发布的预发布版（9fd7758）进一步完善 S0 静态精度检查（#1850）、MindIE S1 仿真与 S3 短测（#1886）、量化任务预测与热点短测（#1899）、S4 请求矩阵（#1875）及自适应采样和稳定前缀复核（#1911）。同时要求吞吐与保留窗口计数器核对（#1892），准确率与编译后的门禁核对（#1889）。这些是发布记录中的软件变化，不代表设备 campaign 已通过。

**落地建议（工程推断）：** 在 910C/A3 与 950DT 分别建立固定任务，先静态检查、再短测、最后真实请求矩阵和独立复测；对热更新增加 Rank 部分失败、Graph 失效、KV 状态残留与冷启动一致性测试。RSInfer 的状态/逻辑分离和事务机制可作为 ACL Graph 适配设计参考，不建议直接移植 CUDA/NCCL 实现或将 GPU 数据外推至昇腾。

### 本轮来源与核验边界

- [RSInfer 官方仓库](https://github.com/open-agent-infra/RSInfer)、[论文 v3](https://arxiv.org/abs/2612.05815)、[官方包目录](https://github.com/open-agent-infra/rsinfer-packages)。
- [InferRSI v0.4.18](https://github.com/InferMatrixLab/InferRSI/releases/tag/v0.4.18)。
- [vLLM-Ascend Releases](https://github.com/vllm-project/vllm-ascend/releases)、[兼容矩阵](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/community/versioning_policy.md)：仍可见 v0.35.0rc1，未据此调整既有稳定基线。
- [TileLang Releases](https://github.com/tile-ai/tilelang/releases)、[TileLang-Ascend Releases](https://github.com/tile-ai/tilelang-ascend/releases)：未见足以改变已有 PTO / dump 结论的新发布证据。
- [CANN ops-transformer](https://gitcode.com/cann/ops-transformer) 可读取；CATLASS、ops-nn 上游页面本轮访问失败，不能确认其最新提交或许可证变化，不更新相关结论。
- RedRSI-Serve、ARSI、Apple Benchmark 公开入口已复核；本轮未完成全部主线提交及许可证逐项复查，不将未确认变化写入结论。未运行 GPU/NPU 实验。


## 2026-12-31 跟踪更新：Triton Ascend 回归修复与昇腾算子 RSI

**结论：** Triton Ascend 3.6.0.post4 应纳入 DeepSeek 推理性能回归对照；新增 AscendLLM 作为算子技能自进化研究对象（论文证据），核心 RSI 项目优先级不变。

| 项目 | 一手证据 | 研究价值与边界 |
|---|---|---|
| Triton Ascend 3.6.0.post4 | 12 月 28 日发布，commit 4bf447f；修复 FLA 算子适配与 vLLM-Ascend DeepSeek 场景性能退化 | 已发布的软件修复说明；没有本轮独立性能数据 |
| AscendLLM | 论文 arXiv:2612.09625，采用并行搜索、CPU 仿真、NPU 验证及技能迭代 | 关注 Ascend C 生成、技能与元技能演进；论文称代码和数据将发布，尚未核验源码与许可证 |
| EvoInf | 无问芯穹 12 月 21 日官方公告，描述 12 月 17 日发布 EvoKernel、EvoInfer、EvoEngine 及昇腾 Day-0 适配 | 项目方报告，不代表三个公开仓库在所有昇腾型号均可复现；分别跟踪算子、服务、专用引擎路线 |

### Triton Ascend 3.6.0.post4 兼容边界

| 产品 | CANN 版本 |
|---|---|
| Atlas A2 / A3 | 9.0.0、9.1.0、9.2.0、9.3.0 |
| Ascend 950PR / 950DT | 9.1.0、9.2.0、9.3.0 |

发布矩阵还列出 TorchNPU 2.10.0.post8 / 2.13.0.post1、SHMEM v1.9.0、Python 3.10–3.14。矩阵不证明每个功能在每种组合均可用，经典 910 不在该表中。

### 落地建议（工程推断）

1. **冻结基线：** 在 910C/A3 与 950DT 分别固定 DeepSeek 模型、vLLM-Ascend commit、CANN Ops 包、并行配置和请求轨迹。
2. **隔离变量：** 在依赖兼容前提下对比 Triton Ascend post3/post4，记录编译结果、FLA 正确性、TTFT、TPOT、吞吐及 Profile；不能将整个软件栈升级收益归因于 Triton。
3. **技能验证：** 借鉴 AscendLLM 的技能演进设计，在独立保留任务上比较启用与禁用技能的正确率、搜索成本和性能，避免将训练任务上的收益外推到服务端。
4. **成果交付：** 分别跟踪 [EvoKernel](https://github.com/infinigence/EvoInf-EvoKernel)、[EvoInfer](https://github.com/infinigence/EvoInf-EvoInfer)、[EvoEngine](https://github.com/infinigence/EvoInf-EvoEngine) 的源码、许可证与芯片专属复现脚本；未核验组合不进入支持矩阵。

### 来源与限制

- [Triton Ascend 官方 Releases](https://github.com/triton-lang/triton-ascend/releases)
- [AscendLLM 论文](https://arxiv.org/abs/2612.09625)
- [EvoInf 官方公告（2026-12-21）](https://www.infinigence-ai.com/news-updates/271.html)

本轮未运行设备实验。CANN ops-nn、ops-transformer、CATLASS 及 InferRSI Releases 页面访问失败；其他既有项目的全部主线 Diff 与许可证未完成逐项复核，不据此认定无变化。此前待核验的 AscendRSI、KernelRank 等不在本轮直接晋升。


## 2027-01-01 跟踪更新：vLLM-Ascend rc2 与运行时回归门禁

**结论：** 2026-12-30 发布的 v0.35.0rc2（1a362d6）替代 rc1 成为本专题优先考察的 0.35 实验候选，不改变稳定生产基线或 RSI 核心项目排序。官方明确本次不新增模型。以下为发布说明证据，非独立真机复测。

### 依赖锁定

| 组件 | rc2 官方组合 |
|---|---|
| vLLM / vLLM-Ascend | 0.35.0 / 0.35.0rc2 |
| CANN 基础镜像 | 9.3.0_20261222201300 |
| ops-transformer | 9.3.0，20261217 构建，按 A2/A3/A5 选包 |
| PyTorch / torch_npu | 2.13.0+cpu / 2.13.0.post1+dev20261216 |
| Triton Ascend | 3.6.0+dev20261215 |
| Mooncake Transfer Engine NPU | 0.3.14.post1 |
| memfabric-hybrid / memcache-hybrid | 1.3.1 / 1.3.1 |
| A5 预编译算子与 JIT cache | p3，匹配上述 CANN 基础镜像 |

基础镜像和算子包的构建日期不同是官方指定组合，算子包调整涉及内存泄漏修复。不要自行对齐日期或把昨日跟踪的 Triton post4 当作 rc2 默认依赖。

### 将修复转化为 RSI 回归任务

| 官方修复 | 适用边界 | 建议验证（工程推断） |
|---|---|---|
| [#28061](https://github.com/vllm-project/vllm-ascend/pull/28061) MegaMoE 恢复必要 DP 同步 | 受影响的 A2/A3 配置 | 空输出率、逐 token 正确性、Decode TPOT |
| [#27618](https://github.com/vllm-project/vllm-ascend/pull/27618) / [#28490](https://github.com/vllm-project/vllm-ascend/pull/28490) EPLB 连接及迁移等待修复 | 受影响的 950 配置 | 连续负载下专家迁移进度、通信等待、P99 TPOT |
| [#28575](https://github.com/vllm-project/vllm-ascend/pull/28575) DeepSeek-V4.1-Flash NZ 转换保留 grouped wo_a 存储 | weight_nz_mode=2 | 冷启动首请求、HTTP 500、数值对照 |
| [#27824](https://github.com/vllm-project/vllm-ascend/pull/27824) FlashMLA 移除固定 32 核假设 | 36 核 950DT | Prefill 正确性、实际核数、TTFT |
| [#28269](https://github.com/vllm-project/vllm-ascend/pull/28269) Qwen4 MRoPE buffer 复用 | 变长 Prefill | 长稳显存曲线、OOM、不同长度交替请求 |
| [#27773](https://github.com/vllm-project/vllm-ascend/pull/27773) FlashComm1 与 PP 中间张量尺寸修复 | GLM-5.3 等相关 decoder | PP stage 交接、张量 shape、端到端正确性 |

1. **冻结环境：** 分别锁定 A2/A3 与 950DT 的镜像 digest、模型、并行参数、负载及算子包。
2. **建立对照：** rc1 与 rc2 完整栈 A/B 先验证整体回归，再在兼容前提下逐项消融；不可把整体收益归因于单个 PR。
3. **设置门禁：** 正确性、首请求、持续并发、显存长稳和专家迁移均通过后，再比较吞吐、TTFT、TPOT。
4. **保留证据：** 记录原始请求轨迹、错误日志、Profile 与实际芯片型号；经典 910 不从 A2/A3 支持推断。

来源：[vLLM-Ascend v0.35.0rc2 官方发布](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.35.0rc2)。CANN Ops/CATLASS 上游与 InferRSI Releases 本轮访问失败；未完成全部主线 diff、许可证及设备复测，不据此认定其他项目没有变化。AscendRSI 发行材料和 KernelRank 论文继续观察，未完成源码及许可核验，不晋升为已验证开源实现。
