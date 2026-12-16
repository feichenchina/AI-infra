# MFlashKV 技术分析与架构拆解

> 分析对象：MiniMax-AI/MFlashKV  
> 项目地址：https://github.com/MiniMax-AI/MFlashKV  
> 论文：https://arxiv.org/abs/2612.09588  
> 分析日期：2026-12-16  
>
> **阅读说明：** 本文区分论文描述的完整系统设计与 GitHub 已公开的代码能力。论文中的模型协同、全局缓存规划和推理运行时能力，不应默认等同于开源仓库已经完整提供的功能。具体实现状态应以当前仓库代码、README、DESIGN、API 文档和 Issues 为准。

---

## 一、MFlashKV 是什么？

MFlashKV 是一套面向稀疏注意力推理的 GPU-Driven NVMe KV Cache 访问引擎。它通过模型前瞻选择、GPU 侧缓存管理，以及 GPU 直接驱动 SSD I/O，实现 HBM 与 NVMe SSD 之间的 KV Cache 交换。

它的核心并不只是“把 KV Cache 放到 SSD”，而是改变 SSD 访问路径：

- GPU 侧提前确定需要访问的 KV Block。
- GPU 侧管理 HBM 缓存命中、缺失和 Slot 分配。
- GPU 直接参与 NVMe 队列提交与完成检查。
- 将 SSD 读取与模型中间层计算重叠，尽量隐藏 I/O 延迟。
- 通过批量 I/O 降低大量小块随机读取的固定开销。

### 1.1 两个必须区分的层次

**论文中的完整 MFlashKV 系统**包括模型前瞻选择、KV Cache Planner、SSD 存储管理、GPU-Driven I/O 和推理运行时协同。

**GitHub 开源仓库**主要开放底层 GPU 发起 NVMe 读写的传输引擎，以及独立的 GPU PureLRU 缓存管理组件。完整的推理引擎侧 KV 管理、调度和框架集成并不等同于仓库开箱即用的能力。

因此，MFlashKV 更准确的定位是：

> 一套面向高性能 KV Cache 外存访问的底层 I/O 引擎及相关 GPU 缓存组件，而不是开箱即用的通用分布式 KV Cache 平台。

---

## 二、为什么需要 MFlashKV？

长上下文、多轮 Agent 和高并发推理会持续积累历史 KV Cache。GPU HBM 容量有限，不可能无限期保存所有 Session 的完整 KV。

常见的分层存储结构是：

```text
GPU HBM
  |  容量有限、低延迟、高带宽
  v
CPU DRAM
  |  容量较大，但存在主机内存和 PCIe 传输开销
  v
NVMe SSD
     容量大、成本较低，但随机访问延迟较高
```

将 KV 放到 DRAM 可以缓解 HBM 容量压力，但主机内存容量和 CPU-GPU 数据传输仍然是限制。将 KV 放到 SSD 则面临更明显的随机 I/O 延迟问题：如果 GPU 在 Attention 即将执行时才发起读取，就可能因为等待 SSD 而停顿。

MFlashKV 主要从三个方面解决这个矛盾：

1. **减少读取量**：通过稀疏注意力的 Top-K 选择，只读取实际需要的 KV Block。
2. **提前发起读取**：通过 Lookahead Indexer 提前预测目标层需要的 KV。
3. **减少 CPU 参与**：GPU 直接驱动 I/O 队列，降低 CPU 在每次 I/O 中的调度和转发开销。

### 2.1 论文中的 I/O 延迟数据

论文报告的示例数据如下：

| 读取方式 | P50 延迟 |
|---|---:|
| 本地 SSD，QD1 | 32.3 μs |
| 远端 SSD，单次读取 | 65.6 μs |
| 远端 SSD，64 块批量读取 | 137 μs |

注意：64 块总读取时间为 137 μs，不是每块 137 μs。该数据说明批量 I/O 对降低小块随机读取的平均开销非常重要。

---

## 三、整体技术架构

可以从六个逻辑层次理解 MFlashKV：

```text
┌──────────────────────────────────────────────────────┐
│ L5 模型与推理执行层                                   │
│ Sparse Attention / Prefill / Decode / 模型 Indexer   │
├──────────────────────────────────────────────────────┤
│ L4 KV 选择与缓存规划层                                │
│ Lookahead Indexer / Top-K / Cache Planner            │
├──────────────────────────────────────────────────────┤
│ L3 GPU Cache 管理层                                   │
│ 全局 HBM Cache Pool / Hit-Miss / Slot / LRU          │
├──────────────────────────────────────────────────────┤
│ L2 I/O Engine                                         │
│ IoLink / Batch Descriptor / Submit / Finish          │
├──────────────────────────────────────────────────────┤
│ L1 GPU-Driven Transport                               │
│ CUDA / HIP / MUSA / Ascend AIV / RDMA / UDMA          │
├──────────────────────────────────────────────────────┤
│ L0 存储硬件层                                         │
│ NVMe SSD / SSD Target / NVMe SQ-CQ                   │
└──────────────────────────────────────────────────────┘
```

这是基于论文和公开代码整理的逻辑架构，不代表所有上层模块都已在开源仓库完整实现。

### 3.1 Lookahead Indexer：提前确定需要哪些 KV

普通稀疏注意力通常在当前层计算 Indexer，选择 Top-K 历史 KV Block，然后读取 KV 并执行 Attention。如果直到当前层才知道需要哪些 KV，SSD 读取就容易进入当前层的关键路径。

MFlashKV 通过模型前瞻机制提前预测目标层需要的 KV Block，使读取可以在目标层执行之前发起。

论文描述的典型时间窗口为：

[
A_L = T_{\mathrm{MoE}}^{L-2} + T_{\mathrm{Layer}}^{L-1}
]

要求：

[
T_{\mathrm{selection}} + T_{\mathrm{fetch}} \leq A_L
]

其中，选择和读取需要在目标层真正消费 KV 之前完成。论文还将选择和读取安排到不同的计算窗口中，尽量分别隐藏索引计算和数据读取时间。

**关键判断：** 这不是普通的软件预取，而是模型结构与存储系统的协同设计。它依赖模型计算图中存在可利用的前瞻窗口，不能直接假定适用于任意 Dense Transformer 或普通 MoE 模型。

### 3.2 Cache Planner：GPU 侧全局 KV 缓存管理

Cache Planner 负责把模型选择结果转化为实际的 HBM 缓存操作：

- 接收不同层、不同 Session 的 Top-K KV Block。
- 对重复 Block 去重。
- 查询 HBM Cache 是否命中。
- 命中时返回对应 HBM Slot。
- 未命中时分配新的 Slot。
- 必要时淘汰旧 Block。
- 生成 SSD Miss List，交给 I/O Engine 读取。

论文中的设计强调跨层、跨请求共享 GPU 全局缓存池，而不是每个请求或每一层独立分配固定缓存空间。这样可以根据实际访问热度动态利用 HBM 容量。

论文还描述了 Exact LRU 和 Prefill 阶段缓存预热等机制。需要注意，论文完整 Cache Planner 与开源 PureLRU 组件并不是同一个概念。

### 3.3 GPU-Driven I/O Engine：底层核心

传统路径通常是：

```text
GPU
  |
  | 请求 KV
  v
CPU Runtime / Driver
  |
  | 构造 NVMe 请求
  v
NVMe Driver
  |
  v
SSD
  |
  | 数据返回
  v
CPU Buffer
  |
  v
GPU HBM
```

MFlashKV 的目标路径是：

```text
Serving GPU
    |
    v
GPU Kernel
    |
    | 构造 NVMe Command
    v
RDMA / UDMA
    |
    v
RNIC / 设备互联
    |
    v
SSD Target SQ / CQ
    |
    v
NVMe SSD
    |
    v
Staging Buffer
    |
    v
GPU HBM Slot
```

核心差异是 GPU 直接参与队列和 I/O 操作，而不是每次 I/O 都由 CPU Runtime 逐条调度。

---

## 四、I/O Engine 底层机制

### 4.1 NVMe SQ / CQ

NVMe 有两个关键队列：

| 队列 | 全称 | 职责 |
|---|---|---|
| SQ | Submission Queue | 提交读写命令 |
| CQ | Completion Queue | 返回操作完成状态 |

传统情况下，CPU Driver 维护队列。MFlashKV 将相关队列和控制信息映射为 GPU 可访问的区域，使 GPU 能够直接参与队列操作。

论文描述的远端 Queue Pair 涉及以下区域：

1. SQ：Submission Queue。
2. CQ：Completion Queue。
3. Staging Buffer：数据暂存区。
4. SQ Tail Doorbell：提交队列尾指针。
5. CQ Head Doorbell：完成队列头指针。

GPU 通过 RDMA 写入 SQ，再更新 SQ Tail Doorbell，通知 SSD Target 执行命令。完成状态则通过 CQ 等机制反馈。

### 4.2 为什么拆成 Submit 和 Finish？

MFlashKV 将 I/O 过程拆成两个阶段：

| 阶段 | 主要操作 | 目标 |
|---|---|---|
| Submit | 构造 NVMe 命令、写 SQ、更新 Doorbell | 尽早发起 I/O |
| Finish | 检查 CQ、获取完成状态、确认数据可用 | 在消费 KV 前确认完成 |

典型并行过程：

```text
GPU Compute Stream:
Submit Kernel
    |
Layer L-2 MoE
    |
Layer L-1 Compute
    |
Finish Kernel
    |
Layer L Attention

SSD I/O:
接收请求
    |
NVMe Read
    |
数据返回 Staging Buffer
    |
完成通知
    |
KV 就绪
```

Submit 后 GPU 可以继续执行其他计算，SSD 在后台读取数据；Finish 在目标 Attention 使用数据前确认 I/O 已完成。

这有助于隐藏 SSD 延迟，也减少逐次 I/O 的 CPU 调度开销。需要注意，实际是否完全无阻塞取决于队列深度、数据依赖、设备端轮询方式和执行流编排。

### 4.3 为什么使用 4 KiB？

论文中的 MiniMax M4 使用 FP8 KV 布局示例：

[
16\ \mathrm{Tokens} \times 256\ \mathrm{Bytes} = 4096\ \mathrm{Bytes}
]

对应关系为：

```text
模型层：16 Token 的 KV 数据块
    |
缓存层：一个 HBM Cache Slot
    |
存储层：一个 4 KiB NVMe Page
```

这使模型 KV 粒度、HBM 缓存 Slot 和 SSD Page 粒度能够对齐，减少读取远超实际需求的数据。

但 4 KiB 是特定模型 KV 表示与存储访问协同后的结果，不是所有模型的通用固定值。更换 MHA、GQA、MLA、KV 精度、Head 布局或 TP 分片方式，都可能要求重新设计数据布局和 I/O 粒度。

---

## 五、KV Cache 完整生命周期

需要分别理解 Prefill 和 Decode。

### 5.1 Prefill 阶段

Prefill 的特点是计算量大，通常需要较完整的历史 KV 参与当前计算。

典型流程：

1. 新请求进入 Prefill 节点。
2. 根据 Session 历史查询已有 KV。
3. 使用 GPU I/O Engine 异步读取历史 KV。
4. 将历史 KV 加载到 Prefill HBM。
5. 执行 Prefill。
6. 新产生的 KV 异步写回 SSD。
7. 将末尾 Top-K KV 选择结果或相关缓存预热信息传递给 Decode 节点。

### 5.2 Decode 阶段

Decode 并发 Session 较多，每个 Token 可能只需要访问部分历史 KV，因此适合采用稀疏读取和 HBM 工作集缓存。

```text
Lookahead Indexer
    |
    | 预测目标层 Top-K KV Block
    v
Cache Planner
    |
    | 查询全局 HBM Cache
    v
Hit / Miss 判断
    |
    +--------------------+
    |                    |
   Hit                  Miss
    |                    |
直接返回 Slot        分配 HBM Slot
                         |
                         v
                   生成 SSD Read List
                         |
                         v
                    Submit I/O
                         |
                    SSD 读取数据
                         |
                         v
                    Finish I/O
                         |
                         v
                    KV 填充 HBM
                         |
             +-----------+
             |
             v
        Sparse Attention
             |
             v
       新 KV 异步写回 SSD
```

Decode 不必让完整历史 KV 长期驻留 HBM，而是让 HBM 保存索引和当前活跃工作集，完整历史数据保存在 SSD。

---

## 六、开源代码能力与边界

根据公开仓库的 README、DESIGN、API 文档和相关 Issue，可以按以下维度梳理：

| 组件 / 能力 | 主要职责 | 开源情况判断 |
|---|---|---|
| Batch Descriptor | I/O 请求描述、Buffer 地址、状态 | 已开放 |
| CUDA Initiator | GPU 发起 NVMe / RDMA 操作 | 已开放 |
| Ascend Initiator | AIV 发起 UDMA 操作 | 已开放 |
| HIP Initiator | AMD GPU 发起 RDMA I/O | 已开放 |
| MUSA Initiator | 摩尔线程 GPU 发起 RDMA I/O | 已开放 |
| Target Kernel Module | SSD 控制器接管、SQ/CQ 管理 | 已开放 |
| PureLRU | GPU 侧缓存索引与淘汰管理 | 已开放 |
| 完整 KV Store | 元数据、空间分配、持久化管理 | 未完整开放 |
| 完整 Cache Planner | 全局缓存规划与调度 | 未完整开放 |
| Lookahead Indexer | 模型前瞻选择和索引压缩 | 未完整开放为通用组件 |
| 推理框架集成 | vLLM / SGLang / vLLM-Ascend | 未提供完整开箱即用集成 |

具体能力以当前仓库版本为准。这里的“未完整开放”指公开仓库未提供可直接复用的完整实现，不代表项目内部不存在相关实现。

### 6.1 Batch Descriptor

Batch Descriptor 是不同设备后端共享的请求描述基础。其设计目标是让上层描述一批 I/O 请求，而由不同硬件后端完成实际执行。

关注点包括：

- 请求的块地址。
- 数据 Buffer 地址。
- 请求数量和状态。
- 请求与 IoLink 的对应关系。
- 设备侧可访问的描述信息。

### 6.2 IoLink

IoLink 可以理解为 GPU 与一个 SSD I/O Queue Pair 之间的连接对象。

应用通常需要：

1. 创建和初始化 IoLink。
2. 配置连接参数。
3. 为请求选择对应 IoLink。
4. 将请求按 Link 分组。
5. 在相应设备执行流上执行 Submit / Finish。

重要边界：IoLink 负责连接和 I/O 通路，不自动解决 KV 应该存在哪块 SSD、如何分布、如何负载均衡或如何查询全局元数据。

### 6.3 PureLRU

PureLRU 是 GPU 侧缓存管理组件，主要负责：

- 整数 Key 到物理 Slot 的映射。
- 查询 Cache Hit / Miss。
- Miss Slot 分配。
- LRU 淘汰。
- 返回被淘汰的 Key。
- 支持设备侧查询和 CUDA Graph 重放等场景。

PureLRU 只负责 Key 与 Slot 的映射和缓存元数据管理，不负责实际 KV 数据搬运。

例如，PureLRU 判断一个 KV 被淘汰并返回其 Key，并不意味着该 KV 已经写回 SSD；应用仍需组织写回 I/O。同样，Miss 对应的 Slot 被预留，也不意味着 SSD 数据已经加载完成。应用必须保证数据填充完成后才允许 Attention 消费该 Slot。

---

## 七、硬件适配与通信后端

公开仓库包含多类设备后端。不同后端的设备执行模型和通信栈并不相同：

| 硬件 | GPU 执行端 | 通信方式 / 技术栈 |
|---|---|---|
| NVIDIA | CUDA | DOCA GPUNetIO、GPUDirect RDMA、NVMe |
| AMD | HIP | ROCm XIO、RDMA |
| 摩尔线程 | MUSA | mlx5、RDMA |
| 华为昇腾 | Ascend AIV | UDMA / URMA、CANN 相关组件 |

### 7.1 NVIDIA 路线

主要涉及：

- CUDA Kernel。
- DOCA GPUNetIO。
- GPUDirect RDMA。
- NVMe SQ / CQ。

GPU 可以直接驱动 RNIC，并访问 SSD Target 暴露的队列和数据区域。仓库还包含本地 NVMe I/O 路线，具体硬件与软件要求应以对应文档为准。

### 7.2 Ascend 路线

可将其逻辑路径理解为：

```text
Ascend AIV
    |
    v
   UDMA
    |
    v
   URMA
    |
    v
CPU Target Endpoint
    |
    v
NVMe Queue
    |
    v
SSD
```

这里 AIV 执行设备侧 I/O 操作，UDMA / URMA 承担相应的数据访问与传输能力，CPU 侧负责初始化和提供 Target Endpoint 等工作。

不能把 Ascend UDMA / URMA 实现直接等同于 NVIDIA DOCA GPUNetIO。它们属于不同设备生态下的后端实现，需要分别验证能力、限制和性能。

### 7.3 对异构 Prefill / Decode 的启示

MFlashKV 的架构体现了 KV 持久化位置与实际执行计算的 GPU 可以解耦。但这不代表它已经实现通用异构 PD 调度。

例如，950PR Prefill 产生 KV、950DT Decode 消费 KV，还需要解决：

- 两端 KV 数据格式适配。
- TP / PP 分片映射。
- KV Block 标识与地址映射。
- 跨设备或跨节点传输。
- Decode HBM 缓存预热。
- 数据一致性、请求取消和故障恢复。

这些属于推理运行时和 KV 管理层的工作。

---

## 八、性能表现与适用条件

论文在 MiniMax M4 的多节点 Prefill / Decode 分离场景中进行了端到端测试。论文报告的主要结果包括：

| 指标 | 论文报告 |
|---|---:|
| 对比 Janus 的输出吞吐提升 | 1.5–1.8× |
| 对比 Janus 的 TPOT 降低 | 48–52% |
| 1,920 并发 Session 下的吞吐 | 53.8K Token/s |
| 同 Decode Batch 下相对全 HBM 吞吐 | 95.1–97.5% |
| 1,152 Session 下 SSD 读取等待占 Decode Rank 时间 | 0.8% |

这些结果说明：当模型能够提前预测 KV 访问、KV 访问足够稀疏、I/O 能够批量化，并且存在足够的计算窗口时，SSD 可以作为有效的 KV 存储层。

但不能据此推导普通 Dense Transformer 使用 SSD KV 也能获得相同表现。性能高度依赖：

- 模型是否支持有效的稀疏 KV 选择。
- Lookahead 时间窗口是否充足。
- Top-K 工作集大小。
- HBM Cache 命中率。
- SSD 随机读性能和队列深度。
- RDMA / UDMA 网络与 PCIe 拓扑。
- GPU 与 SSD 的并行度。
- I/O 是否能够被模型计算覆盖。

---

## 九、与 DeepInfer、vLLM、SGLang、Mooncake 的关系

这些项目不完全处于同一个技术层级：

| 项目 | 核心定位 | 主要解决的问题 |
|---|---|---|
| MFlashKV | GPU-Driven SSD I/O | 如何高效访问 SSD 中的 KV |
| DeepInfer | 推理执行框架 | 如何执行模型、管理计算与缓存 |
| vLLM | 推理执行框架 | Paged KV、调度和模型执行 |
| SGLang HiCache | 分层 KV Cache | HBM、DRAM、存储后端之间的缓存管理 |
| Mooncake | 分布式 KV Cache / Transfer | 跨节点 KV 传输和存储池化 |
| 3FS | 分布式文件系统 | 大规模分布式数据存储 |

建议将它们放在系统架构中不同层次理解：

```text
┌────────────────────────────────────────────┐
│ 推理执行层                                  │
│ DeepInfer / vLLM / SGLang                  │
├────────────────────────────────────────────┤
│ KV Cache Manager                           │
│ Block Manager / Prefix Hash / 生命周期     │
│ 调度 / 淘汰 / 元数据 / 迁移                │
├──────────────────────┬─────────────────────┤
│ 内存管理层            │ 存储与传输层         │
│ HBM Pool              │ MFlashKV             │
│ DRAM Pool             │ NVMe / RDMA / UDMA   │
│ GPU Cache / LRU       │ 其他存储后端         │
└──────────────────────┴─────────────────────┘
```

MFlashKV 的 SSD Target 是直接接管 NVMe Controller 的专用路径，不应将 3FS 误认为它的直接存储后端。两者可以在更大的系统中协同，但需要明确各自的数据路径和存储所有权。

---

## 十、基于 MFlashKV 建设完整 KV Cache 的工作量

如果目标是生产级通用 KV Cache 系统，不建议直接 Fork MFlashKV 后就开始接入推理框架。更合理的方式是将底层 I/O 与上层 KV 管理解耦。

以下为初步工程估算，假设复用 MFlashKV 已有传输能力，且硬件环境和基础驱动可用：

| 阶段 | 核心工作 | 预估人月 |
|---|---|---:|
| 第一阶段 | 编译部署、性能基线、I/O 接口封装 | 2–3 |
| 第二阶段 | KV Block Manager、元数据和空间管理 | 3–5 |
| 第三阶段 | GPU Cache Manager、LRU、异步读写 | 3–5 |
| 第四阶段 | 推理框架集成、调度与执行流衔接 | 4–6 |
| 第五阶段 | 多节点管理、故障恢复、PD 预热 | 5–8 |
| 第六阶段 | 性能调优、稳定性、生产化 | 4–7 |
| **合计** | **完整工程化** | **21–34 人月** |

该估算不是项目承诺，也不是对现有代码的精确审计。实际工作量取决于硬件适配范围、模型结构、框架成熟度、可靠性要求和团队对 RDMA / GPU Kernel / 推理框架的经验。

如果进一步要求 NVIDIA 与 Ascend 双硬件、异构 Prefill / Decode、多模型结构兼容、跨节点共享 KV、高可用和生产级调度，还需要额外投入。

### 10.1 最主要的工程缺口

#### A. KV Store 管理层

MFlashKV I/O Engine 解决的是：给定 SSD 块地址，如何高效读取或写入。

完整 KV Store 还需要：

- KV Block ID 与 SSD 地址映射。
- SSD 空间分配与回收。
- Prefix Hash 查询。
- 多请求共享与引用计数。
- 写入原子性和数据校验。
- Session 生命周期管理。
- 写入失败、重试和数据损坏处理。

#### B. 分布式管理层

远端 SSD 读取不等于完整分布式 KV 管理，还需要：

- SSD 节点注册与发现。
- KV Block 全局目录。
- SSD 空间分配和负载均衡。
- 故障节点检测与数据恢复。
- 数据副本和一致性策略。
- 跨节点 KV 迁移。

RDMA 解决数据访问通路，不会自动解决 KV 元数据管理。

#### C. 推理框架集成层

例如接入 vLLM，需要处理：

1. vLLM Block Manager 与 SSD Block 的映射。
2. GPU KV Cache 分配和回收。
3. KV Eviction 与异步 Writeback。
4. Cache Miss 检测和异步 Read。
5. Attention 执行前的同步依赖。
6. CUDA Graph 兼容。
7. 请求取消、抢占、重试和异常恢复。

Ascend 版本还需要考虑 CANN 执行流、AIV Kernel 和相关 Graph 机制。

---

## 十一、最终判断：MFlashKV 最值得研究什么？

我认为最值得研究的是四项技术：

| 优先级 | 技术 | 价值 |
|---|---|---|
| P0 | GPU-Driven NVMe / RDMA | 打通 GPU 到 SSD 的高性能数据通路 |
| P0 | Submit / Finish 异步 I/O | 减少 CPU 逐次参与，隐藏存储延迟 |
| P1 | GPU 全局 KV Cache Pool | 实现跨请求、跨层缓存资源共享 |
| P1 | Lookahead 与存储协同 | 从模型侧改善 SSD 访问的时间条件 |

其中，**GPU-Driven I/O Engine + Cache Planner** 是最值得优先复用和研究的组合：

- I/O Engine 解决数据如何高效搬运。
- Cache Planner 解决数据何时搬运、搬运到哪里。
- Lookahead 机制进一步解决什么时候能够提前知道需要搬运哪些数据。

MFlashKV 的底层 I/O 能力具有较强的基础设施复用价值；论文中的模型前瞻选择和全局缓存规划则更依赖特定模型与推理架构，不能直接视为通用组件。

**总体结论：MFlashKV 是一个有价值的 KV Cache 底层存储与传输技术项目，但不能将其等同于完整的分布式 KV Cache 系统。**

---

## 十二、建议的源码研究顺序

建议按以下顺序深入源码：

1. **I/O Engine 源码拆解**：IoLink、Batch Descriptor、Submit / Finish、SQ / CQ、Doorbell、Staging Buffer。
2. **PureLRU 源码拆解**：GPU Hash Table、Slot 分配、LRU 淘汰、并发访问与 CUDA Graph。
3. **完整 KV Cache 架构还原**：结合论文还原 Indexer、Cache Planner、KV Store、Prefill / Decode 的完整数据流。
4. **工程落地评估**：以 DeepInfer + MFlashKV 为基础，设计 NVIDIA / Ascend 统一 KV Cache 架构。

建议首先研究 I/O Engine，因为这是 MFlashKV 公开开放、可以直接复用的核心能力，也是后续适配国产 GPU 和异构推理系统的基础。

---

## 参考资料

- MFlashKV GitHub：https://github.com/MiniMax-AI/MFlashKV
- MFlashKV 论文：https://arxiv.org/abs/2612.09588
- MFlashKV Issue #13：https://github.com/MiniMax-AI/MFlashKV/issues/13

> 注：本文中的论文性能数据、硬件后端支持和代码开放状态应结合对应论文版本及仓库提交记录复核。尤其是开源实现范围、驱动依赖和硬件支持矩阵，可能随仓库更新而变化。
