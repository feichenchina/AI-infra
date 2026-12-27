# MFlashKV 的三种数据传输模式：从 NVMe 请求到 GPU Attention

MFlashKV 解决的核心问题是：让加速器主动发起 NVMe 读写，并把 4 KiB 数据块送到应用指定的设备内存地址。它提供 I/O 传输能力，不等于完整的 KV Cache 管理器；缓存索引、命中判断、淘汰和模型侧调度仍由上层系统负责。

先建立全局认识：三种模式最终都要让 KV 出现在 Serving GPU 可访问的 HBM 中。真正不同的是 **SSD 读出的第一落点在哪里，以及数据怎样跨越主机或节点边界**。

![MFlashKV 三种数据传输模式总览](assets/three-modes-overview.svg)

*模式 A 的 SSD DMA 目标是 Host DRAM；模式 B 是 GPU HBM 暂存区；模式 C 先落到远端暂存区，再由计算侧通过 RoCE 拉取。*

| 模式 | SSD 读出的第一落点 | 后续搬运 | 主要特点 |
|---|---|---|---|
| **A. 本地 DRAM Staging** | 本机 Host DRAM Slot | GPU 从 DRAM 读取，经 SM 搬到最终 HBM 页 | 兼容性较好；多一次 Host→GPU 搬运 |
| **B. 本地 HBM Staging** | 本机 GPU HBM Slot | GPU 再把暂存页搬到最终 HBM 页 | SSD Peer DMA 绕过 Host DRAM；仍有 staging copy |
| **C. 远端 RoCE** | SSD 所在节点的 DRAM（默认）；也可配置远端 HBM | 计算节点通过 RDMA Read 拉到本地 GPU HBM | 跨节点传输；SSD 不直接跨网络写计算 GPU |

### 三种模式的硬件与软件约束

表中把**明确的硬性要求**加粗；未加粗的内容是当前官方文档列出的参考平台、构建配置或实现依赖，不应直接理解为硬件做不到。尤其是 **x86-64：它是当前 CUDA Initiator 文档列出的平台，不足以证明 ARM64 在原理上不可行**；若要在 ARM64 上使用，需要针对 CUDA、GPU 驱动、NVMe Target 模块和相关依赖单独适配并验证，不能直接视为官方已支持。

| 约束项 | **A. DRAM Staging** | **B. HBM Staging** | **C. RoCE** |
|---|---|---|---|
| GPU 架构 | **NVIDIA Ampere（SM80）或更新** | **NVIDIA Ampere（SM80）或更新** | **NVIDIA Ampere（SM80）或更新** |
| 主机架构 / OS | 官方 CUDA Local 构建平台：Linux x86-64；ARM64 未列为该路径的官方构建平台 | 同 A | 官方 CUDA RoCE 构建平台：Linux x86-64；ARM64 未列为该路径的官方构建平台 |
| CUDA / 编译 | **CUDA Toolkit ≥ 12.2**；C++17 | **CUDA Toolkit ≥ 12.2**；C++17 | **CUDA Toolkit ≥ 12.2**；C++17 |
| NVMe / PCIe | **本地 PCIe NVMe**；[GPU 必须能访问 SSD Doorbell](doorbell-mmio-mapping.md)（BAR/MMIO 映射与 PCIe Peer MMIO 路由） | 同 A；额外要求 **SSD→GPU PCIe Peer-to-Peer DMA 必须可用** | Target 节点需有本地 NVMe；Initiator 与 Target 之间需有可用 RoCEv2 链路 |
| GPU 内存映射 | SSD payload 落在 Host DRAM，不要求 SSD 直接映射 GPU HBM | **GPU 驱动需支持 DMA-BUF 导出，Target 驱动需能导入并建立 SSD DMA 映射** | **Initiator 侧需具备 GPUDirect RDMA GPU Buffer 注册能力** |
| RDMA / NIC | 不需要 | 不需要 | **RoCEv2 NIC**；当前 CUDA 路径要求 NIC 受 DOCA GPUNetIO Verbs 支持，并依赖 libibverbs / libmlx5 |
| 额外软件 | 无额外 RDMA 软件栈要求 | 构建 `target-hbm`；加载 Target 时设置 `hbm=1`，并运行 `target_hbm` helper | DOCA 3.4、libibverbs / libmlx5 开发文件；Target 使用 verbs 传输 |
| Kernel / Headers | **Target 模块必须使用与运行 Kernel 匹配的 Build Tree / Headers** | 同 A；还需 GPU DMA-BUF 与 SSD DMA 映射驱动支持 | **Target 模块必须使用与运行 Kernel 匹配的 Build Tree / Headers**；verbs Target 使用 OFED Headers，或指定匹配的 Kernel RDMA Headers |
| Kernel 最低版本 | Exclusive 模式未声明统一最低版本 | 未声明统一最低版本 | CUDA RoCE 路径未声明统一最低版本 |
| 系统页大小 | **必须为 4096 B** | **必须为 4096 B** | **SSD Target 主机必须为 4096 B** |

**如何理解这张表：**

- **加粗项**：当前实现明确要求满足的条件，例如 GPU 架构、CUDA 最低版本、P2P/DMA-BUF 能力、Kernel Headers 匹配和 4 KiB 系统页大小。
- **未加粗项**：官方 README 当前列出的平台或实现选型，不代表其他架构在技术原理上必然不可行。例如 CUDA Local / RoCE 当前列出 x86-64；ARM64 是否可用，需要检查 CUDA 与 GPU 驱动支持、Target 模块移植和编译情况，并完成端到端验证。
- **Kernel 版本**：不要把 Shared 模式的 Linux 5.15 / 6.8 要求套用到这里的 Exclusive A/B/C。这里没有给出通用最低版本，但 Target 内核模块必须针对运行中的 Kernel 构建。
- **B 的关键不是“GPU 有 HBM”**，而是 SSD 能否经当前 PCIe 拓扑和驱动栈完成到 GPU HBM 的 Peer DMA。
- **C 的 GPUDirect RDMA 是 NIC 与 Initiator GPU 之间的能力**；SSD 仍先写入 Target 节点的暂存区，再由 Initiator 发起 RDMA Read。若 Target 暂存区选择 HBM，还需额外满足 B 的 HBM Target 条件。

> 模式 A/B 是 CUDA Local 的两种本地暂存路径；模式 C 是远端 RoCE 路径。HIP、MUSA 是不同加速器后端的实现，Ascend 950 UDMA 是另一种设备侧传输后端，不应把它们误当成上述三种模式的同一分类维度。

---

## 1. 先把模式 A 走通：一次 KV Read 从哪里开始？

先研究最容易看清楚的路径：**本地 SSD + Host DRAM Staging**。

假设模型发现第 12 层需要历史 KV 块 B，但 B 当前不在 GPU HBM 中。上层已经完成缓存查找，并为 B 预留了最终落点，例如 GPU HBM 的 Page 42。MFlashKV 接下来要做的不是计算 Attention，而是把 SSD 上的 B 安全地送到 Page 42。

这里有两个不同的地址：

- **Slot 7**：SSD 控制器可以 DMA 写入的主机 DRAM 暂存槽。
- **Page 42**：模型最终使用的 GPU HBM KV Cache 页。

它们不是同一块内存。模式 A 的完整任务是：先让 SSD 把 B 写入 Slot 7，再由 GPU 把 Slot 7 的内容复制到 Page 42。

### 模式 A 的硬件连接

![CPU、DDR DRAM、PCIe Root Complex、Switch、GPU HBM 与 SSD 的典型硬件拓扑](assets/doorbell-physical-topology.svg)

图中红线是 GPU 写 SSD BAR0 Doorbell 的控制事务，灰线是物理连接。CPU Core 不负责逐条转发 GPU 的 I/O；图示为同一 Switch 的典型拓扑，实际路由取决于服务器平台和 PCIe 配置。

### 完整演示一次 NVMe Read

![GPU、Host DRAM 和 SSD 三方交互的完整时序](assets/doorbell-control-path.svg)

**SQ 告诉 SSD 要做什么，CQ 告诉 GPU 哪些任务已经完成。** 二者都不存真正的 KV 数据。

沿图从上至下读（以单页成功 Read 的 Pipelined 路径为例）：

1. **写 SQE：** GPU 将 Read 命令写入 SQ。
2. **敲 Doorbell：** GPU 通过 PCIe MMIO 通知 SSD。
3. **取命令：** SSD 从 SQ 读取命令描述符。
4. **DMA 搬运：** SSD 将 KV 块 B 写入 Host DRAM Slot 7。
5. **回报状态：** SSD 写 CQE。
6. **检查完成：** GPU 轮询 CQ，并检查请求状态。
7. **SM Copy：** GPU 将 Slot 7 的 KV 写入 HBM Page 42。
8. **确认消费：** GPU 更新 CQ Head Doorbell。

Finish 成功且 Stream 依赖满足之后，Attention 才能消费 Page 42。默认 Fused 策略的复制与 CQ 检查可以交错，具体区别见 1.4。

### 1.1 GPU 怎样告诉 SSD“读 B，并写到 Slot 7”？

GPU 向 NVMe 控制器提交一条 Read 命令。GPU 不会把 4 KiB 数据塞进命令队列，而是提交一份命令描述，其中包含要读的逻辑块地址，以及 SSD 应该把数据 DMA 到哪里。

这份命令写入 **SQ（Submission Queue，提交队列）**。SQE（Submission Queue Entry）可以理解成一张任务单：

| SQE 中的信息 | 在示例中的含义 |
|---|---|
| Opcode | Read，读取数据 |
| CID | 23，本次请求的编号 |
| LBA / NLB | B 在 NVMe 设备上的逻辑块范围 |
| PRP | Slot 7 对应的 SSD 可访问 DMA 地址 |

**PRP 是关键。** 它告诉 SSD 控制器：读到的 payload 应该写入哪个设备可访问的 DMA 地址。不能把普通 CPU 虚拟地址或随便一个 CUDA 指针直接当成 PRP。

GPU 把 SQE 写好后，还要更新 **SQ Tail Doorbell**。Doorbell 是 SSD 控制器暴露的 MMIO 寄存器。更新它相当于通知控制器：“提交队列里有新命令了，可以来取。”

因此，SQ 和 Doorbell 解决的是**命令提交**，不是 KV 数据搬运。

### 1.2 SSD 怎样把 B 写进 DRAM？这时 CQ 又做什么？

控制器看到 Doorbell 更新后，从 SQ 取出 CID=23 的命令，解析 LBA 和 PRP，读取 NAND 中对应的数据，再通过 PCIe DMA 把 B 写到 PRP 指向的 Slot 7。

这里有两条不同的路径：

- **数据路径**：NAND → SSD Controller → PCIe DMA → Host DRAM Slot 7。
- **完成通知路径**：SSD Controller → CQE → CQ。

数据写入完成后，SSD 控制器在 **CQ（Completion Queue，完成队列）** 中写入 CQE，记录 CID=23 和执行状态。CQE 表示“23 号命令完成/失败”，不携带 B 的 4 KiB 内容。

GPU 侧轮询 CQ，找到 CID=23 的完成项并检查状态。只有对应请求成功，并满足平台要求的数据可见性与同步条件后，GPU 才能把 Slot 7 当成有效输入。

为什么 CQ 必须带 CID？因为多个 Read 可以并发执行，完成顺序不保证等于提交顺序。例如 C 先于 B 完成。GPU 必须知道哪一条请求完成，才能把正确的 Slot 与正确的最终 HBM 页对应起来。

**SQ 把“读什么、写到哪”交给 SSD；CQ 把“哪条请求完成、结果如何”交还给 GPU。真正的 KV payload 走独立 DMA 路径。**

### 1.3 CQ 报告成功后，为什么还要 GPU 再搬一次？

因为 SSD 写入的是 **Host DRAM Slot 7**，模型要访问的是 **GPU HBM Page 42**。SSD 完成 CQE 只说明第一段传输完成，不代表最终 KV Cache 页已经准备好。

模式 A 的 CUDA Local Finish 路径会启动 GPU 搬运工作：GPU 线程读取 Slot 7，把数据暂存在 SM 的 Shared Memory，再写入应用提供的 Page 42。

SM 不是 NVMe 控制器，也不是长期缓存。它是执行搬运指令的计算单元；Shared Memory 是当前线程块使用的片上临时空间。数据最终仍要写进 HBM，才能成为后续 Attention Kernel 可访问、可复用的 KV 页。

### 1.4 Fused 和 Pipelined 在这条链路里分别做什么？

它们是**读取完成策略**，不是另外两种存储模式。二者都建立在“SSD 先把数据写到 staging slot，GPU 再把数据搬到请求目标地址”这个本地传输结构上。

| Read Policy | 模式 A 中的行为 | 取舍 |
|---|---|---|
| **Fused（默认）** | 先取得一批 CQ 快照，再复制这一波的暂存 Slot，随后检查快照；重试时只复制仍未确认完成的 Slot | 把 CQ 检查与复制组织在一个完成阶段，可能对尚未完成项产生额外复制尝试 |
| **Pipelined** | 随着成功 CQE 到达，按已成功的请求逐个/分组搬运对应 Slot | 更早处理已完成页，但需要持续跟踪完成项和对应目标地址 |

无论采用哪种策略，都必须遵循请求状态和 Stream 依赖：只有请求成功、对应数据可见，应用才能消费该页。不能把“Kernel 已经提交”或“看到某个 CQE”直接等同于整个 Batch 的所有数据都可用。

---

## 2. 为什么模式 A 要经过 SM？为什么不直接 DRAM → HBM？

**DRAM 到 HBM 并非物理上必须经过 SM。** GPU Copy Engine 可以执行 Host→Device 拷贝。MFlashKV 的 CUDA Local 路径选择 SM 搬运，重点在于它已经由 GPU 侧逻辑掌握 CQ 完成状态、Slot 编号和每个请求的目标地址，可以在设备侧处理动态、离散的页映射。

例如同一批请求可能按 C、B、A 的顺序完成，但目标页分别是 81、42、9。GPU 需要把“哪个 Slot 已完成”与“哪个最终页属于它”对应起来。SM Kernel 可以直接读取设备侧请求描述符和完成状态，再按映射搬运。

代价也明确：会占用 SM 执行资源和 Shared Memory；是否比 Copy Engine 更快，取决于请求粒度、离散程度、批量提交开销、并发计算和具体 GPU。不能仅凭路径多一跳就断言它更慢，也不能把 SM 搬运说成硬件必需。

---

## 3. 为什么 B 进入 SM 后还要写回 HBM？下一轮是不是又要加载？

第一次是 I/O/搬运 Kernel：它的目标是把 B 从 staging slot 放到 Page 42。此时第 12 层的 Query（Q）可能还没准备好。即使 B 已经到达，Attention 也不一定能立即开始。

第二次是 Attention Kernel：等第 12 层 Q 就绪后，它从 HBM 的 Page 42 读取 K/V，与 Q 完成 Attention 计算。

Shared Memory 属于当前 Thread Block 的临时资源。搬运 Kernel 结束后，Shared Memory 可以释放给其他工作；后续 Attention Kernel 不能把前一个 Kernel 的 Shared Memory 当作跨 Kernel 缓存。HBM Page 42 才是两个 Kernel 之间稳定的数据交接位置。

因此，写入 HBM **不是为了把整个上下文补齐**，而是把本轮缺失且需要使用的 KV 页放到最终缓存地址。即便本轮只缺 B 这一页，也需要一个跨 Kernel 可访问的最终存放位置。

下一轮 Token 如果再次命中 Page 42，通常不需要重新从 SSD 读取 B，但新的 Attention 仍然需要读取 K/V。它可能从 HBM 读取，也可能受益于 GPU L2 Cache 命中。**免去的是 SSD 回源，不是每轮 Attention 对 KV 的逻辑访问。**

---

## 4. 模式 B、C 与模式 A 到底差在哪里？

理解模式 A 后，B、C 就不必从头再讲一遍 SQ/CQ。它们仍然需要完成 NVMe 命令提交、完成状态确认和 payload 传输；真正变化的是 staging 所在位置，以及 staging 到 Serving GPU 的后续传输方式。

### 4.1 模式 B：本地 HBM Staging——绕过 DRAM，但没有消除二次搬运

![相同物理拓扑下模式 A 与 B 的 SSD DMA 目标对比](assets/doorbell-mode-ab.svg)

模式 B 把 SSD DMA 的第一落点从 Host DRAM Slot 改成 GPU HBM Staging Slot。这样 SSD 可以在平台支持 Peer DMA 的条件下直接把数据写到 GPU 显存，省掉 Host DRAM 作为 payload 暂存区。

但要注意：**HBM Staging Slot 不是最终 KV Cache Page。** 它与应用最终页仍可能是两个不同地址，所以后续仍需 GPU 搬运/复制。它绕过的是 Host DRAM，不自动意味着消除了 staging copy。

hbm=1 需要 SSD、GPU、PCIe 拓扑、IOMMU/ACS 和驱动支持相应 peer DMA；不能仅凭 GPU 型号判断支持情况。Ampere/Ada 的 incoming DMA write ordering 还有额外同步约束，后文源码部分说明。

### 4.2 模式 C：远端 RoCE——先读到远端，再由计算侧拉回来

模式 C 面向 SSD 与 Serving GPU 不在同一节点的情况。远端 SSD 控制器仍然执行 NVMe Read，并把 payload DMA 到存储节点的 Target Slot。计算节点上的 GPU/RNIC 随后通过 RoCE 发起 RDMA Read，把远端 Slot 的数据拉到本地 GPU 注册的目标地址。

这不是“SSD 直接通过网络写到计算 GPU”。它是两个阶段：

1. 远端 NVMe：SSD → 远端 Staging Slot。
2. 跨节点取数：计算节点 → RDMA Read → 本地 GPU HBM。

远端 CQ 用于确认 SSD 侧 NVMe 请求完成；RDMA CQ/传输完成语义用于确认网络读取完成。二者属于不同设备/传输层的完成状态，不能混成一个 CQ。

---

## 5. 从三种模式回看：应该怎样选择？

| 关注点 | 模式 A：DRAM Staging | 模式 B：HBM Staging | 模式 C：RoCE |
|---|---|---|---|
| SSD DMA 第一落点 | Host DRAM | GPU HBM | 远端 DRAM / 可选 HBM |
| 是否经过 Host DRAM payload | 是 | 否 | 远端 DRAM 模式下是 |
| 后续数据搬运 | GPU SM Copy | GPU SM Copy | RDMA Read 拉到本地目标页 |
| 是否跨节点 | 否 | 否 | 是 |
| 关键硬件条件 | 本地 NVMe DMA、GPU 可访问 staging | SSD↔GPU Peer DMA | RoCE NIC、GPUDirect RDMA/注册内存 |
| 主要风险点 | Host→GPU 搬运与 SM 竞争 | Peer DMA 支持、可见性/排序 | 网络带宽、RDMA 完成与尾延迟 |

**读这篇文档时始终抓住三个问题：SSD 把数据写到了哪里？谁确认这次写入完成？谁再把它送到模型真正使用的地址？** 三种模式的差异，基本都可以沿这三个问题拆开。

---


## 6. 代码入口、后端实现边界与昇腾路径

这一节不再重复三种模式的概念图，而是从实现角度补充：队列、暂存内存和设备侧传输分别由哪些组件创建、映射和驱动。模式 A/B 的逻辑差异见前文；这里重点看 CUDA Local 的内存映射、RoCE 的远端拉取，以及 Ascend 950 的 UDMA 边界。

| 后端 | 设备侧执行者 | SSD / 远端数据暂存 | 到应用目标地址的动作 |
|---|---|---|---|
| CUDA Local | GPU Kernel / SM | 本机 DRAM 或 GPU HBM | SM Copy 到最终 HBM 页 |
| CUDA RoCE | GPU Kernel + RNIC | SSD 所在节点的 DRAM，或支持时的 HBM | RDMA Read 到本地注册的 GPU 地址 |
| Ascend 950 URMA | AIV + UDMA | Host DRAM | UDMA 到对称 HBM |

### 6.1 本地 CUDA：DRAM 与 HBM 暂存

`mflashkv_target.ko` 负责创建/借用 NVMe 队列以及 DMA 地址映射。默认 DRAM 模式中，`src/cuda/local_host.cc::map_staging()` 将队列、数据区及 Doorbell 映射成 GPU 可访问地址（`mmap`、`cudaHostRegister`、`cudaHostGetDevicePointer`）。


`hbm=1` 时，Target 导入 CUDA GPU DMA-BUF 并针对 SSD 建立 peer DMA mapping。本地客户端通过 CUDA IPC 打开该暂存内存。SQ/CQ 和数据区均可在 HBM，Doorbell 仍是 SSD 的 MMIO 寄存器。需要 SSD/GPU/PCIe 拓扑、IOMMU/ACS 和驱动支持相应 P2P。实际是否支持要验证，不能仅凭 GPU 型号判断。

源码证据（可直接阅读）：

- [local_host.cc: map_staging / open_local_link](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local_host.cc#L84-L138)
- [queue.cuh: block_command](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/queue.cuh#L38-L46)
- [target/mflashkv_target.c: hbm_map / DMA Slot 建立](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/mflashkv_target.c#L451-L525)
- [local.cuh: post_local / nvme_doorbell](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local.cuh#L42-L70)

### 6.2 远端 RoCE：两级 DMA，而不是 SSD 跨网络直接写 HBM

计算侧 GPU 维护 NIC QP（Queue Pair），通过设备侧 RDMA 操作将 NVMe SQ 命令及 Doorbell 更新送到存储节点。SSD 从本机 SQ 取命令，将数据 DMA 到预注册的 Target Slot。计算侧随后主动 RDMA Read，将数据从远端 Slot 读取到调用者注册的 GPU 地址（`address + lkey`）。远端 CPU 不需为每个请求执行软件转发。

`Fused` 默认策略把 CQ Read 与 payload Read 一起提交，可能重读未确认的页。`Pipelined` 策略先获取 CQ，再按成功项分组读取。CUDA Local 也支持这两种策略，但使用 GPU 拷贝而不是 RoCE。两者都要求最终 Finish 依赖和成功状态后才消费数据。

代码：[batch.cuh: post_roce / fetch_ready / finish_roce](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/batch.cuh)、[Target verbs MR 注册](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/transport_verbs.h)。

### 6.3 昇腾 950：AIV / UDMA

公开后端的 AIV（Vector Core）负责驱动 UDMA（设备侧 DMA 通信引擎）队列，CPU 侧 URMA Endpoint 导出 SQ、CQ、DRAM payload 和 MMIO Doorbell 段。SSD DMA 仍落在 Host DRAM，随后 UDMA 读取完成的 Slot 至注册的对称 HBM 目标页。官方示例使用两个 ACLSHMEM Rank，其中 Rank 0 拥有 Link。

[Target README 的 Ascend / URMA](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md#ascend--urma) 明确拒绝 `hbm=1`。因此建议在昇腾 950 实际验证 UDMA 路径、CPU 内存带宽、NUMA、SSD IOPS、AIV 占用。910B/910C 需要独立验证设备侧传输和队列访问能力，不能外推。

## 7. 与模型两层前瞻的关系：为什么解耦仍有意义？

`submit_batches` 提交第一波，`finish_batches` 完成该波及剩余波次。模型可利用其间独立工作覆盖 I/O 延迟，前提是正确建立 Stream/Event/Graph 依赖。两层前瞻属于 MSA2 模型机制，并非底层 I/O 自动预测功能。

![两层前瞻中的 I/O 与计算重叠时序](assets/lookahead-timeline.svg)

*时间轴为概念示意。只有当 I/O 在目标层计算开始前完成，才能完全隐藏这部分等待。*

实际关键路径应区分提前量与数据就绪时间。若 SSD/传输耗时超过可重叠计算窗口，剩余等待仍会进入 TPOT。SSD IOPS、尾延迟、HBM 命中率和每层 Miss 数是核心变量。

## 8. 优化方向与验证方法

以下是工程研究建议，不是当前 Local Backend 已实现功能。

| 方向 | 消除什么开销 | 前提与代价 |
|---|---|---|
| SSD 直接 DMA 到最终 KV Pool | Local Staging → SM → 应用 HBM 的二次搬运 | 最终池的 SSD DMA 映射、4 KiB 对齐、Slot 生命周期和可见性。不能直接拿 CUDA 指针作 PRP |
| I/O + Attention 融合 | 本轮 Miss KV 绕 HBM 的一次额外加载 | 同一执行作用域内消费、分块 Online Softmax、Hit/Miss 合并、错误处理。可能让计算资源等待高延迟 SSD |
| 批量 Copy Engine 对照 | 评估 SM 搬运资源竞争是否必要 | 动态描述符处理、离散页提交成本、与计算重叠能力 |
| Ascend UDMA 路径验证 | 避免 Host 逐请求搬运/调度 | 先验证 950 的 DRAM→HBM，再独立评估 910C。不预设 SSD P2P 支持 |

![当前实现与两种优化设想的路径对比](assets/optimization-paths.svg)

*Direct DMA 省去 staging copy；Fused Consume 尝试省去写回后再加载。两者优化目标不同，均需验证正确性与端到端收益。*

### 验证矩阵

建议固定同一 SSD、GPU/NPU、PCIe/NUMA 拓扑、4 KiB 随机读取分布及队列数量，比较：

1. CUDA Local DRAM staging vs Local HBM staging vs RoCE DRAM staging（跨机单独统计）。昇腾 950 URMA 单独作为一组。
2. Queue Depth 256/512/1024（硬件和后端支持时），每批 1/16/64/255 个页，固定随机种子。
3. Pipelined vs Fused。分别记录 payload 实际读取（含重读）及 GPU Copy 开销。
4. 有/无并行 Attention 工作负载，记录 I/O 完成延迟 P50/P95/P99、IOPS、有效 GB/s、CPU 占用、SM/AIV 活动、PCIe/RoCE/UDMA 流量与 HBM 带宽。
5. 端到端固定模型、上下文、并发和输出长度，测 TTFT、TPOT、吞吐、HBM 命中率，以及 I/O 未被覆盖的关键路径耗时。
6. 正确性：每页内容比对、CQ 错误、超时、取消、Slot 重用和并发冲突。对 Fused 不得在 Success 之前消费数据。

理论有效吞吐 = 成功完成的唯一 4 KiB 页数 × 4096 / 测量时间。不要把重读字节算作有效吞吐。以上只是验证方案，本次未执行平台实测。

### 安全复现入口

- [官方 CUDA Local 示例](https://github.com/MiniMax-AI/MFlashKV#local-ssd)：`make -j cuda-local ARCH=sm_90 DEPTH=256`，在支持的 NVIDIA 平台编译。
- [官方 Ascend 示例](https://github.com/MiniMax-AI/MFlashKV#ascend)：`make -j ascend`，需匹配 CANN、ACLSHMEM、HCCP 与 URMA 依赖。README 报告验证 CANN 9.2.0 / hcomm 9.2.2 头文件。
- [Target 配置](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md)：Exclusive 默认接管完整 Controller，Shared 为实验性 CUDA Local + DRAM 模式。
- 仅使用独立离线测试盘。先确认 SSD BDF、序列号、挂载和 Swap。原始块写入可覆盖文件内容及分区元数据，不能直接在生产业务盘执行示例。先做只读校验，停止 Link 后按官方 STOP/恢复流程操作。

## 9. 适用场景与局限

- **适用：** 稀疏 Attention 长上下文、低 HBM 命中导致容量受限、动态离散 4 KiB 读写，以及已有可覆盖 I/O 的计算窗口。
- **不一定适用：** 大块连续拷贝、Dense Attention 全量历史 KV 高频读取、短上下文/高 HBM 命中、缺乏适配硬件及安全离线 SSD 的环境。
- **建议：** 先验证设备控制 I/O 与实际数据通路，再做缓存/预取。最后按端到端 TPOT 与正确性决定是否替换搬运引擎或融合算子。

## 10. 参考资料

- [MFlashKV 论文](https://arxiv.org/abs/2612.09588)。模型与 SSD 分层存储协同设计。
- [MFlashKV 官方 README](https://github.com/MiniMax-AI/MFlashKV)。后端能力、构建和运行示例。
- [IoLink / IoBatch API](https://github.com/MiniMax-AI/MFlashKV/blob/main/API_IOLINK.md)。请求、Read Policy、Graph、内存注册和完成语义。
- [DESIGN.md](https://github.com/MiniMax-AI/MFlashKV/blob/main/DESIGN.md)。统一传输抽象。
- [Target README](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md)。DRAM/HBM、Shared、URMA 的具体边界。
- [CUDA Programming Guide：Unified Memory / Copy Engine](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html)。常规拷贝与设备侧直接访问。
- [CUDA Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)。异步 Global-to-Shared 搬运。

> 源码审阅基于 2026-12-26 查询的公开 main 分支，关键文件为 `src/cuda/local.cuh`（blob a2da7d8c）、`src/cuda/queue.cuh`（blob ffbb180f）、`target/mflashkv_target.c`（blob aa4c0794）和 `src/cuda/batch.cuh`。后续版本可能调整实现。
