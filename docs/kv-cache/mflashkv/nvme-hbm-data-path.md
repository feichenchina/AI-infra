# MFlashKV 怎么把 KV 从 NVMe 搬到 HBM？为什么中间要经过 SM？

先看 NVIDIA 单机默认读路径。把最后一步 Attention 也画进去，就能看出最值得追问的地方。

```mermaid
flowchart TB
    S["SSD 上的 B"] -->|"① SSD 控制器写入"| D["主机内存 DRAM · 临时槽 7"]
    D -->|"② GPU 读取 4 KiB"| I["SM · 搬运线程块的共享内存"]
    I -->|"③ 写入模型指定地址"| B["HBM · B 的缓存页 42"]
    B -->|"④ 本轮读取"| Q["SM · Attention 用 Q 和 A、B、C 计算"]
    B -.->|"⑤ 下一轮仍命中"| R["SM · Attention 用新的 Q 再算一次"]
    classDef temp fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef work fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef kept fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef disk fill:#ede9fe,stroke:#7c3aed,color:#312e81
    class S disk
    class D,I temp
    class B kept
    class Q,R work
```

*图中跟踪一页 4 KiB 的历史 KV，记作 B。橙色是临时空间，绿色是模型保留的缓存。槽 7 和页 42 是示例编号。虚线表示下一轮又选中了 B。*

**同一份 B 到了 GPU，先经过 SM，写进 HBM，接着又被 SM 读出来。看起来确实绕了一圈。** 要判断哪一步可以省，先看两次经过 SM 时，GPU 手上分别有什么。

- 第一次，GPU 知道“把 B 放到页 42”。它可以在第 12 层的查询向量 Q 还没算出来时就开始搬。
- 第二次，第 12 层的 Q 已经算好了。GPU 才能用它和 B 里的 K 算相关性，再用相应的权重对 V 做加权求和。

这也解释了为什么要把传输和计算分开。**提前知道要读哪份 KV，和已经具备计算 Attention 的全部输入，是两个不同的时刻。**

下面从 SSD 开始，把这两次经过 SM 的过程走一遍。前半篇讨论 CUDA Local 的 Pipelined 读取，后半篇给出源码、其他后端和验证方法。模型部分可结合[两层前瞻专题](README.md)阅读。本文基于 2026-12-26 的公开代码，未独立跑分。

## 1. NVMe 和 HBM 之间到底隔着什么？

先把 SSD 拆开看。里面有负责保存数据的 **NAND 闪存**，还有负责接收命令、寻找数据和发起传输的 **SSD 控制器**。断电后 B 还能保存，靠的是 NAND。

GPU 不需要知道 B 在哪颗闪存芯片上。它按 NVMe 协议告诉控制器要读哪段逻辑地址，控制器负责找到数据。PCIe 是这次传输经过的硬件链路。控制器自己把数据写入指定内存，这种传输叫 DMA。

这里容易误解的是“GPU 直接读 SSD”。它可以指两件事。

| 想确认的问题 | 看哪里 | 本地默认路径 |
|---|---|---|
| 谁告诉 SSD 去读 B？ | 谁提交命令、通知控制器 | GPU |
| B 从 SSD 出来，第一站在哪？ | 读命令填写的 DMA 目标地址 | 服务器主内存 DRAM |

所以，**GPU 自己发命令，数据依然可以先落到主机内存**。CPU 在初始化时要建立映射，传输每一页时无需 CPU 核亲自复制数据。这里的 DRAM 指服务器内存，跟 SSD 内部可能带的缓存是两回事。

## 2. SQ、CQ 各管什么？4 KiB 的 B 从哪个队列出来？

**这 4 KiB 数据不会经过任何一个队列。** 假设给这次读取编个号 23，分配暂存槽 7。把命令和完成记录翻译成白话，就只有下面几步。

1. GPU 往提交队列 **SQ** 写入一条命令。“23 号请求，读 B 所在的逻辑地址，把 4 KiB 写到槽 7。”
2. GPU 更新 **Doorbell**。这是 SSD 暴露的寄存器，告诉控制器 SQ 尾部已推进，可以来取新命令。
3. SSD 控制器取走命令，把 B 写进槽 7，然后往完成队列 **CQ** 写入“23 号请求已成功”或相应错误。
4. GPU 从 CQ 认出 23 号，检查状态，推进 CQ 头并通知控制器。成功且满足数据可见性要求后，搬运程序就能使用槽 7。

为什么还要带编号？假如同时读 B 和 C，C 可能先完成。只看“完成了一条”就拿 B 去算，可能读到槽里的旧内容。

```mermaid
sequenceDiagram
    participant G as GPU I/O Kernel
    participant Q as SQ / CQ 内存
    participant C as NVMe Controller
    participant N as NAND
    participant B as Staging Slot
    rect rgb(219,234,254)
      G->>Q: 写 SQE（Read、LBA、PRP、CID）
      G->>C: MMIO 写 SQ Tail Doorbell
      C->>Q: DMA 获取 SQE
    end
    rect rgb(254,243,199)
      C->>N: 按逻辑块读取数据
      N-->>C: 返回数据
      C->>B: PCIe DMA 写入 PRP 指定 Slot
      C->>Q: 写入 CQE
    end
    rect rgb(220,252,231)
      G->>Q: 轮询 CQ / 校验 CID、状态和 Phase
      G->>B: 加载已完成的 payload
      G->>C: 更新 CQ Head Doorbell
    end
```

*沿着图里的箭头看，真正携带 B 的是控制器写暂存槽那条线。此时 SSD 的工作完成了，模型需要的页 42 还没写好。*

## 3. DRAM 明明可以直接拷到 HBM，为什么还要经过 SM？

**可以直接拷。** 如果 CPU 已经拿到了源地址、目标地址和数据就绪信号，它可以安排 GPU 的专用复制引擎（Copy Engine）执行传输。对一大块连续数据，这个方案值得作为基线。

那把它用在这里，会碰到什么问题？先看一个三页都缺失的例子，假设同时取回三页，地址由本轮的选择结果和缓存分配决定。

| 完成顺序（示例） | 数据现在在哪 | 模型要把它放到哪 |
|---|---|---|
| C 先完成 | DRAM 槽 2 | HBM 页 81 |
| B 随后完成 | DRAM 槽 7 | HBM 页 42 |
| A 最后完成 | DRAM 槽 5 | HBM 页 9 |

一次连续拷贝没法表达这三组对应关系。可以批量提交多个拷贝，也可以先整理成连续数据。如果由 CPU 动态安排，还得让 CPU 获得地址列表和就绪信息，再提交复制任务。

MFlashKV 的本地实现里，GPU 上的搬运程序已经在看 CQ，手里也有每页的目标地址。于是它直接让一组线程读槽 7，再把内容写到页 42。执行这些线程的 GPU 硬件叫 **SM**，它的片上共享内存临时存放这一页。

```mermaid
flowchart LR
    subgraph CE["常规 Host 驱动拷贝"]
      C1["Host DRAM"] -->|PCIe| C2["GPU Copy Engine"] --> C3["HBM"]
      C0["CPU / Runtime"] -.->|安排拷贝| C2
    end
    subgraph SM["MFlashKV CUDA Local"]
      S1["Host DRAM / HBM Slot"] --> S2["SM Shared Memory<br/>cp.async / TMA"] --> S3["应用 HBM"]
      S0["GPU Kernel<br/>动态 Block ID、CQ、地址"] -.-> S2
    end
    classDef dram fill:#fef3c7,stroke:#d97706,color:#78350f;
    classDef compute fill:#dbeafe,stroke:#2563eb,color:#1e3a8a;
    classDef kv fill:#dcfce7,stroke:#16a34a,color:#14532d;
    class C1,S1 dram;
    class C0,C2,S0,S2 compute;
    class C3,S3 kv;
```

*两条路径都把 B 从主机送进显存。图中的 SM 路径增加了片上读写，B 跨主机到 GPU 的 PCIe 链路仍只有一次。*

**究竟多了什么，省了什么？** 多占了 SM 执行资源和共享内存，可能挤占 Attention 的资源。省下的是把动态请求交回 CPU 再安排复制的工作。哪种更快要看页数、离散程度、批量提交成本和同时运行的计算。仅凭图中箭头的数量判断不了。

## 4. 可是 KV 已经在 SM 里了，顺手算掉不行吗？

如果只看 B 到达的那一刻，这个思路很自然。再把时间往前后各推一步。

假设模型在第 10 层就知道第 12 层需要 B。此时能发出读请求。B 到得很快，第 11 层还在算。**现在就算第 12 层的 Attention，拿什么当 Q？** 第 12 层需要的隐藏状态还没传过来。提前选出 B 的索引分支也没有替第 12 层算完正式的 Attention。

那让 B 留在 SM，等 Q 来呢？

这里的“SM 里”具体指搬运线程块分到的一块共享内存。线程块结束，这块空间就能交给其他工作。随后启动的 Attention 线程块即使落在同一个物理 SM 上，也拿不到前一个线程块的共享内存。让原线程块一直等，则要占着片上资源，还要重新设计计算和同步。

所以当前实现把 B 写到两个程序都能访问的显存页 42。搬运线程可以退出，暂存槽可以复用，Attention 等目标页就绪再来读。**即使 B 到达时 Q 已经准备好，两个独立的 Kernel 仍然需要交接数据。**

### 所以写回 HBM 是为了把 KV 补全吗？

从缓存管理角度看，是的。回到开头只有 B 缺失的情况。假设这次只选中了 A、B、C，A 和 C 已经命中，只缺 B。

| 时刻 | A | B | C |
|---|---|---|---|
| 发起读请求前 | 页 9 可读 | 页 42 待填入 | 页 81 可读 |
| 收到 SSD 成功记录 | 页 9 可读 | 数据在槽 7，页 42 仍需等待 | 页 81 可读 |
| 搬运成功且依赖满足 | 页 9 可读 | 页 42 可读 | 页 81 可读 |

补齐的是**本轮选中的那部分 KV**。不需要恢复整个历史上下文，也不需要把 9、42、81 三页拼成连续内存。

再做一个反推。假设只需要 B，一共就一页，完全没有拼接需求。搬运线程退出后，Attention 还是得找到 B。所以即使没有其他页要补，当前实现也要写入页 42。

### 下一个 Token 还要再从 HBM 搬到 SM 吗？

**如果下一轮仍然选中 B，就要重新加载它参与计算。** 新 Token 有新的 Q。历史 K、V 可以复用，上一次 Q 和 K 算出来的相关性不能直接套用。

| 下一轮的情况 | 再从 SSD 取 B | Attention 加载 B |
|---|---|---|
| 选中 B，页 42 仍有效 | 不需要 | 需要 |
| 选中 B，已淘汰且只剩 SSD 副本 | 需要 | 需要 |
| 没选中 B | 不需要为本轮取回 | 不需要 |

这里说的“加载”是算子从显存地址取数。GPU 的 L2 缓存如果命中，可能直接把 B 交给 SM。**程序重新读了一次，不代表 HBM 芯片一定又传输了完整的 4 KiB。**

## 5. 真想少搬一次，应该改哪一步？

先分清两个目标。一个是让 SSD 直接填好页 42，另一个是让本轮 Attention 直接消费刚读到的 B。它们省掉的是不同的步骤。

| 改法 | B 怎么走 | 还要解决什么 |
|---|---|---|
| 当前本地默认 | SSD → 主机槽 7 → SM → 显存页 42 → Attention | 主机到 GPU 的传输与计算竞争 |
| 当前本地开启 `hbm=1` | SSD → 显存槽 7 → SM → 显存页 42 → Attention | 两个地址都在显存，仍要复制 |
| 设想一，SSD 直写最终页 | SSD → 显存页 42 → Attention | SSD 能寻址该页，传输结束前禁止复用，完成后保证可见 |
| 设想二，融合搬运与计算 | 读取 B 后在同一计算任务内直接使用 | Q 要及时就绪，等待 SSD 会占用计算资源 |

如果既想本轮直接算，又想下轮复用，也可以考虑**算的同时留一份 B 在显存**。这样本轮有机会省掉写入后的再加载，下一轮仍有缓存可用。能否获益要靠融合算子实测。

---

## 源码与协议细节

### 怎么从源码证明槽 7 和页 42 是两个地址？

沿着一条读请求只看两处关键逻辑。第一处决定 SSD 把 B 写到哪里，第二处决定搬运线程把 B 交到哪里。

`src/cuda/queue.cuh::block_command()` 使用 `remote.memory.data_dma[slot]` 构造 NVMe 命令。该地址是 SSD 可访问的 Slot DMA 地址，**不是** `IoRequest.address`（最终应用地址）。

CUDA Local 的 `finish_local()` 调用 `copy_slots()`，每个 Warp 读取一个 4 KiB Slot 至 Shared Memory，随后 `copy_page()` 写入 `scratch.requests[slot].address`。16 个 Warp 对应 512 线程，数据暂存区为 16 × 4 KiB = 64 KiB（实际资源占用还包括其他结构）。

- Ampere / Ada：`cp.async.cg.shared.global`。
- Hopper 及更新支持架构：`cp.async.bulk`（TMA 路径），通过 barrier 等待加载完成。
- 最后通过 Warp 协作 Store 写入应用地址。

[源码 local.cuh: copy_slots](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local.cuh#L91-L134)。



特殊一致性约束：在 Ampere/Ada 的 Local HBM Staging 模式，`fence_hbm_reads()` 等待本波 CQE 后额外发出一条 NVMe Read，使 SSD 再从 GPU BAR1 获取 SQE，读取一个已成功请求的 LBA 至备用 Slot，以建立此前 DMA 写入的可见性。Hopper 及更新架构的 Local HBM 路径检查原生 incoming DMA writes ordering 能力。额外读不是业务 KV 需求。

### NVMe 字段和队列容量

NVMe Submission Queue（SQ）保存提交命令，Completion Queue（CQ）保存完成状态。数据缓冲区独立存在。Doorbell 是控制器 PCI BAR 暴露的寄存器，更新 SQ Tail 通知 SSD 有新命令，更新 CQ Head 则确认完成项已被消费。

| 字段 / 资源 | 含义 |
|---|---|
| SQ Entry（64 B） | Opcode、CID、NSID、起始 LBA、NLB、PRP 等 |
| CQ Entry（16 B） | CID、SQ Head、状态、Phase Tag 等 |
| PRP（Physical Region Page） | NVMe 控制器可使用的 DMA 地址，并非普通 CUDA 虚拟地址 |
| CID | 命令标识，允许根据完成项对应请求 |
| Data Slot（4 KiB） | SSD DMA 写入或读取的实际 payload 缓冲区 |

以 depth=256 为例：SQ 为 16 KiB、CQ 为 4 KiB、256 个数据 Slot 合计 1 MiB。一般每波最多提交 depth-1（255）个请求。不含队列对齐、额外控制结构、对端 NIC 队列等开销。MFlashKV 每条 IoRequest 固定传输 4 KiB，这是 I/O 粒度，不代表所有模型的整个 KV Block 天然都是 4 KiB。若 LBA=512 B，一个 4 KiB 请求需要 8 个 LBA。NVMe NLB 字段使用零基编码，即 7。



## 6. 本地、远端 RoCE 和昇腾 950 的路径有什么区别？

```mermaid
flowchart TB
    subgraph A["A. CUDA Local：默认 DRAM Staging"]
      A1["NVMe SSD"] -->|PCIe DMA| A2["Host DRAM Slot"]
      A2 -->|GPU PCIe 读取| A3["SM Shared Memory"]
      A3 -->|GPU Store| A4["应用 HBM KV Pool"]
    end
    subgraph B["B. CUDA Local：HBM Staging"]
      B1["NVMe SSD"] -->|PCIe Peer DMA| B2["GPU HBM Slot"]
      B2 --> B3["SM Shared Memory"]
      B3 --> B4["应用 HBM KV Pool"]
    end
    subgraph C["C. 远端 RoCE"]
      C1["远端 NVMe SSD"] -->|PCIe DMA| C2["远端 DRAM / 可选 HBM Slot"]
      C2 --> C3["远端 RNIC"]
      C3 -->|RoCEv2 RDMA Read 响应| C4["本地 RNIC"]
      C4 -->|GPUDirect RDMA| C5["应用 GPU HBM"]
    end
    subgraph D["D. Ascend 950 AIV / UDMA"]
      D1["同机 NVMe SSD"] -->|PCIe DMA| D2["Host DRAM Slot"]
      D2 -->|CPU URMA Endpoint / UDMA| D3["NPU 对称 HBM"]
    end
    classDef storage fill:#ede9fe,stroke:#7c3aed,color:#312e81;
    classDef staging fill:#fef3c7,stroke:#d97706,color:#78350f;
    classDef compute fill:#dbeafe,stroke:#2563eb,color:#1e3a8a;
    classDef kv fill:#dcfce7,stroke:#16a34a,color:#14532d;
    class A1,B1,C1,D1 storage;
    class A2,B2,C2,D2 staging;
    class A3,B3,C3,C4 compute;
    class A4,B4,C5,D3 kv;
```

*公开后端的读数据逻辑路径。橙色为暂存区，绿色为应用最终设备内存。不表示实际 PCIe Root Complex、Switch、UB 和 NUMA 拓扑。*

| 模式 | Target 暂存 | 最终搬运 | Host DRAM payload | 使用 NIC |
|---|---|---|---|---|
| CUDA Local 默认 | DRAM | SM/Shared Memory → HBM | 是 | 否 |
| CUDA Local HBM | GPU HBM | SM/Shared Memory → 应用 HBM | 否 | 否 |
| CUDA RoCE | 远端 DRAM 或可选 HBM | RDMA Read → 应用 HBM | 默认远端经过 | 是 |
| Ascend 950 URMA | DRAM | UDMA → 对称 HBM | 是 | 同机 URMA/UDMA 端点，不等同 RoCE NIC |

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

```mermaid
sequenceDiagram
    participant I as 目标层 Indexer（提前执行）
    participant P as Cache Planner
    participant S as I/O Stream
    participant N as NVMe SSD
    participant A as 模型计算 Stream
    rect rgb(219,234,254)
      I->>P: Top-K Block IDs
      P->>P: 查询 HBM / 分配 Miss Slot
      P->>S: 提交动态请求
      S->>N: Submit 第一波
    end
    par 独立计算
      A->>A: 前面层的剩余计算
    and 异步 I/O
      N-->>S: SSD DMA / CQ
      S->>S: Finish、写入目标 HBM
    end
    S-->>A: 数据就绪依赖
    A->>A: 目标层 Attention
```

*模型与 I/O 重叠的概念时序，不代表所有波次都在第一波 Submit 后同时飞行。*

实际关键路径应区分提前量与数据就绪时间。若 SSD/传输耗时超过可重叠计算窗口，剩余等待仍会进入 TPOT。SSD IOPS、尾延迟、HBM 命中率和每层 Miss 数是核心变量。

## 8. 优化方向与验证方法

以下是工程研究建议，不是当前 Local Backend 已实现功能。

| 方向 | 消除什么开销 | 前提与代价 |
|---|---|---|
| SSD 直接 DMA 到最终 KV Pool | Local Staging → SM → 应用 HBM 的二次搬运 | 最终池的 SSD DMA 映射、4 KiB 对齐、Slot 生命周期和可见性。不能直接拿 CUDA 指针作 PRP |
| I/O + Attention 融合 | 本轮 Miss KV 绕 HBM 的一次额外加载 | 同一执行作用域内消费、分块 Online Softmax、Hit/Miss 合并、错误处理。可能让计算资源等待高延迟 SSD |
| 批量 Copy Engine 对照 | 评估 SM 搬运资源竞争是否必要 | 动态描述符处理、离散页提交成本、与计算重叠能力 |
| Ascend UDMA 路径验证 | 避免 Host 逐请求搬运/调度 | 先验证 950 的 DRAM→HBM，再独立评估 910C。不预设 SSD P2P 支持 |

```mermaid
flowchart LR
    subgraph Now["当前 Local HBM Staging"]
      N1["SSD"] --> N2["HBM Staging"] --> N3["SM Copy"] --> N4["HBM KV Pool"] --> N5["SM Attention"]
    end
    subgraph Direct["设想 A：直接 DMA"]
      D1["SSD"] -->|Peer DMA / 目标 PRP| D2["HBM KV Pool"] --> D3["SM Attention"]
    end
    subgraph Fused["设想 B：融合消费"]
      F1["Hit KV in HBM"] --> F3["同一 Kernel 内分块 Attention"]
      F2["已就绪 Miss KV"] --> F3
      F3 -.->|需复用时缓存| F4["HBM KV Pool"]
    end
    classDef flash fill:#ede9fe,stroke:#7c3aed,color:#312e81;
    classDef staging fill:#fef3c7,stroke:#d97706,color:#78350f;
    classDef kv fill:#dcfce7,stroke:#16a34a,color:#14532d;
    classDef att fill:#dbeafe,stroke:#2563eb,color:#1e3a8a;
    class N1,D1 flash;
    class N2,F2 staging;
    class N4,D2,F1,F4 kv;
    class N3,N5,D3,F3 att;
```

*当前实现与两种优化设想对比。设想 B 不意味着可以忽略 SSD 完成语义或跨 Kernel 共享生命周期。*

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
