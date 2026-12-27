# MFlashKV 读回一页 KV，为什么经过两次 SM？

**KV 已经进过 SM，Attention 为什么还要再加载一次？** 在 NVIDIA 本地默认路径里，第一次是搬运程序把 KV 放到模型指定的显存地址。第二次是 Attention 从这个地址取出 KV，和当前查询 Q 一起计算。两次都用到 GPU 的流式多处理器（SM），但执行的是两个独立的程序（Kernel）。

最容易混淆的是“已经到 SM 了”。SM 是执行程序的硬件。第一次搬来的数据暂存在搬运线程块的共享内存里。线程块结束后，这块空间就能分给别的任务。**即使 Attention 恰好跑在同一个 SM 上，也不能接着用上一批线程留下的数据。**

## 1. 跟着同一页 KV，看连续两次解码

假设第 12 层要用 A、B、C 三页历史 KV。A 和 C 已经在 GPU 显存（HBM）里，B 只在本机 SSD 上。我们只跟踪缺失的 B，按一次 4 KiB 读取举例。一个模型 KV Block 可以包含多页。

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

*橙色空间用完就能复用，绿色缓存页由推理框架管理。槽号和页号均为示例。图中采用本地 Pipelined 读取，省略硬件缓存。*

**第一次解码，为什么要从槽 7 搬到页 42？** SSD 完成读取时，只保证这次成功读取的数据已经交到指定暂存槽。槽 7 很快还要接下一笔 I/O。搬运程序把 B 写到页 42，推理框架等搬运成功后，才可以让 Attention 按页表找到 B。

**这算不算把数据补全？** 从模型的视角看，确实补齐了缺少的 B。A 和 C 不用重搬，三个地址也可以互不连续。即便这一层只需要 B 一页，两个独立程序仍需要一个能交接数据的地址。这就是写入显存的原因。

**第二次解码省了什么？** 假设新查询仍选中 B，且页 42 没被淘汰。

| 对 B 的操作 | 本轮缺页 | 下一轮命中 |
|---|---|---|
| 从 SSD 读到槽 7 | 需要 | 跳过 |
| 搬运程序把 B 写入显存 | 需要 | 跳过 |
| Attention 加载 B 参与计算 | 需要 | 仍然需要 |

最后一行说的是程序发起加载。若 GPU 的 L2 缓存还保留着 B，加载可以从 L2 得到数据。仅凭调用两次 Attention，无法推断 HBM 芯片实际被读了两次。

> 本文基于 2026-12-26 的[公开源码](https://github.com/MiniMax-AI/MFlashKV)，未独立跑分。上例假设调用方把目标地址设在 KV 池中。选页和淘汰策略由上层决定，详见[模型与两层前瞻](README.md)。

## 2. B 在 SSD 里存在哪里，又是怎么出来的？

B 断电后还能保存，靠的是 SSD 内部的 NAND 闪存。GPU 只需报出 B 的逻辑块地址。SSD 控制器负责查找对应的闪存位置，并通过 PCIe 把读出的数据送到槽 7。这个由设备直接读写内存的过程叫 DMA。

NVMe 规定了读写命令和队列的格式。SSD 可有内部 DRAM/SRAM 缓冲，不等同于服务器 Host DRAM，也不能假定每个 SSD 都有独立 DRAM 芯片。

```mermaid
flowchart LR
    N["NAND Flash<br/>存储历史 KV"] <--> C["SSD Controller<br/>FTL / ECC / DMA"]
    C <--> P["PCIe Fabric"]
    P <--> D["Host DRAM"]
    P <--> H["GPU HBM"]
    H <--> S["GPU SM<br/>Shared Memory / Registers / 计算单元"]
    classDef flash fill:#ede9fe,stroke:#7c3aed,color:#312e81;
    classDef ctrl fill:#dbeafe,stroke:#2563eb,color:#1e3a8a;
    classDef dram fill:#fef3c7,stroke:#d97706,color:#78350f;
    classDef device fill:#dcfce7,stroke:#16a34a,color:#14532d;
    class N flash;
    class C,P ctrl;
    class D dram;
    class H,S device;
```

*图 1：硬件关系示意。SSD 与 GPU 间直接 PCIe Peer DMA 需平台支持，不意味着任何拓扑都可直达。*

| 组件 | 作用 |
|---|---|
| NAND | 保存实际数据，断电仍可保留 |
| SSD Controller | 执行 NVMe 命令并控制介质读写和 DMA |
| Host DRAM | CPU 主存，可用作有界 I/O 暂存区 |
| HBM | GPU/NPU 全局显存，存储权重和 KV Cache |
| SM | NVIDIA GPU 的流式多处理器，包含计算资源与片上存储 |
| DMA | 设备自主传输数据，不需要 CPU 核逐字节复制 |
| MMIO | 内存映射 I/O，用地址访问设备寄存器 |

## 3. SQ / CQ / Doorbell：谁在控制 SSD？

沿用 B 页的例子。GPU 把“从哪个位置读、读多少、放进槽 7”写进提交队列（SQ），再写门铃寄存器（Doorbell）通知 SSD 取命令。SSD 把 **4 KiB 的 B 写进槽 7**，然后在完成队列（CQ）里留下命令编号和执行结果。GPU 看到成功记录后，就能确认是哪一笔读完成了。

**SQ 放命令，CQ 放结果，两个队列都不装 B 的内容。** 要排查数据落在哪里，可以从提交命令里的 PRP 地址查起。

<details>
<summary>展开查看命令字段、队列容量和 4 KiB 页的计算</summary>

NVMe Submission Queue（SQ）保存提交命令，Completion Queue（CQ）保存完成状态；数据缓冲区独立存在。Doorbell 是控制器 PCI BAR 暴露的寄存器，更新 SQ Tail 通知 SSD 有新命令，更新 CQ Head 则确认完成项已被消费。

| 字段 / 资源 | 含义 |
|---|---|
| SQ Entry（64 B） | Opcode、CID、NSID、起始 LBA、NLB、PRP 等 |
| CQ Entry（16 B） | CID、SQ Head、状态、Phase Tag 等 |
| PRP（Physical Region Page） | NVMe 控制器可使用的 DMA 地址，并非普通 CUDA 虚拟地址 |
| CID | 命令标识，允许根据完成项对应请求 |
| Data Slot（4 KiB） | SSD DMA 写入或读取的实际 payload 缓冲区 |

以 depth=256 为例：SQ 为 16 KiB、CQ 为 4 KiB、256 个数据 Slot 合计 1 MiB；一般每波最多提交 depth-1（255）个请求。不含队列对齐、额外控制结构、对端 NIC 队列等开销。MFlashKV 每条 IoRequest 固定传输 4 KiB，这是 I/O 粒度，不代表所有模型的整个 KV Block 天然都是 4 KiB。若 LBA=512 B，一个 4 KiB 请求需要 8 个 LBA；NVMe NLB 字段使用零基编码，即 7。

</details>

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

*图 2：本地 Pipelined Read 的概念时序。Fused 策略允许提前拷贝并重读尚未完成的页，只有 Finish 依赖完成且状态为 Success 后才能消费数据。*

传统 NVMe I/O 通常由 CPU 驱动提交与完成处理；MFlashKV 将这些运行时逻辑移到 GPU/AIV。CPU 仍需负责初始化、Target 驱动加载、内存注册、连接建立以及 Stream/Graph 调用等控制面工作。

## 4. 为什么不用 Copy Engine，而选择经过 SM？

可以让 GPU 的专用复制引擎（Copy Engine）把槽 7 直接复制到页 42。这样能省下搬运线程占用的 SM 资源。那为什么 MFlashKV 还要自己搬？

关键在于**谁最先知道槽 7 已经就绪，以及该把它送到哪一页**。这里 GPU 上的程序已经在检查 CQ，也握有每个请求的目标地址。它可以就地安排一批离散页的复制。如果改由 CPU 动态安排，就要解决完成状态如何传回、地址列表如何提交，以及能否把多次小复制合并的问题。

从主机内存读 B 时，4 KiB 数据跨过一次主机到 GPU 的 PCIe 链路。再从共享内存写到页 42 发生在 GPU 内部。多出来的是片上搬运和资源占用。实际收益取决于省下的调度时间能否抵消这部分开销。

<details>
<summary>展开对照 CUDA 源码，查看每个 Warp 如何搬一页</summary>

CUDA Local 的 `finish_local()` 调用 `copy_slots()`，每个 Warp 读取一个 4 KiB Slot 至 Shared Memory，随后 `copy_page()` 写入 `scratch.requests[slot].address`。16 个 Warp 对应 512 线程，数据暂存区为 16 × 4 KiB = 64 KiB（实际资源占用还包括其他结构）。

- Ampere / Ada：`cp.async.cg.shared.global`；
- Hopper 及更新支持架构：`cp.async.bulk`（TMA 路径），通过 barrier 等待加载完成；
- 最后通过 Warp 协作 Store 写入应用地址。

[源码 local.cuh: copy_slots](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local.cuh#L91-L134)。

</details>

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

*图 3：两种搬运控制方式。Shared Memory 中转不会额外产生一次跨 PCIe 的 payload 搬运，但会产生片上写读和 HBM Store。*

Copy Engine 更适合大块连续的异步传输，通常不占用执行搬运指令的 SM；常规 Host API `cudaMemcpyAsync` 可以使用 Copy Engine，但具体路径由运行时及平台决定。常规动态 Host 驱动方案需要安排拷贝描述符，并不意味着任何 Copy Engine API 都必然逐请求同步 CPU。

MFlashKV 的工程选择是让设备侧在运行时自主处理分散的 4 KiB SSD Block 与不连续的 HBM 地址，并直接把 I/O 完成状态转化为搬运操作；这有利于减少 Host 往返及保持 Graph 重放的动态请求能力。但会消耗 SM/Shared Memory、可能竞争 Attention 资源，不能未经 A/B 测试认定更快。

特殊一致性约束：在 Ampere/Ada 的 Local HBM Staging 模式，`fence_hbm_reads()` 等待本波 CQE 后额外发出一条 NVMe Read，使 SSD 再从 GPU BAR1 获取 SQE，读取一个已成功请求的 LBA 至备用 Slot，以建立此前 DMA 写入的可见性。Hopper 及更新架构的 Local HBM 路径检查原生 incoming DMA writes ordering 能力。额外读不是业务 KV 需求。

## 5. 换成 HBM 暂存，SSD 能直接写到页 42 吗？

**当前 CUDA Local 仍要搬一次。** 把槽 7 从主机内存移到显存后，SSD 可以直接写 GPU，但写到的仍是槽 7。页 42 是调用方指定的另一个地址。只有让 SSD 直接写最终页，或让上层接管暂存页并延长其生命周期，才有机会省掉这次复制。后两种属于设计设想。

下面对照四种路径，先看橙色的槽在哪里，再看谁负责送到绿色的目标页。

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

*图 4：公开后端的读数据逻辑路径。橙色为暂存区，绿色为应用最终设备内存；不表示实际 PCIe Root Complex、Switch、UB 和 NUMA 拓扑。*

| 模式 | Target 暂存 | 最终搬运 | Host DRAM payload | 使用 NIC |
|---|---|---|---|---|
| CUDA Local 默认 | DRAM | SM/Shared Memory → HBM | 是 | 否 |
| CUDA Local HBM | GPU HBM | SM/Shared Memory → 应用 HBM | 否 | 否 |
| CUDA RoCE | 远端 DRAM 或可选 HBM | RDMA Read → 应用 HBM | 默认远端经过 | 是 |
| Ascend 950 URMA | DRAM | UDMA → 对称 HBM | 是 | 同机 URMA/UDMA 端点，不等同 RoCE NIC |

### 5.1 本地 CUDA：DRAM 与 HBM 暂存

`mflashkv_target.ko` 负责创建/借用 NVMe 队列以及 DMA 地址映射。默认 DRAM 模式中，`src/cuda/local_host.cc::map_staging()` 将队列、数据区及 Doorbell 映射成 GPU 可访问地址（`mmap`、`cudaHostRegister`、`cudaHostGetDevicePointer`）。

`src/cuda/queue.cuh::block_command()` 使用 `remote.memory.data_dma[slot]` 构造 NVMe 命令。该地址是 SSD 可访问的 Slot DMA 地址，**不是** `IoRequest.address`（最终应用地址）。

`hbm=1` 时，Target 导入 CUDA GPU DMA-BUF 并针对 SSD 建立 peer DMA mapping；本地客户端通过 CUDA IPC 打开该暂存内存。SQ/CQ 和数据区均可在 HBM，Doorbell 仍是 SSD 的 MMIO 寄存器。需要 SSD/GPU/PCIe 拓扑、IOMMU/ACS 和驱动支持相应 P2P；实际是否支持要验证，不能仅凭 GPU 型号判断。

源码证据（可直接阅读）：

- [local_host.cc: map_staging / open_local_link](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local_host.cc#L84-L138)
- [queue.cuh: block_command](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/queue.cuh#L38-L46)
- [target/mflashkv_target.c: hbm_map / DMA Slot 建立](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/mflashkv_target.c#L451-L525)
- [local.cuh: post_local / nvme_doorbell](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local.cuh#L42-L70)

### 5.2 远端 RoCE：两级 DMA，而不是 SSD 跨网络直接写 HBM

计算侧 GPU 维护 NIC QP（Queue Pair），通过设备侧 RDMA 操作将 NVMe SQ 命令及 Doorbell 更新送到存储节点。SSD 从本机 SQ 取命令，将数据 DMA 到预注册的 Target Slot；计算侧随后主动 RDMA Read，将数据从远端 Slot 读取到调用者注册的 GPU 地址（`address + lkey`）。远端 CPU 不需为每个请求执行软件转发。

`Fused` 默认策略把 CQ Read 与 payload Read 一起提交，可能重读未确认的页；`Pipelined` 策略先获取 CQ，再按成功项分组读取。CUDA Local 也支持这两种策略，但使用 GPU 拷贝而不是 RoCE。两者都要求最终 Finish 依赖和成功状态后才消费数据。

代码：[batch.cuh: post_roce / fetch_ready / finish_roce](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/batch.cuh)、[Target verbs MR 注册](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/transport_verbs.h)。

### 5.3 昇腾 950：AIV / UDMA

公开后端的 AIV（Vector Core）负责驱动 UDMA（设备侧 DMA 通信引擎）队列，CPU 侧 URMA Endpoint 导出 SQ、CQ、DRAM payload 和 MMIO Doorbell 段。SSD DMA 仍落在 Host DRAM，随后 UDMA 读取完成的 Slot 至注册的对称 HBM 目标页。官方示例使用两个 ACLSHMEM Rank，其中 Rank 0 拥有 Link。

[Target README 的 Ascend / URMA](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md#ascend--urma) 明确拒绝 `hbm=1`。因此建议在昇腾 950 实际验证 UDMA 路径、CPU 内存带宽、NUMA、SSD IOPS、AIV 占用；910B/910C 需要独立验证设备侧传输和队列访问能力，不能外推。

## 6. 如果把搬运和 Attention 合并，能省掉写回吗？

如果 B 只使用一次，理论上可以让同一个线程块拿到 B 后立刻计算，算完就释放。这样需要改写 Attention，让它能等待 I/O、处理出错的页，并与已经命中的 A、C 合并计算。如果下一轮还需要 B，又没有保留可复用副本，就可能再次访问 SSD。

下面用更多页展示现有分离方案。判断能否省掉写回，先看哪一批线程要用这份数据、它们什么时候开始执行。

```mermaid
flowchart TB
    subgraph IO["I/O Finish Kernel：临时 Thread Block"]
      A["DRAM 或 HBM Staging"] -->|cp.async / TMA| B["SM Shared Memory<br/>每 Warp 一个 4 KiB 暂存页"]
      B -->|copy_page| C["写入 IoRequest.address"]
    end
    C --> K["HBM KV Cache Pool<br/>90 个 Hit + 10 个新 Miss（示例）"]
    K -->|等待 Finish 成功；按需加载| L
    subgraph AT["Attention Kernel：独立 Thread Block"]
      L["Shared Memory / Registers"] --> M["Attention 计算<br/>Tensor Core / CUDA Core"]
    end
    K -.->|后续 Token 继续复用| T["下一次 Attention"]
    classDef io fill:#dbeafe,stroke:#2563eb,color:#1e3a8a;
    classDef buf fill:#fef3c7,stroke:#d97706,color:#78350f;
    classDef kv fill:#dcfce7,stroke:#16a34a,color:#14532d;
    classDef att fill:#ede9fe,stroke:#7c3aed,color:#312e81;
    class A buf;
    class B,C io;
    class K kv;
    class L,M,T att;
```

*图 5：独立 I/O Kernel 和 Attention Kernel 之间通过全局 HBM 交接；90/10 仅用于解释缓存补全，并非实测命中率。*

| 存储 | 作用域 | 跨 Kernel 复用 |
|---|---|---|
| Shared Memory | Thread Block（特殊 Cluster 机制不改变跨 Kernel 生命周期限制） | 不保证，不能当作持久缓冲 |
| Register | Thread | 不可直接复用 |
| L2 Cache | GPU 全局缓存 | 可能保留，不能保证命中 |
| HBM | 应用分配的 Device Global Memory | 可以，需正确同步 |

即便后续 Attention 被调度到同一物理 SM，也不能依赖前一 Kernel 的 Shared Memory 内容。将 KV 写回长期 HBM Pool 可以保证不同 Thread Block、不同 Kernel 或下一 Token 都可访问，并让 Cache Planner 将 Hit 和 Miss 映射到统一 Slot 空间。数学上 Attention 可以使用 Online Softmax 按块累积，并不要求将所有 KV 拼成一个连续缓冲区。

如果随后多个 Token 反复访问同一个 Block，首次 Miss 需要 SSD I/O，后续 HBM Hit 可以省去 SSD I/O，但 Attention 仍需装载参与计算的 KV 到片上存储；实际 HBM 流量受 L2、Tile 复用和算子实现影响。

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

*图 6：模型与 I/O 重叠的概念时序，不代表所有波次都在第一波 Submit 后同时飞行。*

实际关键路径应区分提前量与数据就绪时间。若 SSD/传输耗时超过可重叠计算窗口，剩余等待仍会进入 TPOT；SSD IOPS、尾延迟、HBM 命中率和每层 Miss 数是核心变量。

## 8. 优化方向与验证方法

以下是工程研究建议，不是当前 Local Backend 已实现功能。

| 方向 | 消除什么开销 | 前提与代价 |
|---|---|---|
| SSD 直接 DMA 到最终 KV Pool | Local Staging → SM → 应用 HBM 的二次搬运 | 最终池的 SSD DMA 映射、4 KiB 对齐、Slot 生命周期和可见性；不能直接拿 CUDA 指针作 PRP |
| I/O + Attention 融合 | 本轮 Miss KV 绕 HBM 的一次额外加载 | 同一执行作用域内消费、分块 Online Softmax、Hit/Miss 合并、错误处理；可能让计算资源等待高延迟 SSD |
| 批量 Copy Engine 对照 | 评估 SM 搬运资源竞争是否必要 | 动态描述符处理、离散页提交成本、与计算重叠能力 |
| Ascend UDMA 路径验证 | 避免 Host 逐请求搬运/调度 | 先验证 950 的 DRAM→HBM，再独立评估 910C；不预设 SSD P2P 支持 |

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

*图 7：当前实现与两种优化设想对比；设想 B 不意味着可以忽略 SSD 完成语义或跨 Kernel 共享生命周期。*

### 验证矩阵

建议固定同一 SSD、GPU/NPU、PCIe/NUMA 拓扑、4 KiB 随机读取分布及队列数量，比较：

1. CUDA Local DRAM staging vs Local HBM staging vs RoCE DRAM staging（跨机单独统计）；昇腾 950 URMA 单独作为一组。
2. Queue Depth 256/512/1024（硬件和后端支持时），每批 1/16/64/255 个页，固定随机种子。
3. Pipelined vs Fused；分别记录 payload 实际读取（含重读）及 GPU Copy 开销。
4. 有/无并行 Attention 工作负载，记录 I/O 完成延迟 P50/P95/P99、IOPS、有效 GB/s、CPU 占用、SM/AIV 活动、PCIe/RoCE/UDMA 流量与 HBM 带宽。
5. 端到端固定模型、上下文、并发和输出长度，测 TTFT、TPOT、吞吐、HBM 命中率，以及 I/O 未被覆盖的关键路径耗时。
6. 正确性：每页内容比对、CQ 错误、超时、取消、Slot 重用和并发冲突；对 Fused 不得在 Success 之前消费数据。

理论有效吞吐 = 成功完成的唯一 4 KiB 页数 × 4096 / 测量时间；不要把重读字节算作有效吞吐。以上只是验证方案，本次未执行平台实测。

### 安全复现入口

- [官方 CUDA Local 示例](https://github.com/MiniMax-AI/MFlashKV#local-ssd)：`make -j cuda-local ARCH=sm_90 DEPTH=256`，在支持的 NVIDIA 平台编译。
- [官方 Ascend 示例](https://github.com/MiniMax-AI/MFlashKV#ascend)：`make -j ascend`，需匹配 CANN、ACLSHMEM、HCCP 与 URMA 依赖；README 报告验证 CANN 9.2.0 / hcomm 9.2.2 头文件。
- [Target 配置](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md)：Exclusive 默认接管完整 Controller，Shared 为实验性 CUDA Local + DRAM 模式。
- 仅使用独立离线测试盘；先确认 SSD BDF、序列号、挂载和 Swap。原始块写入可覆盖文件内容及分区元数据，不能直接在生产业务盘执行示例。先做只读校验，停止 Link 后按官方 STOP/恢复流程操作。

## 9. 适用场景与局限

- **适用：** 稀疏 Attention 长上下文、低 HBM 命中导致容量受限、动态离散 4 KiB 读写，以及已有可覆盖 I/O 的计算窗口。
- **不一定适用：** 大块连续拷贝、Dense Attention 全量历史 KV 高频读取、短上下文/高 HBM 命中、缺乏适配硬件及安全离线 SSD 的环境。
- **建议：** 先验证设备控制 I/O 与实际数据通路，再做缓存/预取；最后按端到端 TPOT 与正确性决定是否替换搬运引擎或融合算子。

## 10. 参考资料

- [MFlashKV 论文](https://arxiv.org/abs/2612.09588)；模型与 SSD 分层存储协同设计。
- [MFlashKV 官方 README](https://github.com/MiniMax-AI/MFlashKV)；后端能力、构建和运行示例。
- [IoLink / IoBatch API](https://github.com/MiniMax-AI/MFlashKV/blob/main/API_IOLINK.md)；请求、Read Policy、Graph、内存注册和完成语义。
- [DESIGN.md](https://github.com/MiniMax-AI/MFlashKV/blob/main/DESIGN.md)；统一传输抽象。
- [Target README](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md)；DRAM/HBM、Shared、URMA 的具体边界。
- [CUDA Programming Guide：Unified Memory / Copy Engine](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html)；常规拷贝与设备侧直接访问。
- [CUDA Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)；异步 Global-to-Shared 搬运。

> 源码审阅基于 2026-12-26 查询的公开 main 分支，关键文件为 `src/cuda/local.cuh`（blob a2da7d8c）、`src/cuda/queue.cuh`（blob ffbb180f）、`target/mflashkv_target.c`（blob aa4c0794）和 `src/cuda/batch.cuh`。后续版本可能调整实现。
