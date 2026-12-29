# MFlashKV 在昇腾 910C 上是否支持？硬件能力、950DT 实现差异与适配路线

> **分析日期：** 2026-12-29  
> **分析对象：** [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 当前公开的 Ascend AIV / UDMA 后端与 Target 实现；910C（Atlas A3）作为候选适配平台，与 950DT 对比。  
> **证据边界：** 上游 README、Makefile、设备端队列源码及 Target 文档可确认软件支持范围；本文未在 910C 实机进行底层验证，不把“未支持”直接等同于“硬件不可能实现”。  
> **关联文档：** [MFlashKV 专题](README.md) · [NVMe → HBM 数据通路](nvme-hbm-data-path.md) · [GPU 访问 SSD Doorbell](doorbell-mmio-mapping.md) · [950DT 实测与 SSD Passthrough 路线](ascend-950dt-rfc-evaluation.md)

**MFlashKV 能否在昇腾 910C 上使用，需要区分两个问题：MFlashKV 软件是否支持昇腾 910C，以及 910C 硬件是否能够支持设备侧自主 NVMe I/O。**

如果只是实现 KV Cache 的 SSD 卸载，910C 在原理上可以通过 Host 实现；但如果要完整复用 MFlashKV 的核心能力，即由加速卡侧自主发起、管理 SSD I/O，则不能简单认为支持 PCIe、DMA 或 RDMA 就等于支持 MFlashKV。

还要区分两种“直通”：绕过 CPU 核逐次调度，与绕过 Host DRAM 让 SSD 直接 DMA 到 HBM。它们是不同的能力，950DT 当前开源实现已具备前者，但仍采用 Host DRAM 暂存。

## 一、结论：目前 MFlashKV 不原生支持 910C

根据 [MFlashKV 官方开源仓库](https://github.com/MiniMax-AI/MFlashKV#ascend)，昇腾侧明确列出的是 **Ascend 950 AIV（950DT 路线）**，并未包含 910C。昇腾后端依赖 AIV、UDMA、URMA 等能力，并不是任意型号都能运行的通用 Ascend C 算子实现。

<p align="center"><img src="assets/910c-table-platforms.svg" alt="硬件平台支持范围" width="100%"></p>

<details><summary>查看可复制表格</summary>

| 硬件平台 | MFlashKV 支持情况 | 实现方式 |
| --- | --- | --- |
| NVIDIA Ampere 及更新架构 | 支持 | PCIe Local / RoCEv2（需满足各后端条件） |
| AMD GPU | 支持 | ROCm XIO + RoCEv2 |
| 摩尔线程 S5000 | 支持 | MUSA + RoCEv2 |
| Ascend 950DT | 支持 | AIV + UDMA + URMA（Host DRAM） |
| Ascend 910C | 未支持 | 需要适配新的传输后端 |
| Ascend 910B | 未支持 | 需要适配新的传输后端 |

</details>

这里的“不支持”特指当前上游软件没有提供针对该型号的原生后端及验证说明，不代表已证实 910C 或 910B 在硬件上绝对无法实现类似功能。NVIDIA、AMD、摩尔线程的支持也以各自平台的通信库、驱动、硬件和拓扑条件为前提。

## 二、为什么 950DT 支持，而 910C 尚未支持？

核心区别不是算力、HBM 容量或者 PCIe 带宽，而是 **NPU 能否自主发起和管理 SSD I/O 请求**。

<p align="center"><img src="assets/910c-950dt-io-path.svg" alt="910C 传统 Host 发起与 950DT MFlashKV AIV 发起的控制路径、数据路径对比" width="100%"></p>

*图 1：两条路径都经过 Host DRAM 暂存；关键区别是 CPU 核是否参与每次 NVMe I/O 的提交与完成处理。图中是代表性逻辑路径，不是特定 A3/950DT 服务器的已验证物理布线。*

### 1. 传统 910C KV Cache 卸载方式

以从 SSD 恢复一页 4 KiB KV 数据 B 到 NPU HBM 为例：

1. **判断缺页：** 推理引擎判断需要加载哪些 KV Block，为 B 分配 HBM 目标位置。
2. **Host 提交 I/O：** Host CPU 通过 NVMe 驱动提交 I/O 请求，将命令写入 SQ（Submission Queue，提交队列），访问 SSD 的 [Doorbell](doorbell-mmio-mapping.md)（门铃寄存器，通知 SSD 新命令已就绪）。
3. **第一段 DMA：** SSD 将数据 B DMA（Direct Memory Access，直接内存访问）到 Host DRAM，并写入 CQ（Completion Queue，完成队列）；Host 处理 I/O 完成。
4. **H2D：** 通过 Host-to-Device 搬运，将 B 从 Host DRAM 搬运到 NPU HBM，等到对应设备任务完成并满足可见性要求。
5. **计算：** NPU 执行 Attention，消费已经在 HBM 中就绪的 KV 数据。

SQ/CQ 存的是命令描述符与完成状态，不是 KV payload；B 存放于单独的 DRAM 数据缓冲区。传统方式下 SSD 本身也通过 DMA 搬运，并不是 CPU 核逐字节复制数据。

这种方式的问题是 CPU 参与 I/O 调度，且设备侧计算与 SSD 读取之间需要额外的协调。Host 异步 I/O、批处理与独立 H2D Stream 仍能降低开销、重叠计算，但不能因此变成设备自主提交。

### 2. 950DT 的 MFlashKV 实现方式

950DT 的 MFlashKV 通过 AIV（AI Vector Core）驱动 UDMA（UB 体系中的 DMA 传输/队列机制），访问同机 CPU URMA（统一远程内存访问）Endpoint 导出的 NVMe 队列、Doorbell 和数据缓冲区。

其关键能力包括：

- AIV 自主提交 NVMe SQ 请求。
- 通过 UDMA 访问 SSD Doorbell（由 CPU Target 导出映射）。
- 设备侧查询 CQ 完成状态。
- 异步搬运 KV Cache 至 HBM。
- 实现 SSD I/O 与模型计算重叠的可能性（取决于预取窗口和调度，并非自动保证）。

沿用上面同一页 B：

1. **初始化：** Host Target 创建 NVMe 队列及 DRAM 暂存 Slot，把 SQ、CQ、数据缓冲区及 SSD BAR Doorbell 对应的映射导出为 URMA Segment。CPU 仍负责初始化与地址映射。
2. **AIV 发起：** AIV 在设备侧生成 NVMe SQE，经 UDMA 写入 Host DRAM 中的 SQ，执行 SQ 回读保证顺序，再经 URMA 写 SSD SQ Doorbell。
3. **SSD DMA：** SSD 读取命令，根据命令内的数据地址把 B 搬到 Host DRAM 对应 Slot，并产生 NVMe CQE。
4. **AIV 完成查询与搬运：** AIV 经 UDMA 读 CQ，核对状态、Phase、CID；确认 SSD 成功完成后，继续将 DRAM 中的 B 搬运至最终 HBM 请求地址，更新请求状态及 CQ Doorbell。
5. **Attention 消费：** 通过 Stream 和完成状态保证 B 已经搬运且可见，才允许模型使用该 KV 页。NVMe 完成不等于最终 HBM 就绪。

**这里有一个非常重要的细节：950DT 当前开源实现仍然使用 Host DRAM 作为数据中转缓冲区，并不是 SSD 直接 DMA 到 NPU HBM。**

官方 [Target 文档的 Ascend / URMA 章节](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md#ascend--urma) 明确说明，Ascend URMA 后端仅接受 DRAM 缓冲区，并拒绝 `hbm=1` 配置。队列深度为 256，CPU UBCORE 导出 DRAM 与 Doorbell 映射；具体链路见 [950DT RFC 评测中的 Zero-DRAM 路径](ascend-950dt-rfc-evaluation.md)。

所谓 Zero-DRAM 路线中的“Zero”，是指不再需要大容量 DRAM KV Cache Pool，而**不是完全没有 Host DRAM 数据中转**。

因此，MFlashKV 的核心并不是一定要绕过 CPU 内存，而是尽可能绕过 Host CPU 的逐次 I/O 调度。相较传统 910C 路径，上述第 3 步 SSD → DRAM 并未消失，变化的是第 2 步命令提交、第 4 步完成处理及第二段数据搬运的控制者。

## 三、910C 具体缺少什么能力？

<p align="center"><img src="assets/910c-table-capabilities.svg" alt="910C 与 950DT 关键能力对比" width="100%"></p>

<details><summary>查看可复制表格</summary>

| 关键能力 | 910C | 950DT |
| --- | --- | --- |
| AI Core / AIV 计算 | 支持 | 支持 |
| 常规 DMA 数据搬运 | 支持 | 支持 |
| RDMA 通信 | 支持相关通信方案 | 支持 |
| NVMe SSD 卸载 | 可通过 Host 实现 | 支持 |
| MFlashKV 所需 UDMA 队列操作 | 未验证 | 已实现 |
| CPU URMA Endpoint 访问 | 未验证 | 已实现 |
| AIV 自主管理 NVMe I/O | 无公开适配实现 | 已实现 |
| MFlashKV 原生后端 | 未支持 | 支持 |

</details>

需要注意，**910C 支持 RDMA、SDMA 或 HCCS，并不代表它能够直接复用 950DT 的 UDMA 实现。**

MFlashKV 所需的是设备侧可编程的 I/O 控制能力，而不仅仅是数据搬运能力。目前公开资料不足以证明 910C 在硬件层面完全无法实现类似能力，但可以确定，现有 MFlashKV 开源后端没有提供这方面的支持。

### 直接源码证据：为什么不是简单换一个编译目标？

上游 [`src/ascend/Makefile`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/ascend/Makefile) 明确使用：

```makefile
ARCH := --npu-arch=dav-3510
# 设备侧编译参数另含：
# -DACLSHMEM_SOC_950
```

同时依赖匹配的 ACLSHMEM UDMA 设备端头文件 `shmemi_device_udma.h`、HCCP、libRA 和 liburma。官方 README 记录的验证组合为 CANN 9.2.0、hcomm 9.2.2 的 HCCP 头文件；不能据此推导同版本 910C 即可运行。

从源代码可以进一步看到，依赖不是简单的设备识别宏：

- [`src/ascend/queue_udma.cpp`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/ascend/queue_udma.cpp)：设备侧 AIV 操作 HCCP UDMA Jetty / WQE，提供 `write_sq()`、`read_cq()`、`ring()` 与 `read_pages()`，负责实际数据与控制事务。
- [`src/ascend/queue_protocol.hpp`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/ascend/queue_protocol.hpp)：`publish()` 生成 NVMe 命令，写 SQ、回读并敲门铃；`retire()` 查询 CQ、搬回成功页、记录状态，最后更新 CQ Doorbell；`submit()` / `finish()` 管理分波批次。
- [`src/ascend/link.cc`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/ascend/link.cc) 与 [`src/ascend/urma_host.cc`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/ascend/urma_host.cc)：主机侧创建 Link、打开 URMA Endpoint、准备通信资源与设备描述符。

即使 910C 能够编译普通 AIV 算子，也不能证明其能按照该实现直接操作 UDMA WQE、Doorbell、CQ，以及满足相同的内存顺序和完成语义。单改宏或编译架构并不足以实现移植。

## 四、能否通过软件适配让 910C 支持 MFlashKV？

可以分为三条技术路线。以下是工程判断，不是已经实现或验证的后端。

<p align="center"><img src="assets/910c-adaptation-routes.svg" alt="910C 的三条 MFlashKV 技术适配路线" width="100%"></p>

*图 2：直接移植保留 AIV/UDMA，Host Proxy 改由 CPU 执行 I/O，Device RDMA 则探索 910C 可用的设备侧通信原语。*

### 方案一：直接移植 950DT 后端（可行性低）

依赖 910C 是否具备对应的设备侧队列操作、地址访问和内存顺序能力，不能仅通过修改编译参数实现。若没有等价 UDMA/URMA 原语，就要替换底层通信实现。

### 方案二：新增 Host Proxy 后端（可行性高）

保留 MFlashKV 上层 IoLink / IoBatch、Submit / Finish 等接口设计，通过 CPU Proxy、SPDK 或 io_uring 完成 SSD I/O，再异步搬运至 HBM。此方案需要自己实现新的后端及 Host/Device 同步，不是当前上游可直接使用的选项。

它可以复用批量读写、分层 KV 管理和计算/I/O 重叠能力，但 **不能完整保留原生设备侧 I/O 自主发起能力**。更适合作为可落地基线，而不是证明 910C 已经支持 MFlashKV 原生后端。

### 方案三：新增 910C Device RDMA 后端（待验证）

参考 NVIDIA RoCEv2 后端，研究 910C 能否由 AIV 自主操作支持的 RDMA 队列，实现设备侧 I/O 请求提交。需要验证可用的 RDMA NIC 或通信引擎、设备态 WQE 生产与提交、完成查询、远端段访问及数据可见性。

如果只能由 Host 提交 RDMA 通信请求，本质上仍是 Host Proxy 模式。普通 Host 发起 RDMA 或 HCCL 集合通信成功，不能证明此路线成立。

<p align="center"><img src="assets/910c-table-routes.svg" alt="910C 三种适配方案对比" width="100%"></p>

<details><summary>查看可复制表格</summary>

| 对比项 | 直接移植 950DT | Host Proxy | Device RDMA |
| --- | --- | --- | --- |
| 软件落地难度 | 高 | 较低 | 高 |
| CPU 参与 I/O | 少 | 多 | 目标为少 |
| 保留设备侧 I/O 能力 | 是（若移植成功） | 否 | 有条件 |
| 910C 落地确定性 | 低 | 高 | 待验证 |
| 研究优先级 | 中 | 高 | 高 |

</details>

## 五、如何确认 910C 是否具备底层适配能力？

建议重点排查以下四个问题，而不是先去修改 MFlashKV 的代码。

<p align="center"><img src="assets/910c-table-verification.svg" alt="910C 底层能力验证清单" width="100%"></p>

<details><summary>查看可复制表格</summary>

| 验证项 | 需要确认的能力 |
| --- | --- |
| Device-initiated RDMA | AIV 能否自主提交 RDMA WQE（Work Queue Entry） |
| Doorbell | AIV 能否访问并触发外部设备 Doorbell |
| Completion Queue | AIV 能否轮询外部设备 CQ 并正确处理完成状态 |
| Peer DMA | SSD 或 NIC 能否直接访问 NPU HBM（独立可选能力） |

</details>

这里将 Peer DMA 单独列出：它决定是否有机会彻底去掉 DRAM 暂存；并非实现 950DT DRAM-backed 设备自主 I/O 的必要条件。

### 5.1 机器环境初步检查

在 910C / A3 Host 上执行。检查命令均为只读；需要按照实际 CANN 安装目录调整路径。

```bash
# 检查 UDMA / URMA / UBCORE 相关模块
lsmod | grep -Ei 'udma|urma|ubcore'

# 检查相关用户态通信库
ldconfig -p | grep -Ei 'urma|udma|hccp'

# 检查 CANN 相关接口
grep -RiE 'udma|urma|doorbell' \
    /usr/local/Ascend/ascend-toolkit/latest/include/

# 检查 PCIe 物理拓扑
lspci -tv

# 检查 RDMA 设备
rdma link show
ibv_devices
```

在已配置 CANN 与匹配 ACLSHMEM 源码/库的环境，还可以在 MFlashKV 仓库根目录执行：

```bash
make -C src/ascend check-deps
```

这些命令只能进行初步筛查，发现相关模块或库不代表 AIV 具备自主操作队列的能力；即使依赖检查通过，也不代表目标硬件受支持或版本兼容，最终仍需要通过最小算子进行验证。

### 5.2 建议的验证顺序（尚未实测）

1. **设备侧队列最小验证：** 在 910C 上确认能否由 AIV 自主生产 WQE、敲 Doorbell，实现对 Host 注册测试内存的读写。
2. **完成状态与内存顺序验证：** AIV 轮询或读取 CQ，校验成功/失败状态，以及 DMA 完成后目标地址是否正确、可见。
3. **最小 NVMe 读路径：** 在专用离线 SSD 和设备队列上，验证从 SSD 读取单个 4 KiB 页 B → DRAM Slot → HBM，核对数据一致性，确保没有 Host 逐次 I/O 代理。
4. **性能基线：** 在同一台 910C 上对比 Host I/O + H2D 与候选 Device I/O，保持相同 SSD、块大小、队列深度、读写比例和工作集，统计 IOPS、GB/s、延迟 P50/P95/P99、CPU 占用及 NPU 算子资源占用；再评估引擎端 TTFT、TPOT 和吞吐。

Target 接管 NVMe Controller 可能使原文件系统不可访问，写入测试可能破坏数据。仅使用专用且可覆盖数据的离线 SSD，不在业务盘上直接运行 Target 接管或写入。本文没有提供未经验证的 910C DMA 配置或性能数字。

## 六、相关源码及官方证据

- [MFlashKV 官方仓库 / Ascend 后端](https://github.com/MiniMax-AI/MFlashKV#ascend)：支持范围、硬件要求、AIV/UDMA、CANN / ACLSHMEM/HCCP 依赖和读写示例。
- [SSD Target 实现说明 / Ascend URMA](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/README.md#ascend--urma)：DRAM 中转、拒绝 `hbm=1`、CPU URMA Endpoint、Doorbell 映射。
- [Ascend Makefile](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/ascend/Makefile)：`dav-3510`、`ACLSHMEM_SOC_950` 等硬件特定编译约束。
- [AIV UDMA 队列实现](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/ascend/queue_udma.cpp) · [队列协议](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/ascend/queue_protocol.hpp)：设备侧 WQE、NVMe SQ/CQ、Doorbell、DRAM-to-HBM 数据传输及完成状态。
- [Issue #13：vLLM / vLLM-Ascend 集成](https://github.com/MiniMax-AI/MFlashKV/issues/13#issuecomment-7579149478)：维护者说明仍需引擎侧 KV 存储管理、GPU 缓存管理、推理流程衔接及 PD 分离预热等能力；并非直接安装即可获得完整 KV 服务。
- [vLLM-Ascend RFC #25950](https://github.com/vllm-project/vllm-ascend/issues/25950) 与 [本仓库 950DT 实测分析](ascend-950dt-rfc-evaluation.md)：950DT 社区实测以及官方 Mooncake/Memcache SSD Passthrough 方向，不能直接外推为 910C 实测或已具备硬件支持。

## 七、总结

对于 910C，最值得研究的不是 SSD 能否直接访问 HBM，而是 **910C 是否具备 Device-initiated I/O（设备侧自主发起 I/O）的能力**。

即使 SSD 与 910C 之间不能实现 PCIe P2P，只要有等价的设备侧自主提交 I/O、查询完成状态和通过 DRAM 异步搬运数据的能力，理论上仍然可以实现类似 950DT 的 MFlashKV 架构。

反过来，即使 SSD 与 NPU 支持 PCIe P2P，如果 NPU 无法自主操作 I/O 队列，也无法完整复现 MFlashKV 的核心机制。

- **适用场景：** 以 Host Proxy 先建立 910C SSD KV 卸载基线，同时验证 910C Device RDMA 原语，作为后续设备侧 I/O 优化方向。
- **不适用场景：** 直接在 910C 上部署未经适配的 950DT 后端，或仅凭 PCIe/RDMA 能力将 950DT 的性能收益外推到 910C。

**当前结论：910C 软件层面尚未支持，硬件层面是否具备替代实现路径，需要进一步核查 CANN、HCCP、ACLSHMEM 和设备侧 RDMA 接口，并通过最小算子、数据一致性和端到端性能验证。**
