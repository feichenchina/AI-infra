# GPU 为什么必须能访问 SSD Doorbell？——NVMe BAR、MMIO 与 CUDA 映射链路

本文解释 MFlashKV CUDA Local（模式 A）中的一个硬件前提：**GPU 必须能够访问 SSD Doorbell**。这里的“访问”不是读取 SSD 磁盘数据，而是 GPU Kernel 能够向 NVMe 控制器的 MMIO Doorbell 寄存器写入队列通知。

先给结论：

> MFlashKV 模式 A 要求 GPU 能映射并访问 NVMe 控制器暴露的 Doorbell MMIO 地址。它依赖 SSD 的 PCIe BAR 资源、Target Kernel 对 BAR 页的导出、NVIDIA CUDA 对 I/O Memory 的映射能力，以及平台允许 GPU 发起到该 PCIe 设备的 Peer MMIO 访问。它**不等于**要求 SSD 能把 payload DMA 到 GPU HBM；后者是模式 B 的额外要求。

## 1. Doorbell 到底是什么？

NVMe 控制器通过 PCIe 配置空间中的 BAR（Base Address Register）暴露寄存器空间。NVMe 控制器的寄存器包括控制/状态寄存器，以及用于通知队列进度的 Doorbell 寄存器。

对一个 I/O Queue Pair 来说，主机侧通常维护：

- **SQ（Submission Queue）**：GPU 写入 NVMe 命令描述符，例如 Read 命令、LBA、PRP 和 CID。
- **SQ Tail Doorbell**：GPU 更新它，通知 SSD 有新的 SQ Entry 可取。
- **CQ（Completion Queue）**：SSD 写入命令完成项，GPU 轮询它确认请求结果。
- **CQ Head Doorbell**：GPU 更新它，告知 SSD 主机已经消费到哪个 CQ Entry。

SQ/CQ 保存的是命令描述符和完成状态，不是 4 KiB KV payload。真正的 KV 数据通过 SSD DMA 写入指定的 staging buffer。

### 一次提交的控制路径

![GPU 通过 SQ Tail Doorbell 通知 NVMe SSD，并由 SSD DMA 搬运 KV Payload](assets/doorbell-control-path.svg)

**从上往下看时序，同一列始终是同一设备。**

1. **写入命令：** GPU 写 Host DRAM 中的 SQE。
2. **通知 SSD：** GPU 自己向 SSD BAR0 写 SQ Tail Doorbell，而不是 SQ 写 Doorbell。
3. **读取命令：** SSD 主动读取 SQE。
4. **搬运 KV：** SSD 从 NAND 读取数据，DMA 写入 Host DRAM Slot 7。
5. **反馈完成：** SSD 写 CQE。
6. **检查完成：** GPU 轮询 CQ，判断请求是否成功。
7. **写入最终 HBM：** GPU 从 Slot 7 读取 KV，经 SM 搬运至 HBM Page 42。
8. **确认消费：** GPU 更新 CQ Head Doorbell。

这里用单页成功 Read 的 Pipelined 路径示意，实际批量请求存在流水和重叠；默认 Fused 策略可在确认 CQ 快照前尝试复制，不能在成功状态与数据可见性满足前消费最终 KV。

- **蓝、紫、红色箭头：** 命令、状态与 MMIO 控制访问。
- **橙、绿色箭头：** KV payload 的移动方向。

因此，Doorbell 解决的是**通知 SSD“有新命令”**，并不承载 KV 数据。

## 2. Doorbell 在硬件上是什么？

Doorbell 是 NVMe 控制器 PCIe BAR 所映射的 MMIO（Memory-Mapped I/O）寄存器。它不是普通 DRAM，也不是 GPU HBM。

- **BAR**：PCIe 设备声明自己需要的地址窗口。主机固件/操作系统为它分配 PCIe 地址资源。
- **MMIO**：CPU 或具备相应设备访问能力的 PCIe 发起端，通过读写设备地址窗口与设备寄存器交互。
- **Doorbell**：NVMe BAR 寄存器窗口中的特定偏移，写入新的 SQ Tail / CQ Head 值会触发队列状态更新。

### 2.1 这些组件实际位于什么硬件上？

![典型 PCIe 独立 GPU 服务器的 CPU、DDR、Root Complex、Switch、GPU HBM 与 NVMe SSD 连接](assets/doorbell-physical-topology.svg)

图中灰线表示典型物理互连，红线表示 GPU 发起的 MMIO 写事务沿该互连到达 SSD BAR0。

- **CPU → Host DRAM：** 由 CPU 侧内存控制器（IMC）通过 DDR 接口连接。SQ、CQ 和模式 A 的 Slot 位于 Host DRAM。
- **CPU → GPU / SSD：** 通过 PCIe Root Complex、Root Port 与设备 PCIe 接口连接。图中采用同一 PCIe Switch 的一种典型拓扑。
- **GPU → HBM：** 通过 GPU 芯片内部的显存控制器及 HBM 接口访问，图中省略 GPU 内部互连细节。
- **SSD 控制器 → NAND：** 由 SSD 内部 Flash Controller 管理；Doorbell 则是 SSD 控制器的 MMIO 寄存器，不位于 NAND 中。

**CPU 参与初始化、设备配置和地址映射，但不代表 GPU 每次写 Doorbell 必须经过 CPU Core 执行软件。** 同一 Switch 下且平台允许 Peer 路由时，GPU 可以向 SSD 发起 PCIe MMIO 写，不需要 Host DRAM 中转。实际服务器也可能采用直接挂 Root Port、多个 Switch 或其他拓扑，不能把此图当作所有服务器的固定物理走线。

对 GPU 而言，关键不是“能不能访问 CPU 内存”，而是 NVIDIA GPU 和驱动能否把这段 PCIe I/O Memory 映射成 GPU 可用地址，并允许 GPU 发出的 PCIe 事务到达 SSD BAR。

## 3. MFlashKV 源码是怎样打通映射的？

这条链路分成 Target Kernel 和 CUDA Initiator 两端。

![初始化时由 CPU 和驱动建立映射，运行时由 GPU 跨 PCIe 写 SSD Doorbell](assets/doorbell-mmio-setup.svg)

**这不是把 SSD 寄存器复制到 GPU 内存，而是给 GPU 一个指向 SSD MMIO 窗口的可访问地址。** 初始化完成后，每次提交不需要 CPU 代敲 Doorbell。

### 3.1 Target Kernel：取得并导出 SSD BAR Doorbell 区域

MFlashKV Target 驱动在 SSD Host 侧接管 NVMe Controller，核心步骤包括：

1. 根据 SSD PCI BDF 找到对应 PCI 设备。
2. 启用 PCI Memory Resource，并申请 BAR0。
3. 使用 `pci_iomap()` 映射控制器 BAR。
4. 根据 NVMe CAP 中的 Doorbell Stride 计算 SQ/CQ Doorbell 偏移。
5. 通过字符设备的 `mmap` 接口，把 Doorbell 所在 BAR 页提供给 CUDA Initiator 映射。

源码入口：[`target/mflashkv_target.c`](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/mflashkv_target.c)（搜索 `pci_enable_device_mem`、`pci_request_region`、`pci_iomap`、`local_mmap`）。

### 3.2 CUDA Initiator：把 MMIO 页注册为 GPU 可访问地址

在 `src/cuda/local_host.cc` 的 `map_local()` 中，代码执行：

```cpp
void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                  MAP_SHARED, r.target_fd, offset);

cudaHostRegister(host, bytes,
                 cudaHostRegisterMapped |
                 cudaHostRegisterIoMemory);

void* device = nullptr;
cudaHostGetDevicePointer(&device, host, 0);
```

三个步骤分别是：

1. Linux `mmap`：从 MFlashKV Target 字符设备映射 Doorbell 所在 BAR 页。
2. CUDA `cudaHostRegister`：将这段地址注册给 CUDA；`cudaHostRegisterIoMemory` 表明它是 I/O Memory/MMIO，而不是普通 Host DRAM。
3. CUDA `cudaHostGetDevicePointer`：取得 GPU 侧可使用的映射地址，供 GPU Kernel 写 Doorbell。

随后 GPU 设备侧代码通过 Doorbell 指针更新 SQ Tail / CQ Head。源码可看：
- [`src/cuda/local_host.cc`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local_host.cc)：`map_local()`、`map_staging()`、`open_local_link()`。
- [`src/cuda/local.cuh`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local.cuh)：`post_local()`、`nvme_doorbell()`。

## 4. 必须具备哪些硬件与软件能力？

这里要区分“实现明确要求”和“平台需要实际验证的能力”，不要把某个常见配置误写成所有平台的绝对限制。

| 层次 | 必须具备的能力 | 为什么需要 | 如何验证 |
|---|---|---|---|
| NVMe PCIe 设备 | SSD 暴露有效的 BAR MMIO 资源，且包含 NVMe Doorbell 寄存器窗口 | Doorbell 本身就在控制器寄存器空间内 | `lspci -vv -s <SSD_BDF>` 查看 Region 0；结合 NVMe CAP / Doorbell Stride 和 BAR 长度确认窗口足够 |
| Target Kernel | 能启用/申请 SSD PCI BAR、映射 BAR，并通过 MFlashKV 字符设备导出对应页 | 将控制器 MMIO 资源安全地交给 Initiator 建立映射 | Target 模块加载日志；检查 `pci_iomap`、`local_mmap` 对应实现及映射是否成功 |
| CUDA Driver / API | 支持将该 I/O Memory 注册为 CUDA 映射地址，包括 `cudaHostRegisterIoMemory` 和设备指针映射 | 把 BAR MMIO 地址变成 GPU Kernel 可访问的地址 | 查询 CUDA 设备属性，并实际执行 MFlashKV `cudaHostRegister` / `cudaHostGetDevicePointer` |
| PCIe 路由 / GPU 平台 | GPU 发出的 Peer MMIO 访问能够经过 PCIe 拓扑到达 SSD BAR；平台不能阻断该访问 | CUDA 地址映射成功不代表实际 PCIe 事务一定可达 | 检查 GPU/SSD PCIe 拓扑、Root Port / Switch、ACS、IOMMU；运行实际 Doorbell 访问测试 |
| 权限与设备独占 | Target 管理进程具备所需设备访问权限；MFlashKV Target 要求受信任客户端和 `CAP_SYS_RAWIO` | Target 会直接管理 NVMe Controller、BAR 和队列，属于高权限操作 | 检查启动权限、设备节点权限和 Target 文档的安全约束 |

### 4.1 PCIe 拓扑、ACS、IOMMU 为什么会影响？

GPU 写 Doorbell 的访问属于 GPU 发起的 PCIe Peer MMIO 事务。事务必须经过 GPU 与 SSD 之间的 PCIe 路由结构到达 SSD BAR。

- **PCIe Root Complex / Switch**：决定 GPU 到 SSD 的事务如何路由。设备是否同一 Root、是否经过支持 Peer 路由的 Switch，会影响可达性。
- **ACS（Access Control Services）**：某些 ACS 重定向策略可能把 Peer 流量上送到 Root Complex，改变或阻断预期的 Peer 路径。
- **IOMMU**：其 DMA/设备隔离配置可能影响设备间访问。不能仅凭“已开启”或“已关闭”就下结论，必须结合平台、GPU 驱动和实际映射测试判断。

不要简单使用“GPU 和 SSD 在同一台机器”或“在同一个 PCIe Switch 下”作为成功依据。最终判据是：映射成功，并且 GPU 对 Doorbell 的设备写入能够被 NVMe 控制器正确观察到。

## 5. 它与 SSD→GPU HBM Peer DMA 有什么区别？

这是模式 A 和模式 B 最容易混淆的地方。

| 能力 | GPU 访问 SSD Doorbell（模式 A 已需要） | SSD DMA 到 GPU HBM（模式 B 额外需要） |
|---|---|---|
| 访问发起方 | GPU | SSD/NVMe Controller |
| 访问目标 | SSD BAR 中的 MMIO Doorbell | GPU HBM 中的 staging buffer |
| 访问目的 | 通知 SSD 提交队列有新命令 / 更新 CQ 消费位置 | 把 NVMe Read 得到的 payload 写入 GPU 显存 |
| 关键机制 | BAR/MMIO 映射、CUDA I/O Memory 注册、Peer MMIO 路由 | GPU DMA-BUF 导出、Target 导入与 DMA 映射、SSD↔GPU P2P DMA |
| 模式要求 | A、B 本地 CUDA 路径都需要 | B 才需要 |

![A/B 两种模式共享 GPU 到 SSD 的 Doorbell 写入，但 SSD DMA 的目标地址不同](assets/doorbell-mode-ab.svg)

两种模式的红色控制路径相同，橙色数据路径的终点不同。图中使用相同的 PCIe 拓扑作为对照；不同颜色代表共享物理链路上的不同事务，并非独立线缆。

- **模式 A：** SSD DMA 经 PCIe Switch、Root Complex 和内存控制器写入 Host DRAM Slot。之后 GPU 再通过 PCIe 读取该 Slot，由 SM 将 KV 写到最终 HBM 页。绿色箭头仅表示图中 GPU 内部的最后一段搬运。
- **模式 B：** SSD 通过 PCIe Peer DMA 写入 GPU HBM Slot，再由 GPU 将 Slot 数据搬到最终 HBM 页。当前 HBM staging 实现将 SQ、CQ 和暂存池一起置于 GPU HBM（见 [`map_staging()`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local_host.cc#L96-L136)）。这里省去的是 payload 在 Host DRAM 的中转以及相应的 Host→GPU 读取，不是 SQ/CQ 机制或 CPU 初始化。

**结论：模式 A 要求的是 GPU→SSD 的 Doorbell MMIO 访问，不要求 SSD→GPU HBM 的 payload Peer DMA。模式 B 在此基础上，额外要求反方向的 SSD→GPU HBM Peer DMA。两个方向、两个目标、两套映射机制，不能混为一个“P2P 支持”。**

## 6. 部署排查：按什么顺序检查？

以下命令用于收集线索，不能单独替代端到端验证。

### 第一步：确认 SSD BAR0

```bash
lspci -vv -s <SSD_BDF>
```

检查 Region 0 是否存在、是否为 Memory Resource，以及 BAR 长度是否覆盖 NVMe Doorbell 区域。MFlashKV Target 还会根据控制器 CAP 中的 Doorbell Stride 和队列数量校验 BAR 空间。

### 第二步：确认 PCIe 拓扑

```bash
lspci -tv
nvidia-smi topo -m
```

确认 GPU 和 SSD 分别挂在哪个 Root Port / PCIe Switch 下，是否跨 Root Complex。注意 `nvidia-smi topo -m` 不一定列出 NVMe 设备，需结合 `lspci -tv` 和 BDF 对照。

### 第三步：收集 ACS / IOMMU 配置

```bash
lspci -vv -s <PCIe_BRIDGE_BDF> | grep -A12 ACS
dmesg | grep -Ei 'IOMMU|DMAR|AMD-Vi'
cat /proc/cmdline
```

这一步是诊断线索，不建议未经平台验证就直接关闭 IOMMU 或修改 ACS。

### 第四步：检查 CUDA 映射能力并做实际验证

可以查询 CUDA 设备属性，例如 `cudaDevAttrHostRegisterSupported`，但它只说明设备对 Host Register 能力的支持情况，不等于证明特定 SSD BAR 可以被 GPU 访问。

最终需要在 MFlashKV 环境中完成：
1. Target 成功申请并映射 SSD BAR Doorbell 页；
2. CUDA 成功执行 `cudaHostRegister(..., cudaHostRegisterMapped | cudaHostRegisterIoMemory)`；
3. `cudaHostGetDevicePointer` 成功返回 GPU 可用地址；
4. GPU Kernel 能正确更新 SQ Tail Doorbell，并由 SSD 实际取走 SQE、完成 NVMe I/O；
5. CQ 完成状态正确返回，重复压力测试无丢命令、超时或数据错误。

**不要用“CUDA 注册成功”作为唯一验收标准；真正的验收是 GPU Doorbell 写入能够驱动 SSD 完成一条真实 NVMe 请求。**

## 7. 安全边界

Doorbell 和队列映射属于高权限设备控制接口。MFlashKV Target 文档指出，Doorbell 映射可能覆盖完整 PCI BAR 页，进而包含相邻 QID 的寄存器；直接访问队列和 BAR 会授予较广泛的控制器权限。应仅对专用、可独占的测试 SSD 和可信客户端开放，不要在承载业务文件系统的控制器上贸然实验。

## 8. 源码与官方资料

- [MFlashKV README：CUDA Local 构建要求](https://github.com/MiniMax-AI/MFlashKV#build)
- [MFlashKV `src/cuda/local_host.cc`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local_host.cc)
- [MFlashKV `src/cuda/local.cuh`](https://github.com/MiniMax-AI/MFlashKV/blob/main/src/cuda/local.cuh)
- [MFlashKV `target/mflashkv_target.c`](https://github.com/MiniMax-AI/MFlashKV/blob/main/target/mflashkv_target.c)
- [NVIDIA CUDA Runtime API：Host Memory Registration](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html)
- [NVIDIA CUDA Programming Guide：PCIe Peer-to-Peer Transfers](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
