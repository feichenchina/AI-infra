# 昇腾 CCU：集合通信硬件卸载与推理优化

**CCU（Collective Communication Unit，集合通信处理器）是昇腾 950 NPU 引入的专用硬件通信引擎，部署在 IO Die 上，专门负责 NPU 之间的集合通信，包括数据搬运、数据规约、地址交换和同步控制。**

它的核心价值是将集合通信从 AI CPU、AI Vector 等计算单元卸载到独立硬件，实现计算与通信资源解耦，同时减少 HBM 和片上总线的带宽竞争。

## 一、CCU 在昇腾芯片中的位置

![CCU 在昇腾芯片中的位置](assets/architecture.svg)

*昇腾 950 CCU 逻辑架构示意图，非官方物理芯片布局图。*

这里需要区分几个概念：

| 组件 | 定位 | 主要作用 |
|---|---|---|
| AI Cube | 硬件计算单元 | 矩阵乘法 |
| AI Vector（AIV） | 硬件计算单元 | 向量运算，也可执行通信任务 |
| AI CPU | 芯片内处理器 | 通用计算、控制及通信任务编排 |
| **CCU** | **专用硬件通信引擎** | **集合通信执行与规约** |
| UB / 灵衢 | 互联体系 | 芯片间数据传输 |
| HCCL | 软件通信库 | 通信算法选择、编排与调用 |

简单来说，**HCCL 决定怎么通信，CCU 负责执行通信，灵衢提供通信通道。**

## 二、为什么需要 CCU？

传统的集合通信存在三个主要问题：

- **计算资源抢占：** AIV 执行通信任务时，会与模型计算算子争抢 Vector 资源。
- **访存带宽抢占：** 通信过程中的中间数据可能反复读写 HBM。
- **软件调度开销：** 通信任务的构造、下发、同步存在额外开销。

CCU 通过独立的硬件执行单元、片上缓存和专用指令集来解决这些问题。

![传统 AIV 通信方式与 CCU 通信方式](assets/comparison.svg)

*计算与通信使用独立执行单元，但仍可能共享部分访存资源。*

## 三、CCU 内部硬件架构

根据昇腾 CANN 官方技术解读，CCU 主要由 CCUM 和 CCUA 两类单元组成。

![CCU 内部硬件架构](assets/internal.svg)

*CCU 功能模块示意，非实际硬件连线图。*

| 硬件单元 | 全称 | 作用 |
|---|---|---|
| CCUM | 控制单元 | 解析并控制通信任务 |
| CCUA | 数据处理单元 | 数据传输与规约计算 |
| MS | Memory Slice | 4 KB 片上缓存，减少中间数据访存 |
| GSA | Gather Scatter Address | 保存访存地址 |
| Xn | General Purpose Register | 保存数据长度、循环控制信息 |
| CKE | Checklist Entry | 16 bit 同步寄存器，实现 NPU 间同步 |

**CCU 并不是一个简单的 DMA 搬运引擎，而是具有专用指令集、计算能力和逻辑控制能力的可编程通信处理器。**

## 四、CCU 如何执行 Reduce？

假设有四张 NPU 卡，需要将四张卡的数据求和，结果保存在 NPU 0 上。

![CCU 执行 Reduce 的数据路径](assets/reduce.svg)

*Reduce 简化数据路径：远端数据进入 CCU 片上缓存，完成规约后写回本地 HBM。*

CCU 可以直接将远端数据读取到片上 MS 缓存，与本地数据完成规约，再将结果写回 HBM，减少中间结果反复写入 HBM 的开销。

## 五、CCU、AIV、AICPU 通信有什么区别？

| 对比项 | AICPU 通信 | AIV 通信 | CCU 通信 |
|---|---|---|---|
| 任务组织 | AI CPU | AI Vector | 专用 CCU |
| 数据搬运 | 调度通信硬件 | Vector 参与 | CCU 调度 |
| 规约计算 | 依赖相关硬件 | Vector 参与 | CCUA |
| 占用 Vector 资源 | 通常不直接占用 | 是 | 否 |
| 独立通信缓存 | 非 CCU MS | 非 CCU MS | 支持 |
| 计算通信并行 | 支持 | 存在资源竞争 | 资源隔离程度更高 |
| 通信调度 | 软件参与较多 | 核上程序 | 专用指令执行 |

## 六、CCU 对大模型推理有什么价值？

CCU 支持 AllReduce、ReduceScatter、AllGather、AlltoAll、AlltoAllv、Broadcast 等集合通信操作。

| 并行策略 | 主要通信算子 | CCU 潜在收益 |
|---|---|---|
| TP 张量并行 | AllReduce | 降低逐层通信时延 |
| EP 专家并行 | AlltoAll / AlltoAllv | 降低 MoE Dispatch、Combine 开销 |
| SP 序列并行 | AllGather、ReduceScatter | 提升计算通信重叠效率 |
| DP 数据并行训练 | AllReduce | 降低梯度同步开销 |
| PP 流水线并行 | Send / Recv | 需确认具体通信引擎支持情况 |

对于 DeepSeek 这类 MoE 模型，我认为尤其值得关注以下三个方向：

**1. TP AllReduce 低时延优化**

Decode 阶段每生成一个 Token，都可能涉及多层集合通信。降低单次小包通信时延，有助于降低 TPOT。

**2. EP AlltoAll 通信优化**

将专家路由中的通信搬运卸载至 CCU，减少通信与专家计算之间的资源竞争。

**3. 计算通信 Overlap**

AI Core 执行 Attention 或 FFN 计算的同时，CCU 执行满足依赖条件的通信任务，提高计算资源利用率。

不过，硬件支持 CCU 不代表所有 HCCL 算子都默认使用 CCU，实际收益还取决于 CANN 版本、通信算法、消息大小、物理拓扑及通信引擎选择策略。

## 七、CCU 与 NVIDIA 技术的对应关系

| 昇腾 | NVIDIA 近似对应能力 |
|---|---|
| HCCL | NCCL |
| AI Core | SM |
| UB / 灵衢 | NVLink / NVSwitch 互联体系 |
| CCU | NCCL Copy Engine Collective、NVLink SHARP 等部分通信卸载能力 |

CCU 在 NVIDIA 体系中没有完全一一对应的组件。Copy Engine 偏向数据搬运，SHARP 偏向网络内规约，而 CCU 将通信控制、搬运、同步及规约能力集成到了 NPU 的专用硬件单元中。

## 八、官方技术资料

- [昇腾 950 NPU 架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=32)：第 4.6.4 节 CCU。
- [集合通信处理器（CCU）技术解读文档](https://cann.csdn.net/69d4b15854b52172bc67789d.html)：重点介绍硬件架构、指令集和通信执行机制。
- [HCCL 开源代码](https://github.com/hicann/hccl)：通信算法及软件实现。
- [昇腾 NPU 硬件指南](https://ascend-inference-wiki.readthedocs.io/zh-cn/latest/explanations/ascend-npu-hardware/)：不同通信引擎的区别。

**从推理性能优化的角度来看，CCU 最重要的意义不是单纯提高卡间通信带宽，而是将集合通信从计算核中解耦，降低通信时延、访存开销和计算资源竞争。**
