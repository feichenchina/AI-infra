# 昇腾 CCU：集合通信硬件卸载与推理优化

分析日期：2026-12-28。范围：昇腾 950、HCCL 集合通信及大模型推理。本文为架构分析，不代表实机性能验证。

## 1. CCU 是什么，为什么需要它？

CCU（Collective Communication Unit，集合通信处理器）是昇腾 950 的专用通信执行硬件。其价值不仅是数据搬运，还在于将通信控制、同步及规约从计算资源中解耦。HCCL 是软件通信库，CCU 是硬件执行引擎，UB（灵衢）提供互联通道。三者不是同一层次。

![CCU 逻辑架构](assets/architecture.svg)

图为逻辑关系而非物理 Die 布局；绿色代表计算，橙色代表通信执行，蓝色代表 HBM，紫色代表互联。

| 组件 | 作用 |
|---|---|
| AI Cube | 矩阵计算 |
| AI Vector（AIV） | 向量计算，也可承担通信任务 |
| AI CPU | 通用控制与任务编排 |
| CCU | 专用通信控制、搬运、规约与同步 |
| HCCL | 集合通信算法选择及编排 |
| UB | 芯片间互联 |

## 2. 跟踪一次 Reduce 的数据路径

假设四张 NPU 的输入分别为 [1,2]、[10,20]、[20,40]、[30,60]，将求和结果保存在 NPU 0 的输出 HBM。

![Reduce 数据路径](assets/reduce.svg)

1. **发起任务：** 上层调用 HCCL Reduce，通信库根据拓扑、数据类型、消息大小等条件选择算法与执行引擎。
2. **控制面：** 通信任务被编排并下发，包含源/目的地址、长度、规约类型及同步关系。具体指令生成和提交方式随版本变化。
3. **数据面：** 在示意的 CCU 路径中，远端输入通过 UB 进入通信处理路径，利用 MS 片上缓存暂存分块数据。
4. **规约：** CCUA 执行 SUM，将本地与远端数据合并，示例结果为 [61,122]。
5. **写回及同步：** 结果写入目的 HBM，通信任务完成并满足流依赖后，后续模型算子才能消费结果。

这是用于解释数据生命周期的简化示例，不代表 HCCL 实际采用中心化 Reduce 算法。真实算法可能分块、分阶段并行规约；片上暂存不意味着完全绕开 HBM。

## 3. CCU 内部机制

| 单元 | 作用 |
|---|---|
| CCUM | 通信指令与控制 |
| CCUA | 数据搬运与规约执行 |
| MS（Memory Slice） | 片上临时缓存 |
| GSA | 地址相关寄存器 |
| Xn | 通用寄存器 |
| CKE | 同步相关寄存器 |

CCU 不等同于普通 DMA：除搬运外还具有通信控制、同步和规约能力。MS 容量、寄存器数量、数据类型支持及指令约束需要以具体硬件白皮书为准；不将未重新核验的规格写成确定结论。

## 4. AIV、AICPU 与 CCU 的差异

![计算通信资源对比](assets/comparison.svg)

| 对比项 | AICPU 路径 | AIV 路径 | CCU 路径 |
|---|---|---|---|
| 控制执行 | AI CPU 参与 | Vector 程序 | 专用通信硬件 |
| 数据搬运 | 依赖通信硬件 | AIV 参与 | CCU 执行 |
| 规约 | 依实现而定 | Vector 参与 | CCUA 支持的操作 |
| Vector 资源竞争 | 依实现而定 | 存在 | 可避免直接占用 |
| HBM/互联竞争 | 可能 | 可能 | 仍可能 |

CCU 改变的是通信执行资源，而非消除全部通信成本。计算通信 Overlap 仍依赖数据依赖、调度和共享带宽。

## 5. 对 DeepSeek 等 MoE 模型的价值

| 并行策略 | 通信操作 | 优化关注点 |
|---|---|---|
| TP | AllReduce、AllGather、ReduceScatter | Decode 小包时延、逐层通信 |
| EP | AlltoAll / AlltoAllv | Dispatch、Combine、负载不均 |
| SP | AllGather、ReduceScatter | 通信计算重叠 |
| DP 训练 | AllReduce | 梯度规约吞吐 |
| PP | Send/Recv | 需核验具体引擎支持 |

TPOT 的收益取决于关键路径上未被隐藏的通信时延，而不是所有通信耗时的简单求和。EP 场景还要关注专家路由不均衡、消息大小分布以及计算与通信融合的实际实现。硬件具备 CCU 不代表所有 HCCL 操作均默认使用 CCU，更不能直接推导出端到端 TPS 增幅。

## 6. 如何验证是否真正使用 CCU

1. **确认环境：** 记录 NPU 型号、驱动、固件、CANN/HCCL 版本及实际互联拓扑。
2. **检查代码：** 在 HCCL 源码中检索 CCU、通信引擎选择、AllReduce 和 AlltoAll 的算法实现；按部署版本对应源码，不以主分支替代实际版本。
3. **微基准：** 固定卡数、拓扑、数据类型和消息大小，对比可用的通信执行路径，记录 P50/P95 时延及有效带宽。
4. **Profiling：** 检查通信任务类型、AI Vector 占用、通信与计算时间线；不能仅凭算子名称判断是否走 CCU。
5. **端到端：** 固定模型、并行策略、输入输出长度、并发和精度，对比 TTFT、TPOT P95、输出吞吐与单卡吞吐。

本文未确认特定 CANN 版本的强制切换参数，不提供未经验证的环境变量。融合 MoE 算子能否使用 CCU 也需独立验证。

## 7. 与 NVIDIA 的对应关系

HCCL 与 NCCL 均属于通信软件层；UB 与 NVLink/NVSwitch 可作互联层类比。NVIDIA Copy Engine Collective 偏向搬运卸载，SHARP 偏向网络内规约。它们与 CCU 的能力存在交集，但不是一一对应的硬件模块。

## 8. 结论与适用边界

优先关注通信处于关键路径、AIV 资源竞争明显的 TP/EP 推理场景。若瓶颈是 HBM 权重读取、专家计算或物理链路饱和，CCU 未必带来明显端到端收益。

## 参考资料

- [昇腾 950 NPU 架构白皮书（4.6.4 CCU）](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=32)
- [CANN CCU 技术解读](https://cann.csdn.net/69d4b15854b52172bc67789d.html)
- [HCCL 源码](https://github.com/hicann/hccl)
- [昇腾 NPU 硬件指南](https://ascend-inference-wiki.readthedocs.io/zh-cn/latest/explanations/ascend-npu-hardware/)

资料链接沿用原讨论，本次提交未重新联网核验；图为原创机制示意，非官方物理布局。
