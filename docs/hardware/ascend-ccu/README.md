# 昇腾 CCU：集合通信硬件卸载与推理优化

**CCU（Collective Communication Unit，集合通信处理器）是昇腾 950 NPU 引入的专用硬件通信引擎，部署在 IO Die 上，专门负责 NPU 之间的集合通信，包括数据搬运、数据规约、地址交换和同步控制。**

它的核心价值是将集合通信从 AI CPU、AI Vector 等计算单元卸载到独立硬件，实现计算与通信资源解耦，同时减少 HBM 和片上总线的带宽竞争。

## 一、CCU 在昇腾芯片中的位置

![CCU 在昇腾芯片中的位置](assets/architecture.svg)

*昇腾 950 CCU 逻辑架构示意图，非官方物理芯片布局图。*

这里需要区分几个概念：

![昇腾 CCU 与芯片组件的关系](assets/table-components.svg)

<details>
<summary>查看可复制的文本表格</summary>

<table width="100%">
  <thead>
    <tr>
      <th width="170" align="left">组件</th>
      <th width="200" align="left">定位</th>
      <th width="450" align="left">主要作用</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>AI Cube</td>
      <td>硬件计算单元</td>
      <td>矩阵乘法</td>
    </tr>
    <tr>
      <td>AI Vector（AIV）</td>
      <td>硬件计算单元</td>
      <td>向量运算，也可执行通信任务</td>
    </tr>
    <tr>
      <td>AI CPU</td>
      <td>芯片内处理器</td>
      <td>通用计算、控制及通信任务编排</td>
    </tr>
    <tr>
      <td><strong>CCU</strong></td>
      <td><strong>专用硬件通信引擎</strong></td>
      <td><strong>集合通信执行与规约</strong></td>
    </tr>
    <tr>
      <td>UB / 灵衢</td>
      <td>互联体系</td>
      <td>芯片间数据传输</td>
    </tr>
    <tr>
      <td>HCCL</td>
      <td>软件通信库</td>
      <td>通信算法选择、编排与调用</td>
    </tr>
  </tbody>
</table>

</details>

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

![CCU 内部硬件单元及作用](assets/table-internal.svg)

<details>
<summary>查看可复制的文本表格</summary>

<table width="100%">
  <thead>
    <tr>
      <th width="140" align="left">硬件单元</th>
      <th width="260" align="left">全称</th>
      <th width="420" align="left">作用</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>CCUM</td>
      <td>控制单元</td>
      <td>解析并控制通信任务</td>
    </tr>
    <tr>
      <td>CCUA</td>
      <td>数据处理单元</td>
      <td>数据传输与规约计算</td>
    </tr>
    <tr>
      <td>MS</td>
      <td>Memory Slice</td>
      <td>4 KB 片上缓存，减少中间数据访存</td>
    </tr>
    <tr>
      <td>GSA</td>
      <td>Gather Scatter Address</td>
      <td>保存访存地址</td>
    </tr>
    <tr>
      <td>Xn</td>
      <td>General Purpose Register</td>
      <td>保存数据长度、循环控制信息</td>
    </tr>
    <tr>
      <td>CKE</td>
      <td>Checklist Entry</td>
      <td>16 bit 同步寄存器，实现 NPU 间同步</td>
    </tr>
  </tbody>
</table>

</details>

**CCU 并不是一个简单的 DMA 搬运引擎，而是具有专用指令集、计算能力和逻辑控制能力的可编程通信处理器。**

## 四、CCU 如何执行 Reduce？

假设有四张 NPU 卡，需要将四张卡的数据求和，结果保存在 NPU 0 上。

![CCU 执行 Reduce 的数据路径](assets/reduce.svg)

*Reduce 简化数据路径：远端数据进入 CCU 片上缓存，完成规约后写回本地 HBM。*

CCU 可以直接将远端数据读取到片上 MS 缓存，与本地数据完成规约，再将结果写回 HBM，减少中间结果反复写入 HBM 的开销。

## 五、CCU、AIV、AICPU 通信有什么区别？

![AICPU、AIV、CCU 通信机制对比](assets/table-communication.svg)

<details>
<summary>查看可复制的文本表格</summary>

<table width="100%">
  <thead>
    <tr>
      <th width="180" align="left">对比项</th>
      <th width="210" align="left">AICPU 通信</th>
      <th width="200" align="left">AIV 通信</th>
      <th width="230" align="left">CCU 通信</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>任务组织</td>
      <td>AI CPU</td>
      <td>AI Vector</td>
      <td>专用 CCU</td>
    </tr>
    <tr>
      <td>数据搬运</td>
      <td>调度通信硬件</td>
      <td>Vector 参与</td>
      <td>CCU 调度</td>
    </tr>
    <tr>
      <td>规约计算</td>
      <td>依赖相关硬件</td>
      <td>Vector 参与</td>
      <td>CCUA</td>
    </tr>
    <tr>
      <td>占用 Vector 资源</td>
      <td>通常不直接占用</td>
      <td>是</td>
      <td>否</td>
    </tr>
    <tr>
      <td>独立通信缓存</td>
      <td>非 CCU MS</td>
      <td>非 CCU MS</td>
      <td>支持</td>
    </tr>
    <tr>
      <td>计算通信并行</td>
      <td>支持</td>
      <td>存在资源竞争</td>
      <td>资源隔离程度更高</td>
    </tr>
    <tr>
      <td>通信调度</td>
      <td>软件参与较多</td>
      <td>核上程序</td>
      <td>专用指令执行</td>
    </tr>
  </tbody>
</table>

</details>

## 六、CCU 对大模型推理有什么价值？

CCU 支持 AllReduce、ReduceScatter、AllGather、AlltoAll、AlltoAllv、Broadcast 等集合通信操作。

![CCU 对各并行策略的潜在收益](assets/table-inference.svg)

<details>
<summary>查看可复制的文本表格</summary>

<table width="100%">
  <thead>
    <tr>
      <th width="185" align="left">并行策略</th>
      <th width="225" align="left">主要通信算子</th>
      <th width="410" align="left">CCU 潜在收益</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>TP 张量并行</td>
      <td>AllReduce</td>
      <td>降低逐层通信时延</td>
    </tr>
    <tr>
      <td>EP 专家并行</td>
      <td>AlltoAll / AlltoAllv</td>
      <td>降低 MoE Dispatch、Combine 开销</td>
    </tr>
    <tr>
      <td>SP 序列并行</td>
      <td>AllGather、ReduceScatter</td>
      <td>提升计算通信重叠效率</td>
    </tr>
    <tr>
      <td>DP 数据并行训练</td>
      <td>AllReduce</td>
      <td>降低梯度同步开销</td>
    </tr>
    <tr>
      <td>PP 流水线并行</td>
      <td>Send / Recv</td>
      <td>需确认具体通信引擎支持情况</td>
    </tr>
  </tbody>
</table>

</details>

对于 DeepSeek 这类 MoE 模型，我认为尤其值得关注以下三个方向：

**1. TP AllReduce 低时延优化**

Decode 阶段每生成一个 Token，都可能涉及多层集合通信。降低单次小包通信时延，有助于降低 TPOT。

**2. EP AlltoAll 通信优化**

将专家路由中的通信搬运卸载至 CCU，减少通信与专家计算之间的资源竞争。

**3. 计算通信 Overlap**

AI Core 执行 Attention 或 FFN 计算的同时，CCU 执行满足依赖条件的通信任务，提高计算资源利用率。

不过，硬件支持 CCU 不代表所有 HCCL 算子都默认使用 CCU，实际收益还取决于 CANN 版本、通信算法、消息大小、物理拓扑及通信引擎选择策略。

## 七、CCU 与 NVIDIA 技术的对应关系

![昇腾与 NVIDIA 技术对应关系](assets/table-nvidia.svg)

<details>
<summary>查看可复制的文本表格</summary>

<table width="100%">
  <thead>
    <tr>
      <th width="220" align="left">昇腾</th>
      <th width="600" align="left">NVIDIA 近似对应能力</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>HCCL</td>
      <td>NCCL</td>
    </tr>
    <tr>
      <td>AI Core</td>
      <td>SM</td>
    </tr>
    <tr>
      <td>UB / 灵衢</td>
      <td>NVLink / NVSwitch 互联体系</td>
    </tr>
    <tr>
      <td>CCU</td>
      <td>NCCL Copy Engine Collective、NVLink SHARP 等部分通信卸载能力</td>
    </tr>
  </tbody>
</table>

</details>

CCU 在 NVIDIA 体系中没有完全一一对应的组件。Copy Engine 偏向数据搬运，SHARP 偏向网络内规约，而 CCU 将通信控制、搬运、同步及规约能力集成到了 NPU 的专用硬件单元中。

## 八、官方技术资料

- [昇腾 950 NPU 架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=32)：第 4.6.4 节 CCU。
- [集合通信处理器（CCU）技术解读文档](https://cann.csdn.net/69d4b15854b52172bc67789d.html)：重点介绍硬件架构、指令集和通信执行机制。
- [HCCL 开源代码](https://github.com/hicann/hccl)：通信算法及软件实现。
- [昇腾 NPU 硬件指南](https://ascend-inference-wiki.readthedocs.io/zh-cn/latest/explanations/ascend-npu-hardware/)：不同通信引擎的区别。

**从推理性能优化的角度来看，CCU 最重要的意义不是单纯提高卡间通信带宽，而是将集合通信从计算核中解耦，降低通信时延、访存开销和计算资源竞争。**
