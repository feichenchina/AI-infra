# LastKV：最后一层 KV 共享与模型训练机制

> 分析日期：2026-12-29。基于作者公开项目页、技术博客和代码入口；实验数据为作者报告，非本仓库独立复测。

**LastKV（Last Layer KV Cache is All You Need）是一种从模型架构层面减少 KV Cache 显存占用的技术。** 核心思想是：远端历史 Token 不再为每一层保留独立的 KV Cache，而是让所有层共享来自最后一层的历史表示。

作者报告部分模型实测 KV 显存下降 **82%～90%**，部分任务质量持平或提升。但它改变的是 Attention 的计算语义，而不只是缓存管理方式，因此不能直接作为现有 DeepSeek 权重的无损推理开关。

- [论文（OpenReview）](https://openreview.net/forum?id=7EzHdJarRE)
- [项目主页](https://zefancai.com/LastKV.github.io/)
- [作者中文技术解析](https://zefancai.com/blog/lastkv/)
- [GitHub 代码入口](https://github.com/Zefan-Cai/LastKV)

## 一、LastKV 解决什么问题？

传统 Transformer 中，每个 Token 经过一层 Attention，就会产生该层对应的 KV Cache。假设模型有 4 层，已经处理了 5 个远端历史 Token。

![传统 Transformer vs LastKV](assets/overview.svg)

传统 Transformer 的问题在于，模型层数越多，KV Cache 就越大。LastKV 则试图消除历史 KV Cache 在层数维度上的存储开销。

**它不是减少历史 Token 的数量，而是减少每个历史 Token 需要保存的 KV 层数。**

另外，传统模型的浅层只能读取历史 Token 在同一层产生的 KV；LastKV 让后续块的浅层也能使用此前块的深层表示，形成跨时间和深度的反馈。

## 二、LastKV 是如何工作的？

LastKV 并不是简单粗暴地删除前面所有层的 KV Cache，而是采用 Chunk（分块）机制。假设输入 16K Token，每 4K Token 划分为一个 Chunk，当前正在处理 Chunk 4。

![Chunk 分块与 KV 生命周期](assets/chunks.svg)

计算当前 Chunk 时，每一层 Attention 读取三部分数据：

- **远端历史（Chunk 1、2）：** 最后一层的共享 KV。
- **上一 Chunk（Chunk 3）：** 当前层 KV 与最后一层 KV 的加权混合。
- **当前 Chunk（Chunk 4）：** 当前层自己的 KV，块内执行因果 Attention。

具体执行过程：

1. **计算当前块：** 执行 4 层 Attention 和 FFN；在每层中拼接远端共享 KV、上一块混合 KV 和当前层本块 KV。Prefill 块内 Token 可并行计算。
2. **提交共享历史：** Chunk 4 完成最后一层计算后，将其最终层 KV 接入共享历史。
3. **推进窗口：** 释放 Chunk 3 的非共享逐层 KV；Chunk 4 成为新的上一块，继续保留其各层 KV 用于过渡。
4. **进入下一块：** Chunk 5 的浅层即可读取已经完成的深层历史，重复以上流程。自回归 Decode 仍依赖逐 Token 生成，不能将未来未生成的 Token 并行计算。

以前一块混合为例，论文使用每个 KV Head 的可学习 sigmoid 门控（下式简化表示）：

$$
\tilde K_{c-1}^{l}=(1-\alpha^l)K_{c-1}^{l}+\alpha^l K_{c-1}^{L}
$$

$$
\tilde V_{c-1}^{l}=(1-\alpha^l)V_{c-1}^{l}+\alpha^l V_{c-1}^{L}
$$

这样既保留了长上下文访问能力，又避免所有历史 Token 都需要逐层存储，同时缓解块边界上的特征突变。

上面以最直观的 `reusekv` 为例。作者还提出 `sharekv`（由最终层输出经过共享投影构造历史）和 `perlayerkv`（接收层使用自己的投影处理共享表示）。这些变体的实际缓存表示、临时投影开销及算子实现需要分别考虑，不能一概当成直接复用原始 KV。

## 三、为什么需要模型训练或者适配训练？

**LastKV 改变的不仅是 KV Cache 的存储方式，而是 Attention 的计算语义。**

传统 Transformer 中，每一层的 Q、K、V 都是经过独立训练的，具有特定的特征表达和匹配关系。如果直接将所有层的历史 KV 替换成最后一层的 KV，就改变了原有的 Q、K、V 匹配关系，导致模型计算结果发生变化。

### 3.1 为什么不同层的 KV Cache 不能直接替换？

假设一个模型有 4 层 Transformer，每一层都有独立的权重矩阵：

$$
Q_l=X_lW_l^Q,\qquad K_l=X_lW_l^K,\qquad V_l=X_lW_l^V
$$

- $X_l$：第 l 层的输入隐藏状态（Hidden State）。
- $W_l^Q,W_l^K,W_l^V$：第 l 层独立训练的投影权重。
- $Q_l,K_l,V_l$：第 l 层生成的 Query、Key、Value。

这里有两个非常关键的地方：**不同层的输入隐藏状态不同，不同层的投影权重也不同。**

![传统 Transformer 逐层 KV 生成](assets/layer-kv.svg)

因此，即使是同一个 Token，通常也有 $K_1\ne K_2\ne K_3\ne K_4$，V 同理。这些 KV 的维度即使完全一致，其数值和特征含义通常也不相同。

### 3.2 直接使用最后一层 KV 会发生什么？

Attention 的核心公式为：

$$
O_l=\operatorname{Softmax}\left(\frac{Q_lK_l^T}{\sqrt{d_k}}\right)V_l
$$

对于第一层 Attention，原本应该执行：

$$
O_1=\operatorname{Softmax}\left(\frac{Q_1K_1^T}{\sqrt{d_k}}\right)V_1
$$

如果直接采用 LastKV 的历史缓存共享机制，就会变成：

$$
O'_1=\operatorname{Softmax}\left(\frac{Q_1K_4^T}{\sqrt{d_k}}\right)V_4
$$

这里暂时只考虑远端历史 KV，忽略当前 Chunk 和过渡 Chunk。

![原始 Attention 与直接跨层替换](assets/attention.svg)

- **K 被替换：** Q 与 K 的点积发生变化，导致模型关注的历史 Token 及其权重发生变化。
- **V 被替换：** 即使 Attention 权重保持不变，最终提取出来的历史信息也发生了变化。

而第一层的输出又会传递给第二层，第二层传递给第三层，误差可能进一步传播。

### 3.3 举一个具体的数值例子

假设第一层正在计算当前 Token 对两个历史 Token 的 Attention，暂时忽略缩放系数，第一层的 Query 为 $Q_1=[1,0]$。

![跨层替换前后的 Attention 权重示例](assets/numeric.svg)

原始第一层的 Token A 的 K 为 [2,0]、Token B 的 K 为 [0,2]，QK 点积为 [2,0]，Softmax 为 [88.1%,11.9%]。

替换为最后一层 KV 后，假设 Token A 的 K 为 [0,2]、Token B 的 K 为 [2,0]，点积变为 [0,2]，Softmax 变为 [11.9%,88.1%]。

原本模型主要关注 Token A，替换 KV 后却变成了主要关注 Token B。这还仅仅是 K 发生变化带来的影响，尚未考虑 V 的变化。

上述数值是用于说明原理的构造示例，并非 LastKV 论文的实测数据。

### 3.4 LastKV 的训练到底在训练什么？

LastKV 的核心不是证明传统模型的最后一层 KV 可以直接替代其他层，而是**通过训练，让模型主动学习如何使用最后一层的 KV 来表达和读取历史信息。**

![LastKV 训练后的目标架构](assets/shared-training.svg)

![训练目标 · 作用](assets/table-training.svg)

<details>
<summary>展开可复制表格</summary>

| 训练目标 | 作用 |
| --- | --- |
| 各层 Query 适配 | 让不同层的 Q 正确读取最后一层的历史 K |
| 最后一层 Key 适配 | 让共享 K 能够被不同层的 Q 有效检索 |
| 最后一层 Value 适配 | 让共享 V 包含不同层所需要的历史信息 |

</details>

通过反向传播，模型可以调整相关权重及隐藏状态的表达方式，从而适应新的 Attention 架构。训练时共享历史仍处于计算图中，因此后续 Chunk 的损失也可以通过共享历史回传到生成这些历史表示的早期 Chunk，这种训练机制类似 BPTT（随时间反向传播）。上一块的混合门控也需要学习。

**相当于把最后一层 KV 从原本只服务于最后一层，变成服务于整个模型的共享历史记忆。**

### 3.5 是否必须从头训练模型？

不一定。存在三条技术路线。

![技术路线 · 训练成本 · 精度风险](assets/table-routes.svg)

<details>
<summary>展开可复制表格</summary>

| 技术路线 | 训练成本 | 精度风险 |
| --- | --- | --- |
| 直接替换 KV，不训练 | 无 | 高 |
| 基于已有权重适配训练 | 中等至高 | 待验证 |
| LastKV 架构从头训练 | 高 | 可通过完整训练优化 |

</details>

适配训练还可以进一步探索冻结部分权重、LoRA、知识蒸馏、继续预训练等方式。其中，作者公开的 8B 实验已验证持续预训练这一方向：从同一检查点出发，以相同语料（1.7T Token 语料规模）、训练序列长度 8K 和相同步数（18,432 步）比较标准 Transformer 和 LastKV，17 项评测平均分由 46.21 变为 48.62。

但 LoRA、冻结权重、蒸馏以及任意现有模型的低成本转换仍是待验证路线；上述结果不意味着能够无损地将任意模型转换为 LastKV。

## 四、到底能节省多少 KV Cache？

假设 L 为模型层数、T 为上下文长度、C 为 Chunk 大小、S 为单层单 Token 的 KV 字节数。

传统 Transformer：

$$
M_{\text{KV}}=L\times T\times S
$$

LastKV（整块完成后的持久缓存，等宽、去重存储，$T\ge C$）：

$$
M_{\text{KV}}=[T+(L-1)C]\times S
$$

显存占用比例为：

$$
R=\frac{1}{L}+\left(1-\frac{1}{L}\right)\frac{C}{T}
$$

当上下文长度远大于 Chunk 大小时，理论占用比例趋近于 1/L。若当前块尚未完成，还要计入当前块的逐层 KV 和计算工作区；如果 T 不足一个块，不存在历史压缩收益。

![模型层数 · 上下文 · Chunk · 持久 KV 占比 · 降低 · 压缩倍数](assets/table-capacity.svg)

<details>
<summary>展开可复制表格</summary>

| 模型层数 | 上下文 | Chunk | 持久 KV 占比 | 降低 | 压缩倍数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32K | 4K | 15.23% | 84.77% | 6.56× |
| 60 | 128K | 4K | 4.74% | 95.26% | 21.10× |
| 60 | 128K | 8K | 7.81% | 92.19% | 12.80× |
| 80 | 256K | 4K | 2.79% | 97.21% | 35.80× |
| 80 | 1024K | 4K | 1.64% | 98.36% | 61.13× |

</details>

例如 60 层、128K 上下文、4K Chunk 时，持久 KV 占比约 4.74%，节省约 95.26%，理论压缩约 21.10 倍（不代表实测性能）。GitHub Markdown 不运行聊天中的交互计算器，此处保留原公式、默认参数及多组对照值。

注意，这是理论持久 KV Cache 压缩比例，不代表整卡显存或端到端时延的改善比例。对于 MLA、混合注意力、不同 KV 宽度等架构，应按实际缓存结构重新计算。

## 五、实际测试效果

作者在 A100-SXM4 80GB 上测试自注意力 KV 显存，其中 3B 模型采用 128K 上下文、4K Chunk。

![3B 模型 KV Cache 显存占用](assets/memory.svg)

![指标 · 作者实验效果](assets/table-results.svg)

<details>
<summary>展开可复制表格</summary>

| 指标 | 作者实验效果 |
| --- | --- |
| KV Cache 显存占用 | 降低约 82%～90% |
| 4K 块语言模型训练步耗时 | 增加约 10%～13% |
| 8B · 17 项评测平均分 | 46.21 → 48.62 |
| 8B · HumanEval | 36.46 → 50.30 |

</details>

**数据口径：** 3B 和 1.5B 模型为随机初始化的配对模型，仅用于运行开销测试，不是模型质量验证。训练耗时以 32K 训练序列、4K Chunk 的同卡 Transformer 为基线，训练显存不由 1/L 公式约束。8B 质量评测是持续预训练后的结果，17 项中 10 项提升、7 项下降；MMLU-Redux 基线部分题目因格式问题未作答，平均分需要结合该限制解读。HumanEval 为 3-shot。数据来自作者博客及其引用的论文表 5、10–11。

## 六、LastKV 与其他 KV Cache 优化技术有什么区别？

实际上，KV Cache 可以从多个维度进行优化。

![技术 · 优化机制 · 优化维度](assets/table-dimensions.svg)

<details>
<summary>展开可复制表格</summary>

| 技术 | 优化机制 | 优化维度 |
| --- | --- | --- |
| LastKV | 减少历史 KV 存储层数 | Layer |
| SnapKV / H2O | 减少保留的历史 Token | Token |
| KV Quantization | 减少每个 KV 元素字节数 | 精度 |
| MLA | 通过低秩潜在表示减少 KV 大小 | 特征 |
| MFlashKV / LMCache | 转移 KV 到其他存储介质 | 存储 |
| Prefix Cache | 跨请求复用已经计算的 KV | 复用 |

</details>

LastKV 和 [MFlashKV](../mflashkv/README.md) 本质上并不冲突：

- LastKV 解决的是 **KV Cache 本身太大**的问题。
- MFlashKV 解决的是 **KV Cache 存在哪里、如何高效搬运**的问题。

理论上两者可以结合，进一步降低长上下文推理的存储压力。

### 为什么 MFlashKV 不需要训练，而 LastKV 需要？

![MFlashKV 改变存储位置，LastKV 改变计算数据](assets/offload-vs-sharing.svg)

![技术 · 改变存储位置 · 改变计算语义 · 通常需要训练](assets/table-semantics.svg)

<details>
<summary>展开可复制表格</summary>

| 技术 | 改变存储位置 | 改变计算语义 | 通常需要训练 |
| --- | --- | --- | --- |
| MFlashKV | 是 | 否 | 否 |
| LMCache | 是 | 否 | 否 |
| Prefix Cache | 可选 | 否 | 否 |
| PagedAttention | 是（布局） | 否 | 否 |
| KV 量化 | 可选 | 存在数值误差 | 不一定 |
| SnapKV | 否 | 是 | 通常不需要 |
| MLA | 否 | 是 | 是 |
| LastKV | 非核心目标 | 是 | 通常需要 |

</details>

需要注意，改变计算语义并不意味着一定要训练。例如 SnapKV 可以利用模型已有的 Attention 特性，在可接受的精度损失下直接裁剪 KV。但 LastKV 涉及大规模跨层特征替换，改动程度更深。

## 七、能否直接应用到 DeepSeek 和 vLLM？

**不能作为现有模型权重的无损开关直接应用。**

以 DeepSeek 的 MLA 架构为例，即使各层缓存的都是低秩压缩后的 KV latent，不同层的 latent 仍然由不同隐藏状态和投影权重生成。

![改造项 · 是否需要](assets/table-integration.svg)

<details>
<summary>展开可复制表格</summary>

| 改造项 | 是否需要 |
| --- | --- |
| 模型训练或适配训练 | 需要 |
| Attention 计算逻辑 | 需要 |
| KV Cache Manager | 需要 |
| Chunked Prefill 调度 | 需要 |
| Paged Attention 适配 | 需要评估 |
| PD 分离及 KV 传输 | 需要适配 |
| 专用硬件 | 原理上不强制要求 |

</details>

对于昇腾 910C 或 NVIDIA GPU，理论上均具备实现条件，但未验证 vLLM 或 vLLM-Ascend 已经支持 LastKV，也没有在这两类硬件上进行独立复测。

- **工程层面：** 可以尝试修改 KV Cache Manager、Attention 算子和 Block 映射，实现跨层 KV 共享。最近块各层缓存与远端共享缓存需要独立生命周期，不能按原逐层 Block 表直接释放。
- **模型层面：** 原有 DeepSeek 权重没有针对这种共享方式进行训练，无法保证模型精度。
- **性能层面：** 即使降低了 KV Cache 显存占用，也需要验证 TTFT（首 Token 时延）、TPOT（每输出 Token 时延）、吞吐及最大并发的实际收益。

工程验证建议（未实施）：

1. **基线对齐：** 同一权重、相同输入输出长度、同一硬件与并行策略，记录原模型输出质量和性能。
2. **训练与正确性验证：** 采用支持 LastKV 的模型检查点或进行适配训练；验证不同块边界的 Attention 与参考实现一致，测试长上下文检索、代码和工具调用。
3. **引擎适配：** 验证混合缓存布局、Block 引用计数及回收、Prefix Cache 命中、PD 分离传输的完整性和跨请求隔离。
4. **性能评估：** 分别测量实际 KV 字节数、HBM 读取量、峰值显存、TTFT、TPOT、吞吐及 SLA 下最大并发；对不同 Chunk 大小做对照。

代码入口以[作者仓库](https://github.com/Zefan-Cai/LastKV)为准；本文不虚构启动参数、内核路径或 Ascend 支持状态。

## 八、从推理性能角度看 LastKV 的价值

![性能指标 · 潜在收益 / 代价](assets/table-performance.svg)

<details>
<summary>展开可复制表格</summary>

| 性能指标 | 潜在收益 / 代价 |
| --- | --- |
| KV Cache 显存 | 极高 |
| 最大并发数 | 高 |
| 长上下文承载能力 | 极高 |
| PD 分离 KV 传输量 | 高 |
| CPU / SSD 卸载压力 | 高 |
| Decode TPOT | 有潜力，待验证 |
| Prefill TTFT | 存在分块串行化开销 |

</details>

尤其需要注意：**KV Cache 存储量降低 90%，不代表 Attention 的 HBM 读取量也降低 90%。**

因为每一层仍然需要执行 Attention，并读取共享的历史 KV。如果不能实现跨层片上缓存复用，仍可能反复从 HBM 读取相同的数据。稠密 Attention 的查询范围没有减少，计算复杂度也没有因此降为线性。

因此，从 AI Infra 角度，LastKV 最值得关注的是三个方向：

1. **长上下文下的最大并发提升。**
2. **PD 分离架构下 KV Cache 传输量的降低。**
3. **跨层共享 KV 带来的访存与算子融合优化机会。**

## 九、结论 / 适用场景 / 不适用场景

- **适用：** 长上下文 KV 容量瓶颈明显，能够参与模型训练及推理引擎联合设计的下一代模型。
- **不适用：** 不能改动现有模型权重、必须保持原 Attention 语义或不能承担额外块级串行化成本的部署场景。
- **结论：** LastKV 真正有价值的地方，是从模型架构层面打破传统 Transformer 中远端 KV Cache 容量与模型层数线性增长的关系，而不仅是在现有 KV Cache 上做压缩或卸载。

**LastKV 不是在寻找一份可以替代所有层的现有 KV，而是在通过模型训练，创造一份能够被所有层共同使用的 KV。**

## 参考资料

1. [Last Layer KV Cache is All You Need，OpenReview](https://openreview.net/forum?id=7EzHdJarRE)：论文入口（本次 PDF 访问受到验证页面限制）。
2. [LastKV 项目页](https://zefancai.com/LastKV.github.io/)：共享历史、块内并行、上一块混合及理论容量口径。
3. [作者中文技术博客](https://zefancai.com/blog/lastkv/)：实测 KV 显存、训练开销、8B 持续预训练、变体与消融实验。
4. [LastKV 开源项目](https://github.com/Zefan-Cai/LastKV)：实现入口。
