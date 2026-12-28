# MFlashKV 在昇腾 950DT 上的实测、实现 PR 与官方 SSD Passthrough 路线

> **分析日期：2026-12-28**  
> **原始资料：** [vLLM Ascend RFC #25950](https://github.com/vllm-project/vllm-ascend/issues/25950)、[维护者回复](https://github.com/vllm-project/vllm-ascend/issues/25950#issuecomment-7728542940)、[实现 PR #25951](https://github.com/vllm-project/vllm-ascend/pull/25951)、[部署文档 PR #25953](https://github.com/vllm-project/vllm-ascend/pull/25953)。  
> **范围：** 单机 8 卡 950DT，支持整块 Prefix KV Cache 的社区实验方案；不是 MiniMax-M4 两层前瞻，也不是多机 PD 分离实现。数据为 RFC 提交者提供的同机测试，尚未独立复测。

## 一、先给结论：官方不直接集成 MFlashKV，但计划在 Mooncake 和 Memcache 中实现 SSD Passthrough

RFC #25950 已于 **2026 年 12 月 15 日关闭**（Closed / Completed）。维护者 `weijinqian0` 明确回复：

> We will not support mFlashKV directly.  
> We will implement SSD passthrough in mooncake and memcache.

[查看官方原始回复](https://github.com/vllm-project/vllm-ascend/issues/25950#issuecomment-7728542940)

![官方决策与状态](assets/950dt-table-decision.svg)

<details>
<summary>展开完整可复制表格</summary>

| 方案 | 官方态度 / 证据 |
| --- | --- |
| MFlashKV 独立 Backend | 不接受直接集成；实现 PR 未合并 |
| Mooncake + SSD Passthrough | 计划实现 |
| Memcache + SSD Passthrough | 计划实现 |
| MFlashKV 底层技术思路 | 未明确否定；不能推断将复用其代码 |

</details>

![官方拟采用的 SSD Passthrough 路线](assets/950dt-rfc-direction.svg)

*官方计划的逻辑方向示意，并非已落地的软件架构。虚线代表未来实现，两种 Backend 不一定共享底层实现。*

**官方否决的是 MFlashKV 独立 Backend 的集成方案，而不是 SSD Passthrough 这条技术路线。** 官方回复说的是将实现，并未在本 RFC 确认实现已经完成。

这个 RFC 最有价值的其实是 **MFlashKV 与 Memcache 在同一台 950DT 服务器上的 47 组对比实验**。不仅验证了性能收益，还明确了纯 SSD KV Cache 方案的适用边界：

- 大容量 DRAM KV Pool 从 592 GiB 降至 0 GiB（不包含少量 DMA Ring、元数据内存）。
- 64 个会话时，整机输出吞吐从 Memcache 的 395.90 tok/s 提升到 492.32 tok/s（+24.4%）；96 个会话时提升 28.2%。
- 双 SSD 底层读取带宽达到 13.82 GB/s，较单盘 7.22 GB/s 提升至 1.91 倍。
- 若长输入、短输出且 DRAM 全命中，纯 SSD 的首字时延显著劣化，不能简单地用 SSD 替代 DRAM。

## 二、核心性能对比

### 2.1 测试环境与口径

![同机测试环境](assets/950dt-table-env.svg)

<details>
<summary>展开完整可复制表格</summary>

| 项目 | 配置 |
| --- | --- |
| 硬件 | 单机 8 卡昇腾 950DT |
| 模型 | MiniMax-M3-MXFP8 |
| 并行策略 | TP4 / DP2 / EP8 |
| 输入 / 输出 | 131,072 输入；主场景 1024 输出 Token |
| 并发数 | 16（不等于 24 / 64 / 96 会话数） |
| SSD | PCIe Gen4 x4 NVMe × 2；单盘 3.84 TB |
| Memcache | DRAM + SSD，device_urma + UBSIO |
| MFlashKV | SSD + UB-UDMA；无 DRAM KV Pool |

</details>

全部 47 组测试在同一台服务器上连续执行，`--skip-chat-template`、`temperature=0.0`；先写入 Prefix KV，清除 HBM Prefix Cache（`POST /reset_prefix_cache`）后回放，以验证从外部 KV 层复用的性能。RFC 报告所有运行均无 TCP fallback、无失败请求。24/64/96 表示工作集中的会话数，**不是同时在途的并发数**；固定并发为 16。MiniMax-M3 的每个 128K 会话占用约 11.43 GiB KV。

**指标口径：** 输出 TPS 为整机聚合输出吞吐（8 卡），不是单卡或单请求 TPS；TTFT 为首 Token 时延，TPOT 为每输出 Token 时延，ITL 为 Token 间时延。以下主对比均为双 SSD、Memcache 592 GiB DRAM、128K/1024；变化率按 (MFlashKV − Memcache) / Memcache 计算，时延越低越好，吞吐越高越好。

![三种 KV Cache 工作集下的整机输出吞吐对比](assets/950dt-throughput-by-working-set.svg)

### 2.2 KV Cache 未超过 DRAM 容量

24 个会话，KV 工作集 274.3 GiB（Case B）。

![24 会话 · 274.3 GiB · 128K/1024](assets/950dt-table-case-b.svg)

<details>
<summary>展开完整可复制表格</summary>

| 指标 | Memcache | MFlashKV | MFlashKV 变化 |
| --- | ---: | ---: | ---: |
| DRAM KV Pool | 592 GiB | 0 GiB | −100% |
| 输出吞吐 (tok/s) | 447.94 | 428.76 | −4.3% |
| TTFT P50 | 2.99 s | 5.94 s | +98.7% |
| TTFT P99 | 33.58 s | 32.77 s | −2.4% |
| TPOT P50 | 28.87 ms | 24.84 ms | −14.0% |
| ITL P99 | 35.39 ms | 84.34 ms | +138.3% |

</details>

**结论：** 当 DRAM 足够容纳全部 KV Cache 时，MFlashKV 在节省 592 GiB DRAM 的情况下，能够达到 Memcache 95.7% 的吞吐，但首字时延 P50 和 Token 间隔尾时延 P99 存在明显劣化。

### 2.3 KV Cache 超过 DRAM 容量

64 个会话，KV 工作集 731.8 GiB（Case A）。

![64 会话 · 731.8 GiB · 128K/1024](assets/950dt-table-case-a.svg)

<details>
<summary>展开完整可复制表格</summary>

| 指标 | Memcache | MFlashKV | MFlashKV 变化 |
| --- | ---: | ---: | ---: |
| DRAM KV Pool | 592 GiB | 0 GiB | −100% |
| 输出吞吐 (tok/s) | 395.90 | 492.32 | +24.4% |
| TTFT P50 | 4.90 s | 4.46 s | −9.0% |
| TTFT P99 | 37.64 s | 26.85 s | −28.7% |
| TPOT P50 | 31.16 ms | 23.92 ms | −23.2% |
| ITL P99 | 84.94 ms | 54.65 ms | −35.7% |

</details>

**结论：** 当 KV Cache 超过 DRAM 容量后，MFlashKV 在吞吐、TTFT、TPOT 和 ITL 上全面优于该 Memcache 配置。此时纯 HBM serving 仅有 164.14 tok/s，MFlashKV 双盘为其 **3.00 倍**。

### 2.4 TB 级 KV Cache 场景

96 个会话，KV 工作集 1097.8 GiB（Case 96）。

![96 会话 · 1097.8 GiB · 128K/1024](assets/950dt-table-case-96.svg)

<details>
<summary>展开完整可复制表格</summary>

| 指标 | Memcache | MFlashKV | MFlashKV 变化 |
| --- | ---: | ---: | ---: |
| DRAM KV Pool | 592 GiB | 0 GiB | −100% |
| 输出吞吐 (tok/s) | 415.16 | 532.24 | +28.2% |
| TTFT P50 | 4.54 s | 3.93 s | −13.4% |
| TTFT P99 | 38.64 s | 26.84 s | −30.5% |
| TPOT P50 | 30.48 ms | 21.96 ms | −28.0% |
| ITL P99 | 96.78 ms | 45.98 ms | −52.5% |

</details>

**结论：** 在 TB 级 KV Cache 场景下，MFlashKV 的吞吐及尾时延优势进一步扩大。RFC 报告在该场景 TPOT P50 降至 21.96 ms，P99 ITL 降低 52.5%。

## 三、增加 DRAM 容量能否解决 Memcache 性能问题？

这是整个 RFC 中非常值得关注的一组实验。固定 64 个会话、731.8 GiB KV Cache、128K 输入、1024 输出，并发 16。

![64 会话 · 731.8 GiB：DRAM 容量扫描](assets/950dt-table-dram-sweep.svg)

<details>
<summary>展开完整可复制表格</summary>

| 方案 | DRAM (GiB) | SSD | TPS (tok/s) | TPOT P50 | ITL P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HBM Only | 0 | 0 | 164.14 | 72.27 ms | 1223.10 ms |
| Memcache | 336 | 2 | 392.54 | 31.65 ms | 86.62 ms |
| Memcache | 592 | 2 | 395.90 | 31.16 ms | 84.94 ms |
| Memcache | 976 | 2 | 390.53 | 31.41 ms | 87.21 ms |
| Memcache | 1360 | 2 | 430.81 | 30.22 ms | 38.74 ms |
| MFlashKV | 0 | 1 | 442.39 | 24.63 ms | 78.83 ms |
| MFlashKV | 0 | 2 | 492.32 | 23.92 ms | 54.65 ms |

</details>

![DRAM 容量与输出吞吐的关系](assets/950dt-dram-sweep.svg)

**注意 70% 淘汰水位：** Memcache 的 DRAM 池并非全部用于保留工作集。按 RFC 的默认 70% eviction watermark，731.8 GiB / 0.70 ≈ 1045.4 GiB；即便配到 976 GiB，仍可能出现大规模淘汰。实测 336 / 592 / 976 GiB DRAM 对应的 SSD 读取分别为 731.8 / 731.8 / 728.2 GiB；1360 GiB 配置才实现全 DRAM 命中（SSD 读取 0 GiB）。这解释了为何增加一部分 DRAM 后，吞吐仍在 390–396 tok/s 左右徘徊。

即使 Memcache 使用 1360 GiB DRAM，实现全部 KV Cache 的 DRAM 命中，MFlashKV 双盘仍然能够实现：

- **DRAM KV Pool 节省 1360 GiB**（不计 DMA Ring 和元数据内存）。
- **输出吞吐提升 14.3%**：430.81 → 492.32 tok/s。
- **TPOT P50 降低 20.8%**：30.22 → 23.92 ms。
- **TTFT P99 降低 20.2%**：33.65 → 26.85 s。

不过，MFlashKV 的 TTFT P50（4.46 s vs 2.31 s）和 ITL P99（54.65 ms vs 38.74 ms）仍然不如全 DRAM 的 Memcache。**不能以整机吞吐提升代替 SLA 全面提升。**

## 四、单 SSD 与双 SSD 的扩展能力

### 4.1 底层数据搬运带宽

![单 SSD 与双 SSD 底层读取、写入带宽对比](assets/950dt-ssd-bandwidth.svg)

微基准为 8 NPU、单次 AIV Kernel 批处理、1 GiB bulk，使用 2 块 PCIe Gen4 x4 NVMe。读取带宽 7.22 → 13.82 GB/s（1.91×）；写入 FUA Off 4.42 → 7.35 GB/s（1.66×），FUA On 4.52 → 7.70 GB/s（1.70×）。FUA（Force Unit Access）是 NVMe 写入持久化语义相关标志；RFC 报告企业级 PLP（掉电保护）SSD 上开关 FUA 的写入差异在 5% 内，但不能外推到无 PLP 的消费级 SSD。

### 4.2 端到端推理性能扩展

![端到端单盘 / 双盘扩展](assets/950dt-table-ssd-scaling.svg)

<details>
<summary>展开完整可复制表格</summary>

| 模型 | 输入 / 输出 | 单 SSD TPS | 双 SSD TPS | 提升 |
| --- | --- | ---: | ---: | ---: |
| MiniMax-M3 | 128K / 128 | 74.90 | 145.06 | +93.7% |
| MiniMax-M3 | 128K / 1024 | 442.39 | 492.32 | +11.3% |
| GLM-5.3-Flash | 128K / 128 | 130.76 | 222.87 | +70.4% |
| GLM-5.3-Flash | 128K / 1024 | 604.26 | 679.95 | +12.5% |

</details>

**结论：** SSD 带宽能够接近线性扩展，但端到端推理吞吐并不一定线性扩展，主要取决于业务是否受 SSD I/O 限制。短输出的 128K/128 更容易由 KV 读取时间主导；长输出的 128K/1024 有更大比例的 Decode 计算时间，双盘不会自动带来 2 倍推理吞吐。

## 五、MFlashKV 性能不如 Memcache 的场景

这一部分不能忽略，否则容易高估 MFlashKV 的价值。以下为各场景指定配置的整机输出吞吐（tok/s）。

![MFlashKV 性能不占优的场景](assets/950dt-table-tradeoffs.svg)

<details>
<summary>展开完整可复制表格</summary>

| 场景 | Memcache TPS | MFlashKV TPS | 变化 |
| --- | ---: | ---: | ---: |
| 0% KV 复用 | 145.17 | 121.63 | −16.2% |
| 128K/128，DRAM 全命中 | 466.50 | 145.06 | −68.9% |
| 128K/128，DRAM 容量不足 | 147.06 | 145.06 | −1.4% |
| Zipf 热点访问 | 493.88 | 477.92 | −3.2% |
| GLM-5.3-Flash，DRAM 全命中 | 753.83 | 679.95 | −9.8% |

</details>

- **0% KV 复用：** HBM-only 为 148.70 tok/s、Memcache 为 145.17 tok/s、MFlashKV 为 121.63 tok/s。MFlashKV 相比 HBM-only 下降 18.2%，相比 Memcache 下降 16.2%；因为冷 Prefill 需要把 182.9 GiB KV 直接写入 NVMe。
- **128K/128，DRAM 全命中：** Memcache（1360 GiB DRAM）TTFT P50 为 **0.87 s**，MFlashKV 双盘（0 GiB DRAM KV Pool）为 **10.61 s**，是 Memcache 的 **12.2 倍**。当 Memcache 回到 592 GiB DRAM、同样需要读 SSD 时，两者输出 TPS 接近（147.06 vs 145.06）。
- **Zipf 热点访问：** 64 个请求、21 个唯一 Prefix，α=1.1；Memcache 具有约 67% DRAM 命中率，整机吞吐略领先；MFlashKV 的 TTFT P99 为 15.65 s，仍优于 Memcache 的 17.70 s。
- **GLM-5.3-Flash：** TP8、EP8，32 会话的 128K KV 工作集仅 29.9 GiB（MLA+DSA）。592 GiB Memcache 可全命中，输出 753.83 tok/s，TTFT P50 0.63 s；MFlashKV 双盘 679.95 tok/s，达到其 90.2%。24 GiB DRAM 的 Memcache 仍达到 746.86 tok/s（SSD 读取 15.5 GiB）。

**核心原因：当 DRAM 能够容纳热 KV 且请求主要受 KV 加载时延限制时，物理存储介质的差距会直接体现在 TTFT 上；当 DRAM 容量不足、读盘和管理开销成为瓶颈时，高效 SSD 路径才更容易体现优势。**

## 六、为什么纯 SSD 方案反而能够超过 DRAM 方案？

并不是 SSD 的物理带宽超过了 DRAM，而是 MFlashKV 优化了数据搬运路径以及与 Decode 计算之间的资源竞争。

![Memcache 与 MFlashKV 在 950DT 上的数据路径对照](assets/950dt-data-path-comparison.svg)

*图为 RFC 中的逻辑数据路径，并非经过验证的 PCIe/UB 物理布线拓扑。相同 NVMe 和 NPU HBM 端点之间，变化的是 Host DRAM 暂存/缓存语义及 I/O 搬运机制。*

### 6.1 950DT 的 Zero-DRAM 到底是什么意思？

**950DT 上的 MFlashKV 并不是真正的 SSD-HBM PCIe P2P 直连。** 物理数据仍然经过 Host DRAM 中的小容量 DMA Ring，只是取消了大容量 DRAM KV Cache Pool。RFC 指出 URMA target 不支持 `hbm=1`（`-EOPNOTSUPP`），`urma_host.cc` 要求 DRAM buffer。

以一页 4 KiB KV 数据 B 的回读为例：

1. **提交命令：** NPU AIV Kernel 通过 UB-UDMA 写入 64 B NVMe SQE，并向 SSD BAR0 SQ Doorbell 写入 4 B 通知。SQ/CQ 与 DATA Ring 属于不同对象，队列中不是 KV payload。
2. **第一段数据搬运：** SSD 控制器 DMA 读取后的 B 到 Host DRAM 中的固定 1 MiB/Queue DATA Ring；完成后写 CQE 并更新 phase bit，无需 CPU 逐次执行 I/O。
3. **第二段数据搬运：** AIV 以非自旋 Polling 查询完成状态；将连续数据合并为最大 1 MiB 的 UB-UDMA WQE，拉取到最终 PyTorch KV HBM，并更新 CQ Doorbell。非 4 KiB 对齐的片段通过 NPU 本地 HBM bounce buffer（128 MiB）处理。
4. **消费：** 确认对应传输完成、数据可见性和运行时依赖满足后，才允许推理引擎使用最终 HBM KV。

每 SSD 96 条 Queue（8 ranks × 12），每条 Queue 的固定 DMA Ring 为 1 MiB，因此单盘 96 MiB、双盘 192 MiB Host DRAM 暂存；每盘还使用约 76 MiB POSIX SHM 元数据索引。所谓 0 GiB 是指 **不配置长期驻留的 DRAM KV Pool**，不是物理内存占用为零，也不是 KV 字节不经过 Host DRAM。

更多 SQ/CQ、Doorbell、DMA 及 NVIDIA/Ascend 数据路径原理见 [NVMe→HBM 数据通路](nvme-hbm-data-path.md) 和 [Doorbell MMIO 映射](doorbell-mmio-mapping.md)。

### 6.2 具体性能收益来自哪里？

![底层专项优化数据](assets/950dt-table-microbench.svg)

<details>
<summary>展开完整可复制表格</summary>

| 优化项 | 优化前 | 优化后 |
| --- | ---: | ---: |
| UDMA Polling 与 FIA 计算竞争专项测试 | 7699 ms | 9.84 ms |
| EP8 集合通信阻塞概率 | 65.1% | 约 8% |
| 单 NPU 写入带宽 | 3.04 GiB/s | 7.76 GiB/s |
| 多 SSD 读取带宽 | 7.22 GB/s | 13.82 GB/s |

</details>

RFC 归因于以下六类优化：

1. **Zero-CPU NVMe 提交：** 取消传统 CPU Block I/O 提交的逐次开销，减少 DRAM 淘汰抖动及并发 Decode 干扰。
2. **非自旋 AIV Polling：** `udma_poll_kernel(max_polls=1)` 避免过度占用 MIX_AIC 调度窗口；62 层 FIA 并发专项测试从 7699 ms 降到 9.84 ms。该值为特定资源竞争微基准，不是业务 TPOT 的 782 倍提升。
3. **跨 Rank 相位对齐：** 利用 `CLOCK_MONOTONIC` 对齐 Polling，降低 EP8 集合通信阻塞概率。
4. **读写 QoS 隔离：** NVMe WRR（加权轮询）16:1，以及每 Rank 10 条读队列 / 2 条写队列，优先保障前台读取。
5. **请求合并和元数据并发：** 最大 1 MiB UDMA WQE 合并、64 分片 POSIX SHM，提升单 NPU 写入带宽。
6. **多盘统一批处理：** `run_chunk()` 将全部活跃 SSD Link 放进同一个 `submit_batches()` / `poll_batches()` AIV Launch，避免增加额外 Kernel 抢占，双盘读带宽达到单盘的 1.91 倍。

以上为 RFC 作者的专项归因及实测，而不是证明单独任意一项优化必然能复现完整的端到端收益。

## 七、实现 PR 与源代码入口

### 7.1 vLLM Ascend 接入层

![vLLM Ascend 接入 PR](assets/950dt-table-pr.svg)

<details>
<summary>展开完整可复制表格</summary>

| PR | 主要内容 | 代码量 | 状态 |
| --- | --- | ---: | --- |
| [#25951](https://github.com/vllm-project/vllm-ascend/pull/25951) | MFlashKVBackend：单盘、多盘、<br>DP 安全映射、运行时监控 | +862 / −6 | 关闭 / 未合并 |
| [#25953](https://github.com/vllm-project/vllm-ascend/pull/25953) | 部署指南、SSD 配置、<br>Memcache 与 MFlashKV 选型 | +175 / −1 | 关闭 / 未合并 |

</details>

**[#25951](https://github.com/vllm-project/vllm-ascend/pull/25951) 是最核心的实现 PR。** 两个 PR 都已于 2026-12-15 关闭，GitHub 元数据 `merged=false`，未合入 `main`。

对应的完整代码分支：[DHX98/vllm-ascend · feat-mflashkv-backend](https://github.com/DHX98/vllm-ascend/tree/feat-mflashkv-backend)，核验 Commit：[`dc499699`](https://github.com/DHX98/vllm-ascend/tree/dc49969916b385690131ddc3883dcc6a38528f36)。

主要修改集中在 [`vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mflashkv_backend.py`](https://github.com/DHX98/vllm-ascend/blob/feat-mflashkv-backend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mflashkv_backend.py)：

- 新增纯 Python `MFlashKVBackend`，在 `backend_map` 注册 `"mflashkv"`，不新增 C++ 代码及环境变量。
- `MFlashKVConfig` 接受互斥的 `endpoint_dir`（单盘）或 `endpoint_dirs`（1–8 盘），提供 `get_stats()`。
- 将 `extra_config` 传入 `Backend.create_scheduler_client()`；复用 AscendStoreConnector 的 Prefix Cache 调度与混合 KV Group Key 构造。
- 根据 `torch.npu.current_device()` 与物理设备映射绑定 Rank；TP4/DP2 时 DP1 使用设备 4–7，而不是重复使用 Rank 0–3 和 QID 1–48。
- 只接受设备 HBM 注册，拒绝 `MemoryLocation.HOST`；严格校验批量结果，处理初始化失败清理，暂不支持 sleep/wakeup 的 KV 恢复钩子。

作者报告 11/11 CPU 单测通过及 8 NPU 双 SSD logprobs bit-exact（`max_lp_diff=0.0`）。完整上游 NPU CI 和多节点测试未完成。代码支持配置 1–8 块盘，但 RFC 端到端实测只验证 1、2 盘，不能推断 8 盘线性或已稳定可用。

### 7.2 MFlashKV 底层实现

![MFlashKV 底层参考实现分支](assets/950dt-table-implementation.svg)

<details>
<summary>展开完整可复制表格</summary>

| 实现分支 | 核心优化 | 代码量 |
| --- | --- | ---: |
| [PR-0a](https://github.com/DHX98/MFlashKV/tree/pr0a-urma-prepare-ex-reset) | NVMe SQ/CQ 队列重置，支持服务重启 | +130 / −19 |
| [PR-0b](https://github.com/DHX98/MFlashKV/tree/pr0b-ascend-udma-poll) | UDMA 合并传输、非自旋 Polling、<br>降低 Decode 干扰 | +524 / −166 |
| [PR-0c](https://github.com/DHX98/MFlashKV/tree/pr0c-python-mflashkv-ascend) | Python 接口、共享内存元数据、并发安全 | +2151 |
| [PR-0d](https://github.com/DHX98/MFlashKV/tree/pr0d-multi-ssd-striping) | 多 SSD 并行、单 Kernel 跨盘调度 | +462 / −75 |

</details>

完整实验代码：[DHX98/MFlashKV · ascend-950dt-eval](https://github.com/DHX98/MFlashKV/tree/ascend-950dt-eval)；核验 Commit：[`b19dbcdb`](https://github.com/DHX98/MFlashKV/tree/b19dbcdb718aa79d57619ab024819b66374d9f82)。

PR-0a 至 PR-0d 是 **RFC 作者提供的参考分支 / 拟上游提交序列**，不是本次已确认合并的 MiniMax 官方 PR。四个分支与完整实验分支在 2026-12-28 均核验存在。

核心实现包括内核 Target 及 NVMe 队列（`target/`）、Ascend UDMA（`src/ascend/`）、Python 与共享内存元数据（`python/mflashkv_ascend/`）。PR-0c 的 active-reader pin 避免正在读取的块被淘汰，robust pthread mutex 用于进程异常退出后恢复；PR-0d 按 Key Hash 分盘，使用独立 SHM 区域与 LBA 空间。

### 7.3 如何复现作者的实验方案？

以作者 fork 分支复现，而不是假设 vLLM Ascend 官方版本已经提供 `backend: mflashkv`。

```bash
git clone -b ascend-950dt-eval https://github.com/DHX98/MFlashKV.git
git clone -b feat-mflashkv-backend https://github.com/DHX98/vllm-ascend.git
```

1. **确认设备和环境：** 8 卡 950DT、专用非系统/非 LVM、可覆盖数据的 NVMe；检查 UB HCA 平面（`urma_admin show`）及 CANN、内核 Headers。RFC 验证环境为 openEuler 24.03 SP3、Linux 6.6.0 ARM64、CANN 9.3.0。
2. **构建设备驱动：** 作者使用 `make TRANSPORT=urma` 构建 `mflashkv_target.ko`，在严格确认磁盘可脱离系统后绑定独立 SSD，配置 96 Queue/SSD、深度 256、WRR 16:1，生成各 Rank 的 URMA endpoint。
3. **构建运行时：** 使用匹配 CANN bisheng、ACLSHMEM、HCCP Headers 构建 `libmflashkv_ascend.so`，安装作者的 Python 包及适配分支；运行 SHM 与 Backend 单测。
4. **配置 Connector：** 在 `--kv-transfer-config` 中选择 `AscendStoreConnector`，`kv_role=kv_both`，额外配置使用 `backend=mflashkv`、`mflashkv_config_file`、`use_layerwise=false`、`load_async=true`。
5. **运行同口径测试：** 使用 128K 固定输入、并发 16，先 Populate，再清 HBM Prefix Cache 后 Replay；分别测 1024/128 输出、24/64/96 会话、单双 SSD、冷请求和 Zipf。
6. **恢复环境：** 停止推理和 Target、释放队列与模块后再恢复原生 NVMe 驱动；具体命令、设备参数及退出顺序见 [RFC 的完整复现章节](https://github.com/vllm-project/vllm-ascend/issues/25950) 与 [#25953](https://github.com/vllm-project/vllm-ascend/pull/25953)。

**安全边界：** 绑定自定义 NVMe Target 会改变磁盘使用方式，不可在业务盘直接执行；必须先确认磁盘身份与数据可丢弃性。无跨节点 KV 共享、无 Layerwise 模式；不支持将该实验实现直接套用至 A2/A3/310P。RFC 标题提出 950DT/950PR 支持目标，但实测只来自 950DT。

### 7.4 官方 Mooncake / Memcache SSD Passthrough 对应的实现 PR 呢？

前面的 #25951、#25953 **不是**官方所说的 Mooncake / Memcache SSD Passthrough 的实现 PR。RFC #25950 仅明确后续方向，没有提供对应的底层实现编号。

截至 2026-12-28，以 `"SSD passthrough"` 搜索 vLLM Ascend 与 Mooncake 的公开 PR，发现与 Memcache SSD 分层部署有关的进展：

- [#27830](https://github.com/vllm-project/vllm-ascend/pull/27830)：已于 2026-12-24 合入 main；补充 GLM-5.3-Flash 950DT/950PR 的可选 SSD Tier（三层 KV Pool）、设备透传、DRAM 配置及 PD 部署和磁盘复用检查。
- [#27831](https://github.com/vllm-project/vllm-ascend/pull/27831)：同一文档变更已于 2026-12-24 合入 `releases/v0.34.0` 分支。

**但二者都是文档 PR，并未修改 runtime。** #27830 的实际文档 diff 中出现的是 Docker `--device=<DEDICATED_SSD_DEVICE>` 设备透传，以及 `ubsio.disk.path`、`device_urma` 配置。不能将容器设备 passthrough 或已有 DRAM+SSD 分层卸载视为已验证的 NPU 主导 SSD I/O / Zero-DRAM KV Pool。

在本次定向检索范围内，尚未核实官方新建的、能够实现与 MFlashKV 同等数据路径能力的 Mooncake 或 Memcache 底层实现 PR。应继续追踪两项目的驱动、存储 Backend 和数据传输层代码，特别是是否采用 NVMe 队列控制、UB-UDMA、非自旋 Polling、多 SSD 并行等能力。

## 八、最终技术结论与选型

![方案选型](assets/950dt-table-selection.svg)

<details>
<summary>展开完整可复制表格</summary>

| 业务场景 | 更适合的候选方案 |
| --- | --- |
| 长上下文、高复用、大 KV 工作集 | MFlashKV |
| TB 级 KV Cache 容量扩展 | MFlashKV |
| DRAM 资源紧张 | MFlashKV |
| 长输入、短输出、DRAM 全命中 | Memcache |
| 小 KV Cache 模型，工作集可驻留 DRAM | Memcache |
| 低复用或零复用 | Memcache / HBM Only |
| 多机 PD 分离、分布式 KV 共享 | 现有分布式 KV Pool 方案 |

</details>

表中是基于单机 950DT、指定模型和负载的技术候选判断，不是官方版本支持声明。业务落地还需按 TTFT P50/P99、TPOT、ITL P99、吞吐 SLA 及正确性实测。

**最值得研究的不是用 SSD 完全替代 DRAM，而是将 MFlashKV 的高效 I/O 路径与分级缓存结合起来：热 KV 驻留 DRAM，冷 KV 驻留 SSD，SSD 读取采用 Passthrough 路径，尽可能降低对 Decode 的干扰。**

这也可能是 vLLM Ascend 官方选择在 Mooncake 和 Memcache 中实现 SSD Passthrough 的技术价值所在，但具体实现尚未在该 Issue 中明确。建议实际验证：

1. **数据通路：** 能否绕过传统 CPU Block I/O 和软件拷贝；是否是 SSD-HBM 直达，还是固定 Host DMA Ring 中转。
2. **容量与成本：** DRAM KV Pool、DMA/元数据内存、SSD 读写放大、缓存命中率与盘寿命。
3. **多盘与调度：** 读取带宽、读写 QoS、队列深度、分盘均衡、批处理及 Decode 干扰。
4. **推理 SLA 与稳定性：** 在长/短输出、高/低复用、不同 KV 工作集下测 TTFT/TPOT/ITL/整机输出 TPS，并验证精度、服务重启、异常清理和多 Rank 隔离。

**结论边界：** 官方不接纳 MFlashKV 独立 Backend；作者的单机实验具有参考价值，但不能直接外推至 910C 或多机 PD 分离场景。尤其不能把现有 Memcache 分层存储或文档里的容器设备透传当成官方新版 SSD Passthrough 已经实现的证据。

## 参考资料

1. [RFC #25950：Zero-DRAM MFlashKV Backend for 950DT&950PR](https://github.com/vllm-project/vllm-ascend/issues/25950) —— 47 组同机测试、原始指标、底层机制、运行配置和复现流程。
2. [维护者官方回复](https://github.com/vllm-project/vllm-ascend/issues/25950#issuecomment-7728542940) —— 不直接支持 MFlashKV，计划在 Mooncake/Memcache 实现 SSD Passthrough。
3. [PR #25951（实现）](https://github.com/vllm-project/vllm-ascend/pull/25951)、[PR #25953（文档）](https://github.com/vllm-project/vllm-ascend/pull/25953) —— 均关闭、未合并；支持能力及测试结果为作者报告。
4. [MFlashKV 950DT 实验分支](https://github.com/DHX98/MFlashKV/tree/ascend-950dt-eval)、[vLLM Ascend 接入分支](https://github.com/DHX98/vllm-ascend/tree/feat-mflashkv-backend) —— 可复现参考 fork。
5. [PR #27830](https://github.com/vllm-project/vllm-ascend/pull/27830)、[PR #27831](https://github.com/vllm-project/vllm-ascend/pull/27831) —— 已合并的 SSD Tier 部署文档，不等于新底层功能。
