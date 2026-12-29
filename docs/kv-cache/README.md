# KV Cache 技术专题

本目录聚焦推理场景下 KV Cache 的数据结构、生命周期、缓存策略、分层存储、跨节点传输及异构管理。

## 项目与技术分析

- [MFlashKV：GPU-Driven SSD KV Cache 分析](mflashkv/README.md)（含彩色分层架构、I/O 路径与 KV 生命周期图）

- [LastKV：最后一层 KV 共享与模型训练机制](lastkv/README.md)（含 Chunk 生命周期、训练适配、容量公式、实测数据及推理引擎适配分析）

## 后续文档建议

- KV Cache 基础：MHA/GQA/MQA/MLA 的缓存结构与容量计算
- KV Cache Manager：Block 管理、Prefix Cache、引用计数与回收
- 分层缓存：HBM、DRAM、CXL、NVMe 的分层策略
- 分布式 KV：跨节点传输、元数据目录、一致性与容错
- 异构 KV：不同 GPU/NPU 间的格式、分片和布局适配
