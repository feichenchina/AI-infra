# AI Infra

AI Infrastructure 技术知识库，聚焦 AI 计算基础设施、推理系统、KV Cache、异构算力、网络与存储。

## 文档导航

- [KV Cache](docs/kv-cache/README.md)：KV Cache 管理、分层存储与传输技术。
- [系统架构](docs/architecture/README.md)：AI Infra 分层架构与关键技术。
- [推理系统](docs/inference/README.md)：推理框架、执行引擎与服务化。
- [硬件基础设施](docs/hardware/README.md)：GPU/NPU、互联、网络和存储。
- [Agent 文档](docs/agents/README.md)：Agent 定义、工作流和协作规范。
- [技术研究](research/README.md)：论文、开源项目与技术专题研究。
  - [RSI 专项研究：让推理系统具备可验证的自我改进能力](research/infra-rsi-inference-optimization.md)：以 RedRSI-Serve 为核心，研究 NVIDIA 与昇腾上的推理服务 RSI、Agent 工作流、热更新 Runtime 和实验验证；跟踪 vLLM-Ascend v0.35.0rc1 / v0.30.0.post2、KV Pool 生命周期正确性、A2/A3/950 CANN 兼容矩阵与 TileLang 950 PTO。；新增 RSInfer 原生引擎架构对照与 InferRSI v0.4.18 多级筛选。

## 仓库约定

- 技术专题文档放在对应领域目录，不在根目录平铺。
- 每个专题目录使用 `README.md` 作为入口和索引。
- 仓库级协作规范统一维护在根目录 `AGENTS.md`。
- 专题文档应标注分析日期、资料来源，并区分已验证事实、论文描述与工程推断。
