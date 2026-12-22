# AI Infra

AI Infrastructure 技术知识库，聚焦 AI 计算基础设施、推理系统、KV Cache、异构算力、网络与存储。

## 文档导航

- [KV Cache](docs/kv-cache/README.md)：KV Cache 管理、分层存储与传输技术。
- [系统架构](docs/architecture/README.md)：AI Infra 分层架构与关键技术。
- [推理系统](docs/inference/README.md)：推理框架、执行引擎与服务化。
- [硬件基础设施](docs/hardware/README.md)：GPU/NPU、互联、网络和存储。
- [Agent 文档](docs/agents/README.md)：Agent 定义、工作流和协作规范。
- [技术研究](research/README.md)：论文、开源项目与技术专题研究。
  - [RSI 推理引擎与算子自动优化](research/infra-rsi-inference-optimization.md)：RSI 框架选型、昇腾优化工具链和自动优化闭环。

## 仓库约定

- 技术专题文档放在对应领域目录，不在根目录平铺。
- 每个专题目录使用 `README.md` 作为入口和索引。
- 仓库级协作规范统一维护在根目录 `AGENTS.md`。
- 专题文档应标注分析日期、资料来源，并区分已验证事实、论文描述与工程推断。
