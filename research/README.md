# 技术研究

存放跨领域论文阅读、开源项目调研、技术对比和研究性报告。

如果研究内容明确属于某一技术领域，优先放入对应的 `docs/<domain>/` 专题目录；跨领域或综合性研究放在本目录。

## 专题索引

- [RSI 专项研究：让推理系统具备可验证的自我改进能力](infra-rsi-inference-optimization.md)：以 RedRSI-Serve 为 P0 核心案例，结合 InferRSI、ARSI、Apple Benchmark 分析 RSI 工作流与实验验证；持续跟踪 NVIDIA / 昇腾推理引擎和算子后端。2026-12-26 更新 vLLM-Ascend v0.35.0rc1 与 v0.30.0.post2 兼容边界、KV Pool slot 生命周期和 external KV load 回归任务、A2/A3/950 CANN 9.3.0 镜像矩阵，以及 TileLang 950 PTO / TileLang-Ascend AI Core dump。；新增 RSInfer 原生引擎架构对照与 InferRSI v0.4.18 多级筛选。
