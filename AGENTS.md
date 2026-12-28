# Repository Agent Guidelines

This file defines repository-wide guidance for AI agents and automated contributors. These rules apply to every document created or updated in this repository, including scheduled research updates.

## Before making changes
- Read this file and the relevant directory-level README files.
- Inspect the existing tree before creating new files.
- Reuse the established taxonomy; do not create parallel or duplicate topic directories.
- For changes to existing files, read the complete current content first.
- For research updates, re-check primary sources and distinguish new facts from previously recorded conclusions.

## Documentation structure
- Put domain documentation under `docs/<domain>/`.
- Put KV Cache materials under `docs/kv-cache/`; keep each project or technology in its own subdirectory.
- Put paper and open-source project research under `research/` when it is comparative or cross-domain. A domain-specific implementation guide belongs under its domain.
- Put agent definitions, workflows, and reusable prompts under `docs/agents/`.
- Keep root-level files limited to repository entry points and shared conventions.

## Audience and writing standard
- The primary audience is infrastructure, inference-engine, kernel, compiler, networking, and platform engineers. Write for technically capable readers who need to understand, evaluate, reproduce, or implement the technology.
- Use clear, precise technical Chinese unless the target document is explicitly English. Explain uncommon acronyms and terms at first use; do not dilute technical accuracy with marketing language.
- Lead with the problem, the key conclusion, and why it matters. Make the document answer practical engineering questions: what it is, how it works, where it sits in the stack, when to use it, how to reproduce or integrate it, and what can go wrong.
- Prefer concrete mechanisms, call paths, data flow, interfaces, commands, configuration examples, version constraints, and measured evidence over generic descriptions.
- Separate facts, project/vendor claims, benchmark results, assumptions, and engineering recommendations. Label unverified claims explicitly.
- State the analysis date, scope, hardware/software versions, workload and measurement conditions wherever they affect the conclusion.
- Avoid long walls of text, repeated conclusions, vague adjectives, unexplained project name lists, and tables with paragraph-length cells. Use short sections, descriptive headings, concise bullets, and focused tables.
- **执行步骤必须独立换行。** Multiple ordered actions must use a Markdown numbered list, one action per line with a short bold label. Never concatenate ①②③… or semicolon-separated steps into one paragraph. After the list, keep assumptions, caveats, and figure legends as separate paragraphs or bullets.
- Define technical terms before relying on them. When comparing alternatives, explain the actual differences and trade-offs rather than merely listing features.
- Include a short "结论 / 适用场景 / 不适用场景" section for substantial technical evaluations.

## Expert-style technical narrative (required for substantial technical documents)

Organize the explanation from system-level understanding down to implementation details. Do not flatten a technology into a list of concepts or answer each question as an isolated FAQ.

### Required reasoning order
1. **Establish the system map first.** Show the major operating modes / deployment modes / data paths in one overview figure. Explain what is common across them and exactly where they diverge.
2. **Choose one representative path and trace one real request end to end.** Follow the data and control flow in execution order: who initiates, what command/descriptor is produced, where it is queued, who consumes it, where payload bytes move, how completion is reported, how data becomes visible, and who consumes it next.
3. **Explain concepts at first use, in context.** If SQ/CQ, doorbells, PRP, DMA, staging buffers, or kernel lifetimes first matter in a particular step, explain them there and show their role in that step. Do not move all definitions into a detached glossary before the reader knows why they matter.
4. **After the representative path is understood, compare the alternatives by delta.** State which stages remain identical, which stage changes, what resource or hop is bypassed, what new constraint is introduced, and what is not eliminated. Do not re-explain the entire common path three times.
5. **Only then go deeper into source code, platform variants, tuning, measurement, and limitations.** Source details should prove or refine the mental model already built, not interrupt the first explanation.
6. **Close the loop with consequences.** Explain what the path means for data lifetime, reuse, latency, concurrency, resource contention, and the next model operation.

### How to build the narrative
- Start with a concrete scenario and name the data object being followed (for example, one 4 KiB KV page B), its source address, temporary address, final address, and consumer.
- Keep the same names/IDs across the text and figures. If Slot 7 maps to Page 42 in the example, never silently change the mapping later.
- Separate **control plane** (commands, queue entries, doorbells, completion/status) from **data plane** (the actual payload bytes). Explicitly say whether a queue contains payload or only descriptors/status.
- Distinguish device completion from data visibility, kernel completion from application readiness, and staging memory from final application memory.
- When two mechanisms are easy to confuse, draw them together in the actual path and explain the difference at the point where they interact.
- Use one overview figure for the whole system, then focused figures for the representative request lifecycle and genuinely different alternatives. Do not create standalone diagrams for concepts that should be embedded in the end-to-end path.
- Avoid flat chapter sequences such as “NAND explanation → SQ/CQ glossary → DMA glossary → GPU copy” when the real reader question is “how does one KV page get from SSD to Attention?”.
- A reader should be able to answer, after the first main walkthrough: where the bytes are, who moved them, what completion means, and what must happen before Attention can consume them.

## Visual communication and diagram design (required for substantial technical documents)

A diagram is a core teaching tool, not decoration. The goal is to make the reader understand the system at a glance, not merely to turn prose into boxes and arrows.

### Choose the right output format
- **Use hand-designed SVG as the default for important architecture, data-path, component, hardware-topology, and comparison diagrams.** SVG gives precise control over layout, typography, grouping, color, spacing, callouts, and visual hierarchy. Store it under the topic's `assets/` directory and embed it in Markdown with a relative image link.
- Use **PNG** when the visual is a screenshot, raster-only output, or a diagram whose rendering compatibility requires rasterization. Prefer high-resolution output suitable for desktop zoom.
- Use **Mermaid selectively** for small, simple flowcharts, short sequence diagrams, and decision trees where automatic layout remains clear. Do not use Mermaid merely because it is convenient, and do not use it as the default for complex architecture or multi-lane data paths.
- For editable collaborative diagrams, a source file from draw.io / diagrams.net may be retained alongside the exported SVG. The Markdown page should display the polished SVG, not a raw source file.
- Do not use ASCII art or a large Mermaid graph as a substitute for a deliberately composed technical illustration.
- **Never present an architecture, hardware connection, memory path, request lifecycle, or multi-step data flow as an ASCII/text-art block in a finished technical document.** Convert it into a purpose-designed SVG/PNG figure and embed it at the point of explanation. A short numbered prose list may accompany the figure, but must not replace it.
- When a sentence states a key hardware prerequisite (for example, “GPU must access SSD Doorbell”), link that exact phrase to a focused deep-dive document; the deep-dive itself must also explain the mechanism with a clear figure rather than ASCII arrows.

### Visual design rules
- Every diagram must have one clear message and one reading direction. If a diagram tries to explain architecture, timing, memory placement, and performance trade-offs at once, split it into separate figures.
- Group related components into clearly labeled regions or lanes. Distinguish control path, data path, compute path, storage, temporary buffers, and persistent/cache memory where relevant.
- Use a consistent semantic color system across a document: for example, storage/persistence = violet, temporary staging = amber, compute/control = blue, reusable cache/output = green. Define colors by meaning and keep them consistent; do not color nodes arbitrarily.
- Make the main path visually dominant. Use numbered steps, clear arrow direction, concise edge labels, and explicit start/end points. Use dashed lines only for optional, asynchronous, speculative, or next-iteration paths, and explain the meaning.
- Use concise labels inside nodes. Put explanations, caveats, and examples in callouts or captions rather than overloading boxes with paragraphs.
- Establish hierarchy with typography, whitespace, alignment, grouping, and restrained borders. Avoid tiny text, excessive rounded boxes, decorative icons, unnecessary gradients, crossing arrows, and dense node networks.
- For sequence/timing diagrams, use lanes for participants, align events by time, distinguish request/data/completion signals, and show where waiting or overlap occurs.
- For memory/data movement diagrams, explicitly identify source address, temporary buffer, destination address, who performs each transfer, and which hardware/resource is responsible.
- **Hardware diagrams must be grounded in physically plausible system topology.** When explaining accelerator/storage I/O, show device boundaries, CPU/SoC, memory controller and Host DRAM, PCIe Root Complex/Root Port/Switch and endpoints, accelerator chip/SM and HBM, SSD controller/BAR and NAND as relevant. Identify DDR, PCIe, HBM, NVLink, RDMA, UB or other actual interconnects only where supported by evidence. Show control/data transactions along their real links; distinguish a shared physical link from multiple logical traffic flows. A generic sequence diagram alone is not a substitute for a physical architecture figure.
- State whether a diagram depicts a verified machine or a representative topology. Do not imply a specific CPU architecture, same-switch placement, exact GPU link width, or vendor platform requirement without evidence. Separate CPU initialization from data-plane transactions: traversing the CPU-side I/O fabric does not imply CPU cores execute per-I/O work.
- Reuse a clear existing explanation/figure from the conversation where available; Markdown should embed the actual diagram asset rather than re-create its visual content as text. Use SVG/PNG for faithful static illustrations; only use a separate HTML page when genuine interaction is needed and the user agrees, because GitHub Markdown does not run arbitrary JavaScript.
- For comparisons, use aligned panels with the same scale and visual grammar; make the changed dimension obvious.
- A figure should remain understandable when viewed at normal desktop width. If labels require zooming to read, simplify or split it. For SVGs targeted at GitHub's article column, prefer a viewBox around 800–900 units wide, with ordinary labels around 18–22 units, and check the rendered image at roughly 820 px without zoom.
- For a protocol lifecycle with repeated interactions, prefer fixed participant lanes rather than a chain of unrelated boxes. Draw each transaction directly from its real initiator to its target; do not imply a queue or buffer initiates a register write. Where arrows show payload direction instead of request direction, distinguish them visibly.
- Separate initialization/address mapping from runtime I/O, and show alternative modes in aligned panels. Use the same actors, colors and geometry for equal mechanisms; highlight only the changed path.
- Before committing, actually render each diagram at article width and inspect it for labels touching edges or crossing arrows, unambiguous ownership and direction, adequate whitespace, and correct step ordering. If a figure is visually confusing, redesign it instead of adding more prose or decorative boxes.

### Quality and verification
- Place each figure next to the explanation it teaches. Add a one-sentence caption that explains what to notice, not merely what the image depicts.
- Use repository-relative asset paths. Ensure SVG is self-contained: no external fonts, scripts, remote images, or linked CSS. Provide sensible `viewBox`, accessible title/description, and legible fallback fonts.
- Review the actual rendered image, not only its source. Check the GitHub preview or render the SVG locally; verify text clipping, overlap, arrowheads, contrast, aspect ratio, mobile/desktop readability, and relative sizing.
- Do not claim a diagram was visually verified if only its source was inspected.
- A substantial technical document should normally contain a small number of high-value, carefully composed figures rather than many low-quality diagrams. Every figure must earn its place.

## 把技术讨论写成能独立读懂的文章

用户要求“把刚才聊的总结进去”时，保留对话中真正帮助读者想通的解释。可以删掉寒暄、重复和错误猜测，保留追问的来由、判断依据、反例以及结论成立的条件。不要只摘录最后的结论或把问题改成标题。

写作时，先找出读者觉得矛盾的两个事实。用自然中文说明为什么这个疑问合理，再沿原讨论把缺失的因果关系讲清楚。遇到“能不能直接做”时，先回答能否做到，再说当前实现为何这样选、替代方案省掉哪一步、代价由谁承担。用一个具体例子走完常见路径。改变一个条件，让读者看出结论何时变化。示例数字和实测数据要区分。

例如，读者问“把 KV 写回显存是为了补全吗？”仅说“两个 Kernel 生命周期不同”会跳过最关键的一步。可以这样写：

> A 和 C 已经在显存里，搬回 B 确实补齐了这次要用的三页。现在假设只用 B 一页，还要写回吗？仍然要。搬运线程退出后，它用的共享内存就能分给别的任务。后面启动的 Attention 得有一个还能找到 B 的地址。下一轮如果 B 仍在显存，就省去了 SSD 读取，但新的 Q 仍要读取 B 参与计算。

正文按读者理解问题的顺序组织。把彩色图放在需要解释的步骤旁，标清动作、数据和等待关系。用源码证明最容易产生分歧的判断。长字段表、平台差异、复现与调优细节可留到后半篇。示例是一种讲法，无需给所有文章套相同的章节或问答格式。

交稿前对照原讨论逐个核对关键追问。若聊天里有一句能把道理说透的话，正文却只剩术语或结论，恢复那段解释。读者应能预测条件变化后的结果，并知道哪些判断仍需实验。

## Coverage checklist for substantial technical documents
Choose headings and order from the reader's questions. Check the following topics after drafting. Combine overlapping items and avoid repeating conclusions.
1. **Executive summary:** key conclusions, recommended choice, and important caveats.
2. **Problem and scope:** what is being solved and what is out of scope.
3. **Concepts and architecture:** explain terminology, components, and their relationships with diagrams.
4. **Mechanism / workflow:** explain the end-to-end execution path step by step, with sequence or flow diagrams where useful.
5. **Engineering details:** interfaces, configurations, commands, code snippets, resource requirements, and version compatibility.
6. **Evaluation:** methodology, workload, metrics, results, limitations, and reproducibility.
7. **Trade-offs and recommendations:** suitable scenarios, alternatives, risks, and operational considerations.
8. **References:** primary-source links with enough context to identify what each source supports.

Do not force irrelevant sections into a short note. For a substantial research document, however, do not omit the architecture, mechanism, evaluation, or practical engineering implications.

## Code, commands, and reproducibility
- Make commands copyable and state the working directory, prerequisites, version assumptions, and expected result.
- Mark placeholders clearly; never present illustrative values as production-ready defaults.
- For configuration examples, explain important parameters and identify hardware- or version-specific options.
- For performance claims, report baseline and candidate under comparable conditions, include units and workload details, and state whether results are independently reproduced.
- Do not infer end-to-end gains from microbenchmarks or transfer results across different hardware generations without evidence.

## Source and image integrity
- Prefer official repositories, release notes, source code, issue discussions, papers, and vendor documentation. Cite the exact source supporting material claims.
- Include publication/update dates for time-sensitive facts where available.
- Do not invent benchmarks, repository capabilities, hardware support, compatibility, screenshots, diagrams, or citations.
- For external images, retain source attribution and use only images that are relevant and safe to reference. Prefer repository-managed assets for important long-lived visuals.
- If a useful image cannot be found or redistributed, create an accurate Mermaid diagram or original schematic instead of silently omitting visual explanation.

## Change discipline
- Use descriptive file names and stable directory locations.
- Avoid dumping unrelated documents into the repository root.
- Do not overwrite user-authored content without inspecting it.
- Update the nearest directory index whenever adding or moving a document.
- Keep commits focused and use concise conventional commit messages.
- Before finishing, review the rendered Markdown mentally as a reader: check hierarchy, scanability, diagram usefulness, link quality, technical correctness, and whether an engineer can act on the information.

## 聊天内容沉淀：优先采用原文与原图（强制规范）

当用户要求“写入 GitHub”“写入仓库”“写入”或类似操作时，目标是**将聊天中有价值的技术讨论沉淀成一篇独立、完整、逻辑清晰的文章，尽可能采用已经讲得好的原文和原图，而不是机械拼接聊天记录，也不是另起炉灶重新创作。** 本节与前面的专家式技术叙事及多轮讨论整理规范配合执行。

- **优先采用原文：** 尽可能保留已经解释清楚的原文段落、技术表述、示例、表格、量化数据、参考资料与关键结论。对已成熟的单轮解答，优先沿用其章节结构和叙述方式，不得仅为追求形式统一而重写、简化或删去有价值的细节。
- **多轮讨论有机融合：** 结合完整讨论及用户后续追问、纠正和补充，将相关内容归入同一条技术主线。允许合并重复段落、调整章节顺序、补充必要的过渡和上下文，以及以最终确认的结论更新前面的解释。不得逐轮堆叠问答，也不得只保留简短结论而丢失推导过程、判断依据、反例和适用条件。
- **优先采用原图：** 聊天中已经清晰的彩色架构图、数据路径图、流程图、时序图和对比图，应优先转换为独立 SVG（必要时 PNG），尽可能保留原图布局、配色、中文标注、节点、箭头和信息量，并在正文相应位置嵌入。多轮讨论产生新信息或原图确需改进时，可以补充、合并或更新图示，但不得无理由替换成内容缩水或表达效果更差的版本。
- **必要调整与技术严谨性：** 可以进行合理的 Markdown 格式适配、去重、结构整合、语句衔接及图示可读性优化。事实、数据、代码和技术结论不得随意改动或虚构；发现错误或证据不足时，应明确指出并说明修正依据，不能静默改变关键结论。
- **提交前质量检查：** 对照完整聊天讨论和已有文档，核对关键问题、原文解释、最新结论、示例、数据、图示及参考链接是否完整保留；检查文章能否独立阅读，实际渲染图示并验证阅读效果。只修改与该专题相关的文档、图像资源及必要索引，不改动无关文件。

判断标准：仓库中的文章应至少保有聊天中已经讲清楚的技术深度、逻辑和图示质量，并通过合理整合体现多轮讨论的最终成果；不是追求逐字一致，也不是把优质解释重新写成浅显摘要。

## GitHub 表格排版规范

- **表格整体对齐正文：** 重要的技术参数表、方案对比表、性能表及术语表应尽可能利用正文可用宽度，左侧与正文对齐，右边界尽量与同页主要图示和其他表格对齐。避免表格因内容较短而缩成一小块，也不要把各列强制等宽。
- **根据内容分配列宽：** 对名称、编号、单位、简短指标等列分配较窄空间；对原理、主要作用、区别、限制及结论等长文本列优先分配宽度。普通文本左对齐，便于比较的数值列右对齐；表头和数据列对齐，避免不必要的换行。
- **GitHub 兼容实现：** 普通 Markdown 表格默认按内容自动确定宽度；当其显示过窄或列宽不合理时，优先使用原生 HTML `<table width="100%">`，并通过 `<th width="…"` 为各列设置合适的像素宽度（常用正文目标约 820–900 px，按实际页面宽度调整）。不要依赖 GitHub 会过滤的自定义 CSS，也不要为了撑宽表格添加无意义字符或图片。保留原表文字及数据，不以排版为由简化内容。
- **表格色彩：** 技术文档的表格应使用统一、具有语义的彩色设计。深蓝色等高对比度表头，浅色交替行背景；关键技术、核心对比列、收益指标与限制条件使用有意义的强调色，保留文字标签而非仅靠颜色表达结论。颜色与同页架构图协调，避免随意配色或影响文字可读性。GitHub 原生 Markdown/HTML 表格不支持可靠的自定义背景颜色时，使用宽度与正文图示一致的独立彩色 SVG 表格作为主要展示，并在其下方的 `<details>` 中保留完整、可复制、可访问的原生文本表格。两种版本数据必须一致；更新时同步更新，提交前渲染检查，不以图片代替唯一的可复制数据源。
- **渲染检查：** 检查 GitHub 实际页面或等效渲染预览，确保宽度协调、长列可读、无明显溢出；窄屏允许自然换行或必要的横向滚动。GitHub 自身渲染及窗口宽度限制下，以尽可能贴合正文右边界为目标，不硬性承诺所有设备完全等宽。
