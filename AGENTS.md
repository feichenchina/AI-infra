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
- Define technical terms before relying on them. When comparing alternatives, explain the actual differences and trade-offs rather than merely listing features.
- Include a short "结论 / 适用场景 / 不适用场景" section for substantial technical evaluations.

## Visual communication (required for substantial technical documents)
- A substantial architecture, workflow, system-design, comparative research, or implementation document MUST include meaningful visuals. A text-only document is not acceptable unless the subject genuinely has no useful visual representation; explain that exception briefly.
- Include at least one architecture or component diagram and one execution/data-flow diagram when the document describes a system, pipeline, runtime, or multi-step workflow. Use Mermaid diagrams in Markdown so they render directly on GitHub.
- Use sequence diagrams for interactions across agents, services, workers, devices, or control/data planes; use flowcharts for decision logic; use component diagrams for module boundaries; use tables for precise comparisons.
- Add relevant real screenshots, hardware/product photos, profiler traces, benchmark charts, or source-code illustrations when they materially help the reader. Use stable, direct image URLs or repository-managed assets. Never invent image URLs, use broken links, or insert decorative stock images unrelated to the technical point.
- Every image or diagram must have a clear purpose, a descriptive caption, and an explanation in the surrounding text. Diagrams must reflect the described implementation; label conceptual or inferred architecture as such.
- For benchmark charts, show metric units, workload, hardware/software configuration, and source. Do not create charts from unsupported or incomparable numbers.
- Before committing, verify that Markdown and Mermaid fences are balanced, image links are valid where practical, diagrams are readable, and the GitHub-rendered structure is easy to scan.

## Writing mechanism explainers
- Open with the reader's hardest question and a direct answer. When adapting a conversation, preserve the reasoning behind follow-up questions. Remove chat filler.
- Walk one concrete example through the common path before introducing variants. For a transfer, name the actor, source, destination, completion signal and next consumer. Follow the same item through reuse where relevant.
- Explain why each surprising step exists and what would happen if it were removed. Separate protocol requirements from implementation choices. Show the cost as well as the benefit.
- Use a compact, color-coded diagram near the explanation. Keep names consistent across prose and diagrams. Move field lists, architecture variants and low-level tuning details after the walkthrough or into expandable notes.
- Read the opening in isolation. Can a new reader trace the example, explain the disputed step and predict the next request without opening the source? Revise until they can.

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
