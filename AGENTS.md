# Repository Agent Guidelines

This file defines repository-wide guidance for AI agents and automated contributors.

## Before making changes
- Read this file and the relevant directory-level README files.
- Inspect the existing tree before creating new files.
- Reuse the established taxonomy; do not create parallel or duplicate topic directories.
- For changes to existing files, read the complete current content first.

## Documentation structure
- Put domain documentation under `docs/<domain>/`.
- Put KV Cache materials under `docs/kv-cache/`; keep each project or technology in its own subdirectory.
- Put paper and open-source project research under `research/` when it is comparative or cross-domain. A domain-specific implementation guide belongs under its domain.
- Put agent definitions, workflows, and reusable prompts under `docs/agents/`.
- Keep root-level files limited to repository entry points and shared conventions.

## Writing standards
- Write in clear technical Chinese unless the target document is explicitly English.
- Include scope, analysis date, sources, assumptions, and limitations where relevant.
- Distinguish verified implementation facts, paper claims, and engineering inference.
- Do not invent benchmarks, repository capabilities, hardware support, or source citations.
- Prefer diagrams and tables when they improve technical precision.
- Update the nearest directory index whenever adding or moving a document.

## Change discipline
- Use descriptive file names and stable directory locations.
- Avoid dumping unrelated documents into the repository root.
- Do not overwrite user-authored content without inspecting it.
- Keep commits focused and use concise conventional commit messages.
