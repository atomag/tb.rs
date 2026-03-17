---
name: codex-sparkle
description: Use when Codex needs to implement a simple, specific function with a narrow scope and clear requirements, especially when the work can be delegated through Codex CLI with the `gpt-5.3-codex-spark` model. Typical triggers include requests like "write this helper", "implement this parser", "add this utility function", or "fill in this single function body". Do not use for broad design work, large refactors, or multi-step debugging across many files.
---

# Codex Sparkle

## Overview

Implement small, well-bounded functions by routing the coding step through Codex CLI with `gpt-5.3-codex-spark`.
Keep the delegated task narrow, concrete, and easy to verify from the surrounding code.

## Decide Whether To Use This Skill

Use this skill only when all of the following are true:

- The user wants implementation, not open-ended exploration.
- The target is one function or a very small helper cluster.
- Inputs, outputs, and behavior are either already specified or can be inferred from nearby code.
- The task can be described in a short prompt without architectural ambiguity.

Do not use this skill when any of the following are true:

- The task spans many files or requires coordination across modules.
- The user is asking for diagnosis, review, or architecture decisions.
- The change requires broad repo discovery before coding.
- The function behavior is underspecified or depends on product decisions.

## Workflow

1. Identify the exact function to implement and the file that owns it.
2. Read only the minimum surrounding code needed to define the contract.
3. Write a narrow Codex CLI prompt with:
   - file path
   - function name
   - expected behavior
   - constraints and edge cases
   - instruction to avoid unrelated edits
4. Invoke Codex CLI with `gpt-5.3-codex-spark`.
5. Apply the returned implementation and integrate it without expanding scope.

## Codex CLI Pattern

Use this command shape:

```bash
codex -m gpt-5.3-codex-spark "Implement the function in <path>. Only change <function-name>. Behavior: <requirements>. Constraints: <constraints>. Return the code change only."
```

Keep the prompt specific. Prefer exact behavior statements over general goals.

## Prompt Template

Use a prompt like this:

```text
Implement `<function_name>` in `<file_path>`.
Only modify that function unless a tiny adjacent helper is strictly necessary.

Requirements:
- <rule 1>
- <rule 2>
- <rule 3>

Constraints:
- Keep the existing signature.
- Preserve current style.
- Do not refactor unrelated code.

Return only the implementation.
```

## Examples

Good fits:

- "Implement `normalize_email()` in this utility file."
- "Fill in `parse_duration()` from the TODO and keep the existing signature."
- "Add a helper that converts this API payload into the local struct."

Bad fits:

- "Refactor authentication."
- "Debug why tests fail intermittently."
- "Design the persistence layer."
