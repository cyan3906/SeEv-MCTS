# v5 Code-Assisted A/B Solving Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add bounded Python/SymPy code-first solving for v5 A/B sub-questions with fallback and trace metadata.

**Architecture:** A new v5-only helper handles code prompting, extraction, validation, and subprocess execution. Candidate generation invokes it for A/B candidates, while node/trace serialization carries the structured execution metadata without changing v4.1.

**Tech Stack:** Python, existing OpenAI-compatible local Qwen client, subprocess, optional SymPy.

**Spec:** `docs/superpowers/specs/2026-11-27-v5-code-assisted-solving-design.md`

## Global Constraints

- C candidates remain text-first.
- Code execution is bounded and network-disabled.
- Failed code attempts always fall back to the original Qwen answer.
- Existing v4.1 files and behavior remain unchanged.

## Review Focus

- A/B model response without a fenced code block: fallback, no crash.
- Code timeout or exception: fallback with metadata.
- Missing SymPy: A candidates still work; B falls back cleanly.
- `FINAL_ANSWER=` containing fractions or LaTeX: preserve exact stdout.
- Trace serialization with code metadata: valid JSON and existing fields unchanged.

### Task 1: Code execution helper

**Files:** Create `prompt_methods/mctsv8_vpw_v5/code_exec.py`; Test with direct helper smoke commands.

- [ ] Add strict prompt, code extraction, import allowlist, timeout, subprocess execution, and structured result type.
- [ ] Verify success, syntax error, and timeout paths.

### Task 2: A/B candidate integration

**Files:** Modify `prompt_methods/mctsv8_vpw_v5/generation.py`.

- [ ] Ask the local Qwen for code after A/B candidate parsing.
- [ ] Replace the answer only on successful execution; preserve fallback answer and attach metadata.
- [ ] Keep C candidates unchanged.

### Task 3: Node and tree trace metadata

**Files:** Modify `prompt_methods/mctsv8_vpw_v5/node.py`, `prompt_methods/mctsv8_vpw_v5/mcts.py`.

- [ ] Store code metadata on child nodes.
- [ ] Include metadata in candidate/path trace snapshots while preserving existing v5 fields.

### Task 4: Configuration and verification

**Files:** Modify `configs/prompt_method/mctsv8_vpw_v5.yaml`.

- [ ] Add explicit code-assist controls and safe defaults.
- [ ] Compile v5 modules and run one Math500 smoke item with Qwen2.5-7B.
- [ ] Verify `tree_results` contains code execution metadata and fallback behavior.
