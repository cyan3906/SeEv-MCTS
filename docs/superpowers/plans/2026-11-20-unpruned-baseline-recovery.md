# Unpruned Baseline Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and safely queue five GPU1 `mctsv8_a` recovery baselines without disturbing existing jobs or outputs.

**Architecture:** Register a protected ordered task set in the existing GPU queue, cover its exact commands and CLI selection with tests, then hand it off after the active MathVista scheduler exits. Runtime launch artifacts live under `run_logs`; experiment results use explicit `baseline_unpruned_rollout6/8` directories.

**Tech Stack:** Python 3.10, pytest, Hydra command construction, existing GPU queue.

**Spec:** `docs/superpowers/specs/2026-11-20-unpruned-baseline-recovery-design.md`

## Global Constraints

- Skip AIME2025 and queue exactly five tasks in the approved order.
- Use `mctsv8_a`; never override pruning back on.
- MathVista uses rollout 6; all remaining tasks use rollout 8.
- Preserve original models and full dataset inputs.
- Require empty output directories and never overlap the active GPU1 scheduler.

## Review Focus

- AIME2025 must not appear anywhere in the recovery task set.
- MathVista must be first and use rollout 6 rather than the shared rollout 8.
- Text datasets must use `qwen25_7b`; visual datasets must use `qwen25vl_7b`.
- GSM8K-Hard and MATH500 must retain their exact absolute input files.
- CLI task selection must preserve the five-task order and output protection.

---

### Task 1: Protected unpruned recovery task set

**Files:**
- Modify: `scripts/gpu_queue.py`
- Modify: `tests/test_gpu_queue.py`

**Interfaces:**
- Produces: `unpruned_baseline_recovery_tasks(project_root=PROJECT_ROOT)`.
- Produces: CLI task set `unpruned_baseline_recovery`.

- [ ] Add tests asserting the exact five names, order, `mctsv8_a`, rollout
  overrides, model configs, input overrides, output directories, and
  `require_empty_output_dir=True`, plus CLI selection.
- [ ] Run the focused tests and confirm RED because the factory/task-set choice
  is missing.
- [ ] Implement the minimal factory and CLI mapping.
- [ ] Run focused scheduler tests, then the complete test suite and
  `git diff --check`.

### Task 2: Safe GPU1 handoff

**Files:**
- Create at runtime: `run_logs/launch_unpruned_baseline_recovery_after_mathvista.sh`
- Create at runtime: dedicated handoff and scheduler log/PID files.

**Interfaces:**
- Consumes: the tested `unpruned_baseline_recovery` CLI task set and the active
  MathVista scheduler PID.
- Produces: exactly one detached recovery scheduler after the active queue
  exits.

- [ ] Verify the active scheduler identity, all five output directories, and
  absence of recovery handoff/scheduler artifacts.
- [ ] Syntax-check the handoff script.
- [ ] Launch one waiter for the exact active scheduler PID.
- [ ] Verify the waiter is alive and no recovery scheduler started early.
