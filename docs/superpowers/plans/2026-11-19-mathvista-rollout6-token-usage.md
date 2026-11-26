# MathVista Rollout-6 Token Usage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record exact per-record output-token usage for MCTSv8/VPW and safely queue the full MathVista rollout-6 comparison on GPU1.

**Architecture:** Add model-local accounting around the three Qwen2.5-VL vLLM generation paths used by these methods, then snapshot it from the sequential MathVista generator. Register an isolated protected baseline→VPW scheduler task set and launch it only after the existing GSM8K-Hard scheduler exits.

**Tech Stack:** Python 3.10, vLLM RequestOutput token IDs, pytest, Hydra, existing GPU queue.

**Spec:** `docs/superpowers/specs/2026-11-19-mathvista-rollout6-token-usage-design.md`

## Global Constraints

- Count actual generated token IDs across retained, discarded, diverse, and reward outputs.
- Persist per-record `token_usage` with total, call count, sequence count, and call-type breakdown.
- Both experiments use full MathVista, `qwen25vl_7b`, and rollout 6.
- Outputs are exactly `newoutput/baseline_rollout6/mathvista` and `newoutput/mctsv8_vpw_rollout6/mathvista`.
- Never overlap this scheduler with the active GSM8K-Hard GPU1 scheduler.
- Preserve all unrelated dirty-worktree changes.

## Review Focus

- A batched RequestOutput must sum every candidate sequence, not only index zero.
- Baseline and VPW call paths must both contribute to the same per-record total.
- Counters must reset between records and return detached snapshots.
- Failed records must retain partial token usage already consumed.
- Scheduler commands must use identical data/model/rollout settings and distinct protected outputs.

---

### Task 1: Exact output-token accounting

**Files:**
- Modify: `mllms/base_models.py`
- Modify: `utils/generate.py`
- Test: `tests/test_mctsv8_qwen25vl.py`

**Interfaces:**
- Produces: `Qwen2_VL_Model.reset_token_usage()`, `get_token_usage()`, and internal recording by call type.
- Consumes: vLLM RequestOutput objects with candidate `token_ids`.

- [ ] Write failing tests for summing candidates/call types, reset/snapshot isolation, and MathVista record persistence behavior.
- [ ] Run focused tests and confirm failures are caused by missing accounting APIs.
- [ ] Implement minimal model accounting and MathVista reset/snapshot persistence, including failure snapshots.
- [ ] Run token-accounting and related MCTS tests until green.

### Task 2: MathVista rollout-6 GPU1 task set

**Files:**
- Modify: `scripts/gpu_queue.py`
- Test: `tests/test_gpu_queue.py`

**Interfaces:**
- Produces: `mathvista_rollout6_baseline_then_vpw_tasks()` and CLI task set `mathvista_rollout6_baseline_then_vpw`.

- [ ] Write failing tests for exact task definitions, command overrides, ordering, output protection, and GPU1 CLI selection.
- [ ] Run scheduler tests and confirm RED for the missing factory/task set.
- [ ] Implement the two-task factory and CLI mapping without changing shared scheduler behavior.
- [ ] Run focused and complete scheduler tests until green.

### Task 3: Validate and hand off launch

**Files:**
- Create at runtime: dedicated MathVista scheduler log and PID file.
- Create at runtime: a dependency handoff log/PID if the GSM8K-Hard queue is still active.

**Interfaces:**
- Consumes: the tested task set and the active GSM scheduler PID.
- Produces: exactly one MathVista scheduler after the GSM scheduler exits.

- [ ] Verify output directories, current scheduler identity, GPU index, and exact commands.
- [ ] Run relevant tests and diff checks.
- [ ] If GSM is active, start one lightweight handoff watcher that waits for that exact PID; otherwise launch directly.
- [ ] Verify no competing MathVista scheduler exists and report the observed state.
