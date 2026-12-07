# MCTSv8-A Rollout Trace Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a default-off switch that saves one complete MCTSv8-A trace record for every rollout.

**Architecture:** Add opt-in trace state and serialization to the existing legacy `MCTS` class without changing its search path. Configure per-question trace paths from `mcts_forward_v8` only when the new prompt-method switch is enabled.

**Tech Stack:** Python, OmegaConf/Hydra configuration, JSONL, pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-mctsv8a-rollout-trace-design.md`

## Global Constraints

- `save_rollout_trace` defaults to `false`.
- One enabled run with `mcts_rollouts=R` writes exactly `R` JSONL records per question.
- Search, voting, and `generation.json` behavior remain unchanged.
- Do not modify or restart running GPU experiments.

## Review Focus

- Disabled tracing must perform no filesystem writes.
- Node identifiers must remain stable between rollouts for one question.
- JSON serialization must reject non-finite numeric values rather than emit invalid JSON.
- Empty/dead-end paths must still produce a valid record.
- Trace filenames must derive from the existing per-question tree path.

---

### Task 1: Legacy MCTS trace writer

**Files:**
- Modify: `prompt_methods/mctsv8/mcts.py`
- Create: `tests/test_mctsv8_rollout_trace.py`

**Interfaces:**
- Produces: `MCTS.configure_trace(jsonl_path, text_path, reset=False)` and one trace record per `rollout`.

- [ ] Add tests for two rollouts, stable node IDs, decisions, post-backprop values, and disabled no-write behavior.
- [ ] Run the focused tests and observe the missing-interface failure.
- [ ] Implement the minimal trace lifecycle and serialization without changing search selection or backup.
- [ ] Run focused tests until green.

### Task 2: MCTSv8-A config gate

**Files:**
- Modify: `prompt_methods/mctsv8/chartqa_mcts.py`
- Modify: `configs/prompt_method/mctsv8_a.yaml`
- Test: `tests/test_mctsv8_rollout_trace.py`

**Interfaces:**
- Consumes: `MCTS.configure_trace(...)` from Task 1.
- Produces: `_configure_rollout_trace(mcts, cfg, tree_save_path)` gated by `save_rollout_trace`.

- [ ] Add tests for enabled exact filenames, disabled no-call behavior, and the default-off YAML setting.
- [ ] Run the focused tests and observe the missing-helper/config failure.
- [ ] Add the helper, call it for fresh MCTSv8-A searches, and add the default-off config key.
- [ ] Run focused and full repository tests.
- [ ] Review the complete branch and merge only the three production/test files into the dirty main checkout.
