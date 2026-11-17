# Cantor Configuration Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Repair Cantor's prompt-method configuration contract, verify a real one-sample startup, and safely restart the four failed experiments.

**Architecture:** Keep the shared runtime strict and make `cantor.yaml` conform to the same required-field contract as working prompt methods. Protect that boundary with an OmegaConf regression test, then preserve failed artifacts and restart through the existing GPU-aware queue.

**Tech Stack:** Python 3.10, Hydra/OmegaConf, pytest, vLLM, Bash scheduler

**Spec:** `docs/superpowers/specs/2026-11-15-cantor-config-recovery-design.md`

## Global Constraints

- Preserve unrelated dirty work in the remote checkout.
- Do not change Cantor reasoning behavior.
- Do not overwrite failed output directories or logs.
- Do not restart full experiments until a one-record real startup succeeds.

## Review Focus

- Missing `file_introduction` must be caught before inference launch.
- Missing `attempt_num` must be caught before model retry logic is reached.
- Missing `is_rephrasing_question` and `data_id` must be caught before dataset generation.
- The cache setting must remain enabled.
- Existing non-Cantor queue behavior must remain green.

---

### Task 1: Pin and repair the Cantor runtime configuration contract

**Files:**
- Modify: `tests/test_gpu_queue.py`
- Modify: `configs/prompt_method/cantor.yaml`

**Interfaces:**
- Consumes: `OmegaConf.load(Path("configs/prompt_method/cantor.yaml"))`
- Produces: a prompt-method config containing `name`, `file_introduction`, `is_rephrasing_question`, `data_id`, `attempt_num`, and `is_kv_cache`

- [ ] Expand `test_cantor_config_supplies_runtime_fields` to assert the literal required values.
- [ ] Run the focused test and confirm it fails because `file_introduction` is missing.
- [ ] Add only the missing standard runtime fields to `cantor.yaml`.
- [ ] Run the focused test and all of `tests/test_gpu_queue.py` and confirm they pass.

### Task 2: Verify startup and recover the queue

**Files:**
- Preserve: `newoutput/cantor/*` by timestamped rename
- Create: one-sample smoke output under `newoutput/cantor-smoke/`
- Reuse: `scripts/gpu_queue.py`

**Interfaces:**
- Consumes: the repaired Hydra config and existing `supplemental_tot_and_cantor` task set
- Produces: a successful smoke artifact and a live or waiting scheduler for the four full Cantor tasks

- [ ] Run the project test suite and report any pre-existing failures separately.
- [ ] Run one real Cantor sample and confirm configuration setup, model initialization, and generation complete.
- [ ] Rename failed output directories with a `.failed-20261113` suffix.
- [ ] Start the existing supplemental queue on GPU 1 without altering task definitions.
- [ ] Verify the scheduler and first task state from fresh process and log output.
