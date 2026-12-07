# GPU 1 V5.5 AIME/GSM Scheduler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add AIME 2026 and GSM8K-hard 300 as separate V5.5/Qwen2.5-7B/rollout-6 task sets and queue both safely on GPU 1.

**Architecture:** Each dataset has its own factory returning exactly one `Task`, with independent input, log, and output paths. The existing scheduler CLI accepts repeated `--task-set` flags, flattens the selected one-task sets in argument order, and runs them through one GPU 1 scheduler process so they cannot race for the device.

**Tech Stack:** Python, argparse, pytest, Hydra task overrides

**Spec:** User-approved chat request dated 2026-12-05.

## Global Constraints

- Keep AIME 2026 and GSM8K-hard 300 as separate task sets and separate inference jobs.
- Use `mctsv8_vpw_v5_5`, `qwen25_7b`, and `prompt_method.mcts_rollouts=6`.
- Run AIME first and GSM second on physical GPU 1 after the current Math500 job releases the GPU.
- Refuse to overwrite non-empty output directories.
- Preserve all existing uncommitted scheduler changes.

## Review Focus

- Repeated `--task-set` values must preserve command-line order.
- A single `--task-set` invocation must remain backward compatible.
- No task-set option must still select `default`.
- Each dataset must resolve to its exact 30/300-record input path.
- Both tasks must have distinct protected output directories and logs.

---

### Task 1: Independent V5.5 Dataset Tasks

**Files:**
- Modify: `scripts/gpu_queue.py`
- Test: `tests/test_gpu_queue.py`

**Interfaces:**
- Produces: `aime2026_mctsv8_vpw_v5_5_rollout6_tasks(project_root)` and `gsm8khard_mctsv8_vpw_v5_5_rollout6_tasks(project_root)`, each returning one `Task`.

- [ ] Write failing tests asserting exact model, method, rollout, input, log, output, and overwrite protection for both single-task factories.
- [ ] Run the focused tests and verify they fail because the factories do not exist.
- [ ] Implement both factories with exact independent paths and names.
- [ ] Run the focused tests and verify they pass.

### Task 2: Repeated Task-Set Selection

**Files:**
- Modify: `scripts/gpu_queue.py`
- Test: `tests/test_gpu_queue.py`

**Interfaces:**
- Consumes: both task factories from Task 1.
- Produces: repeatable `--task-set` selection flattened into one ordered scheduler queue.

- [ ] Write a failing CLI test selecting the AIME and GSM task sets with two flags and asserting two separate tasks in order on GPU 1.
- [ ] Run the focused test and verify it fails because the choices/append behavior are absent.
- [ ] Register both choices and mappings, change `--task-set` to append, normalize no selection to `default`, and flatten selected factories.
- [ ] Run the focused and existing scheduler tests.

### Task 3: Launch and Verify GPU 1 Scheduler

**Files:**
- Create runtime log: `run_logs/gpu1_v55_rollout6_aime_then_gsm_scheduler.log`
- Create runtime PID file: `run_logs/gpu1_v55_rollout6_aime_then_gsm_scheduler.pid`

**Interfaces:**
- Consumes: repeated task-set CLI from Task 2.
- Produces: one waiting scheduler process targeting GPU 1.

- [ ] Run maintained tests and report pre-existing failures separately.
- [ ] Start one scheduler with two repeated `--task-set` flags in AIME-then-GSM order.
- [ ] Verify the scheduler PID is alive, scans only GPU 1, sees the current Math500 job as busy, and has not launched either queued task early.
