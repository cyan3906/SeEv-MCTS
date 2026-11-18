# MathVision Rollout-8 Baseline and VPW Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and launch a protected GPU1 queue for full MathVision MCTSv8 baseline and VPW experiments at rollout 8.

**Architecture:** Extend the existing task-factory scheduler with one two-task factory and CLI mapping. Reuse existing command construction, output protection, and GPU idle gating without changing shared scheduler behavior.

**Tech Stack:** Python 3.10, pytest, Hydra/OmegaConf, existing `scripts/gpu_queue.py`.

**Spec:** `docs/superpowers/specs/2026-11-18-mathvision-rollout8-baseline-vpw-design.md`

## Global Constraints

- Both jobs use full `mathvision`, `qwen25vl_7b`, and `prompt_method.mcts_rollouts=8`.
- Queue order is `mctsv8` baseline followed by `mctsv8_vpw`.
- Outputs are exactly `newoutput/baseline_rollout8/mathvision` and `newoutput/mctsv8_vpw_rollout8/mathvision`.
- Both output directories are protected with `require_empty_output_dir=True`.
- Launch only on physical GPU 1 with 1024 MiB and 10% idle thresholds.
- Preserve unrelated worktree changes and existing outputs.

## Review Focus

- The two jobs must use identical data and model configurations.
- The rollout override must reach both generated inference commands.
- Baseline and VPW must never share an output directory.
- CLI selection must preserve baseline-before-VPW order and GPU1 targeting.
- A non-empty output directory must block launch through existing protection.

---

### Task 1: Add the MathVision rollout-8 task set

**Files:**
- Modify: `scripts/gpu_queue.py`
- Test: `tests/test_gpu_queue.py`

**Interfaces:**
- Consumes: existing `Task`, `build_inference_command`, task-set CLI mapping, and `run_queue`.
- Produces: `mathvision_rollout8_baseline_then_vpw_tasks(project_root=PROJECT_ROOT) -> list[Task]` and CLI task set `mathvision_rollout8_baseline_then_vpw`.

- [ ] **Step 1: Write failing factory and CLI tests**

Assert exact data/model/prompt/rollout settings, names, logs, protected output
paths, task order, generated commands, CLI selection, and GPU index 1.

- [ ] **Step 2: Run focused tests and verify RED**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_gpu_queue.py -q --tb=short`
Expected: FAIL because the factory and task set do not exist.

- [ ] **Step 3: Add the minimal factory and task-set mapping**

Implement the exact interface and values above without changing queue behavior.

- [ ] **Step 4: Run focused and full scheduler tests**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_gpu_queue.py -q --tb=short`
Expected: all tests PASS.

### Task 2: Validate and launch the GPU1 queue

**Files:**
- Create remotely at runtime: `run_logs/gpu1_mathvision_rollout8_baseline_then_vpw.scheduler.log`
- Create remotely at runtime: `run_logs/gpu1_mathvision_rollout8_baseline_then_vpw.pid`

**Interfaces:**
- Consumes: CLI task set `mathvision_rollout8_baseline_then_vpw`.
- Produces: one persistent scheduler process targeting GPU1.

- [ ] **Step 1: Validate output, process, and GPU preconditions**

Confirm both output directories are absent or empty, no conflicting scheduler is
running, and GPU1 state can be read.

- [ ] **Step 2: Launch the persistent scheduler**

Start `scripts/gpu_queue.py --task-set mathvision_rollout8_baseline_then_vpw --gpu-index 1 --max-memory-used-mb 1024 --max-utilization 10` detached with the dedicated PID and scheduler log files.

- [ ] **Step 3: Verify launched state**

Confirm the PID is live and the log reports two approved tasks, GPU1, exact idle
thresholds, and either a safe waiting state or baseline launch.
