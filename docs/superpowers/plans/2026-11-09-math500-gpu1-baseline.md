# Math500 GPU 1 VPW and Baseline Queue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Queue full Math500 VPW followed by full MCTSv8 baseline on GPU 1, both with eight rollouts and separate outputs.

**Architecture:** Parameterize the existing single-GPU scheduler with a target GPU index, then add a combined ordered task set.  Preserve GPU 0 as the default for all existing invocations.

**Tech Stack:** Python 3.10, argparse, subprocess, pytest, existing VReST Hydra entrypoint.

**Spec:** `docs/superpowers/specs/2026-11-09-math500-gpu1-baseline-design.md`

## Global Constraints

- Do not rerun the completed VPW smoke.
- Do not interrupt existing inference processes.
- Queue only on physical GPU 1 using `CUDA_VISIBLE_DEVICES=1`.
- Run VPW before baseline; both use `mcts_rollouts=8`.
- Store results below the existing `newoutput` root in distinct Hydra directories.

## Review Focus

- An explicit GPU 1 target must query and launch on GPU 1, not the default GPU 0.
- Existing callers that omit a GPU index must remain on GPU 0.
- The combined task order must remain VPW then baseline.
- Baseline must use `mctsv8`, not `mctsv8_vpw` or `mctsv8_a`.
- Baseline must carry the rollout override without changing the shared MCTSv8 config.

---

### Task 1: Parameterized GPU target and ordered Math500 task set

**Files:**
- Modify: `scripts/gpu_queue.py`
- Modify: `tests/test_gpu_queue.py`

**Interfaces:**
- Produces: `query_gpu_states(target_gpu_index=0)`.
- Extends: `run_queue(..., target_gpu_index=0)`.
- Produces: `math500_mctsv8_baseline_tasks()` and `math500_vpw_then_baseline_tasks()`.
- Produces: CLI `--gpu-index` and task set `math500_vpw_then_baseline`.

- [ ] Write failing tests for GPU 1 query/launch, GPU 0 default compatibility, exact baseline command, and combined order.
- [ ] Run the targeted tests and verify expected missing-interface failures.
- [ ] Implement the minimal scheduler parameter and task definitions.
- [ ] Run scheduler tests and the full `tests/` suite.

### Task 2: Safe remote launch

**Files:**
- Sync Task 1 plus this spec/plan to the existing remote checkout.

**Interfaces:**
- Consumes: Task 1 combined task set and target GPU CLI.

- [ ] Confirm the remote scheduler hash still matches the captured source.
- [ ] Confirm GPU 1 state and absence of another Math500 full scheduler.
- [ ] Start `math500_vpw_then_baseline` with `--gpu-index 1` in the background.
- [ ] Verify the scheduler log names GPU 1 and launches VPW first.
