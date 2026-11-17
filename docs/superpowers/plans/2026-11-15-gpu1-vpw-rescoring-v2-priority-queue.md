# GPU 1 VPW Rescoring V2 Priority Queue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Insert MathVision rollout 10 and MathVista rollout 8 using `mctsv8_vpw_rescoring_v2` ahead of the four currently waiting Cantor jobs on GPU 1.

**Architecture:** Add two isolated V2 task factories and one combined priority task set to the existing scheduler. Because the live queue has not launched a child inference process and cannot be mutated in memory, replace only its waiting scheduler process with the verified six-task queue; do not interrupt the unrelated process occupying GPU 1.

**Tech Stack:** Python 3.10, pytest, existing `scripts/gpu_queue.py`.

**Spec:** User-approved queue order in the current conversation.

## Global Constraints

- Queue order: MathVision V2 rollout 10, MathVista V2 rollout 8, then the existing four Cantor tasks in their current order.
- Use `qwen25vl_7b` and `prompt_method=mctsv8_vpw_rescoring_v2` for both V2 jobs.
- Use protected output directories under `newoutput/mctsv8_vpw_rescoring_v2/{mathvision,mathvista}`.
- Target GPU 1 and retain the existing idle thresholds of 1024 MiB and 10% utilization.
- Do not stop or alter the unrelated DOT_OOD process occupying GPU 1.
- Preserve all unrelated dirty-worktree changes.

### Task 1: Add and Verify Priority Task Set

- [ ] Add failing tests for both V2 task definitions, exact commands, protected outputs, six-task order, and CLI selection on GPU 1.
- [ ] Run `python -m pytest tests/test_gpu_queue.py -q --tb=short` and verify RED for missing factories/task set.
- [ ] Implement the two factories, combined queue factory, CLI choice, and task-set mapping.
- [ ] Run `python -m pytest tests/test_gpu_queue.py -q --tb=short` and the full `tests` suite; expect PASS.

### Task 2: Replace Waiting Scheduler

- [ ] Recheck PID 3055487 has no running VReST inference child and GPU 1 is still occupied by the unrelated process.
- [ ] Gracefully terminate only PID 3055487 and verify it exits.
- [ ] Start `gpu_queue.py --task-set gpu1_vpw_rescoring_v2_priority_then_cantor --gpu-index 1` as a persistent background scheduler with a dedicated log and PID file.
- [ ] Verify the new PID, six-task startup log, GPU 1 target, idle thresholds, and waiting state.

