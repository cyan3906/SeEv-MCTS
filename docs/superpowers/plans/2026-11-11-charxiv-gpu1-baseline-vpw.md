# CharXiv GPU 1 Baseline and VPW Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and launch a GPU 1 queue that runs CharXiv baseline and VPW with eight rollouts each.

**Architecture:** Add two `Task` values behind one combined builder in the existing scheduler. Register one CLI task-set name and rely on the current sequential queue and GPU-idle checks.

**Tech Stack:** Python, argparse, pytest, Hydra.

**Spec:** `docs/superpowers/specs/2026-11-11-charxiv-gpu1-baseline-vpw-design.md`

## Global Constraints

- Preserve all existing dirty work in `scripts/gpu_queue.py` and `tests/test_gpu_queue.py`.
- Both jobs use `qwen25vl_7b`, `data=charxiv`, and `prompt_method.mcts_rollouts=8`.
- Never launch into a non-empty target output directory.

## Review Focus

- Confirm baseline precedes VPW in the combined queue.
- Confirm the two output directories are distinct and exact.
- Confirm both jobs override rollouts to eight rather than inheriting method defaults.
- Confirm the CLI passes physical GPU index 1 through unchanged.
- Confirm existing task sets remain available.

---

### Task 1: Add the CharXiv combined task set

**Files:**
- Modify: `scripts/gpu_queue.py`
- Test: `tests/test_gpu_queue.py`

**Interfaces:**
- Produces: `charxiv_baseline_then_vpw_tasks(project_root=PROJECT_ROOT) -> list[Task]` and CLI task set `charxiv_baseline_then_vpw`.

- [ ] Write tests asserting both exact tasks, rollout overrides, outputs, ordering, and CLI GPU 1 forwarding.
- [ ] Run `python -m pytest tests/test_gpu_queue.py -q --tb=short` and verify failure because the builder and task-set choice are absent.
- [ ] Implement the minimal builder and CLI registration.
- [ ] Run the targeted test file and then the full pytest suite.
- [ ] Check output directories and GPU state; launch the task set on `--gpu-index 1` and verify the scheduler is waiting or has started the baseline.
