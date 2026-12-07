# GPU0 MCTSv8-A MathVision Queue Handoff Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the pending GPU0 queue with MCTSv8-A MathVision followed by the existing V5.5 MathVista task, while preserving the active V5.5 MathVision child.

**Architecture:** Add one exact task factory that returns the new MathVision task and reuses the existing V5.5 MathVista task. Verify with pytest, then perform a parent-only scheduler handoff and confirm the inference child survives before launching the replacement scheduler.

**Tech Stack:** Python, pytest, existing GPU queue, Linux process control.

**Spec:** `docs/superpowers/specs/2026-12-07-gpu0-mctsv8a-mathvision-handoff-design.md`

## Global Constraints

- GPU 0 only.
- Do not interrupt the active V5.5 MathVision child.
- MCTSv8-A MathVision uses Qwen2.5-VL-7B and rollout 6.
- V5.5 MathVista remains the last task.
- Preserve dirty worktree changes; do not commit or push.

## Review Focus

- Exact pending order: MCTSv8-A MathVision then V5.5 MathVista.
- The new MathVision task must not inherit a smoke sample limit.
- Both output directories must be protected and currently absent.
- Only the verified old scheduler PID may be terminated.
- The active inference child must remain alive after handoff.

---

### Task 1: Replacement queue task set

**Files:**
- Modify: `scripts/gpu_queue.py`
- Test: `tests/test_gpu_queue.py`

- [ ] Add failing exact-definition and GPU0 CLI tests.
- [ ] Run focused tests and observe missing factory/choice failures.
- [ ] Add `gpu0_mctsv8a_mathvision_then_v55_mathvista_tasks` and register its CLI name.
- [ ] Run focused, scheduler, and repository tests.

### Task 2: Safe live scheduler handoff

**Files:** Runtime logs and PID files only.

- [ ] Independently review the code and process handoff preconditions.
- [ ] Verify old scheduler PID, active child PID, and absent outputs immediately before handoff.
- [ ] Terminate only the old scheduler and confirm the active child survives with PPID 1.
- [ ] Launch the replacement GPU0 scheduler and verify it waits while the child occupies GPU0.
- [ ] Verify command order, PID/PPID, log, and output protection.
