# GPU1 MCTSv8-A AIME/GSM Scheduler Plan

> **Goal:** Add two independent GPU1 queue task sets for MCTSv8-A with Qwen2.5-7B and six rollouts, then launch them in AIME2026-to-GSM8K-hard order without interrupting the active V5.5 run.

## Architecture

Extend the existing task-factory registry in `scripts/gpu_queue.py`. Each dataset gets one protected task and its own output directory. Reuse the scheduler's repeatable `--task-set` option so one background scheduler preserves the requested order while polling GPU1 until it is idle.

## Technology

Python, pytest, Hydra overrides, existing `gpu_queue.py` polling scheduler, nohup.

## Tasks

1. Add failing tests for exact AIME2026 and GSM8K-hard300 task definitions and repeated CLI selection order.
2. Add the two task factories and register their CLI names.
3. Run focused tests, the complete scheduler test file, and the repository test suite.
4. Obtain an independent read-only review.
5. Launch a detached GPU1 scheduler, verify its PID/log/order, and confirm it waits without disturbing the active V5.5 job.

## Safety Constraints

- Preserve all existing dirty-worktree changes.
- Do not stop or alter the active V5.5 scheduler/job.
- Require empty new output directories to prevent overwrites.
- Do not commit unless explicitly requested.
