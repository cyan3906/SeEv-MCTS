# V5.5 Qwen2.5-VL MathVision/MathVista Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add protected GPU 0 smoke and full queues for V5.5 on MathVision and MathVista with Qwen2.5-VL-7B and six rollouts.

**Architecture:** Add a reusable record limit to the existing multimodal loaders so smoke tasks can select one item without maintaining duplicate datasets. Register separate smoke and full task factories in the existing GPU queue. Run and validate smoke synchronously; only then launch the full queue detached on GPU 0.

**Tech Stack:** Python, Hydra, pytest, existing `gpu_queue.py`, Qwen2.5-VL/vLLM.

**Spec:** `docs/superpowers/specs/2026-12-07-v55-qwen25vl-mathvision-mathvista-design.md`

## Global Constraints

- GPU 0 only; GPU 1 must remain untouched.
- `qwen25vl_7b`, `mctsv8_vpw_v5_5`, rollout 6.
- MathVision and MathVista remain separate tasks and outputs.
- Full tasks launch only after both one-item smoke tasks succeed.
- Preserve all existing dirty-worktree changes; do not commit or push.

## Review Focus

- A smoke limit must select exactly one record for both dict-backed MathVista and JSONL-backed MathVision.
- Full tasks must not inherit the smoke limit.
- Image paths must be preserved through V5.5 to Qwen2.5-VL.
- Existing non-empty outputs must be rejected.
- GPU selection must remain exactly GPU 0.

---

### Task 1: Multimodal smoke record limit

**Files:**
- Modify: `utils/generate.py`
- Test: `tests/test_math500_vpw.py`

**Interfaces:**
- Produces: `limit_mapping_records(records: dict, max_samples=None) -> dict`
- Consumed by: `gen_mathvision` and `gen_mathvista`

- [ ] Add failing tests proving `None` preserves all ordered records and `1` keeps only the first record.
- [ ] Run the focused test and observe failure because the helper is absent.
- [ ] Implement the helper and apply it in both multimodal generators via optional `cfg.data.max_samples`.
- [ ] Run the focused test and `tests/test_math500_vpw.py` to green.

### Task 2: GPU 0 V5.5 smoke/full task sets

**Files:**
- Modify: `scripts/gpu_queue.py`
- Test: `tests/test_gpu_queue.py`

**Interfaces:**
- Produces: `v55_qwen25vl_multimodal_smoke_tasks()` and `v55_qwen25vl_multimodal_full_tasks()`
- Consumed by: repeatable `--task-set` registry

- [ ] Add failing exact-definition and CLI tests for smoke and full queues.
- [ ] Run focused tests and observe missing factories/choices.
- [ ] Add the two factories and CLI mappings with protected, separate outputs.
- [ ] Run focused tests, full scheduler tests, then the repository suite.

### Task 3: Runtime gate and launch

**Files:**
- Runtime outputs and logs only.

**Interfaces:**
- Consumes: the smoke/full task sets from Task 2.
- Produces: validated smoke artifacts and a detached full GPU 0 scheduler.

- [ ] Launch the smoke task set on GPU 0 and monitor it to terminal status.
- [ ] Verify each smoke `generation.json` has exactly one valid response and tree checkpoint.
- [ ] If and only if both pass, launch the full task set on GPU 0.
- [ ] Verify the full scheduler PID, GPU 0 binding, task order, log, and protected output paths.
