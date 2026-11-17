# Cantor Capability Expert Routing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement an eight-expert capability-routed Cantor workflow and enable it in VReST.

**Architecture:** A planner selects relevant experts from question/image content, selected experts produce structured evidence, a synthesizer drafts an answer, the verifier checks it, and a final fusion produces the answer. The workflow keeps the existing `cantor_forward(query, img_path, model)` boundary.

**Tech Stack:** Python 3.10, existing VReST model adapters, pytest.

**Spec:** `docs/superpowers/specs/2026-11-11-cantor-expert-routing-design.md`

## Global Constraints

- Exactly eight predefined experts; verifier always runs after synthesis.
- Routing uses question and optional image only, never dataset name.
- No BFS/tree search and no added dependencies.
- Preserve unrelated changes in the dirty remote `dev` checkout.

## Review Focus

- Text-only MATH-500 input must not emit image content.
- Qwen3-VL and Qwen2/2.5-VL must receive their native image content types.
- Malformed planner JSON must produce a safe fallback plan.
- Unknown, duplicate, or verifier planner selections must not execute.
- Passed or failed verification must feed exactly one final fusion pass.

---

### Task 1: Expert catalog, parsing, and message boundaries

**Files:**
- Create: `prompt_methods/cantor/prompts.py`
- Modify: `prompt_methods/cantor/cantor.py`
- Test: `tests/test_cantor.py`

**Interfaces:**
- Produces: `EXPERTS`, `build_messages(model, prompt, image_url)`, `parse_json_object(text)`, `parse_plan(text, has_image)`.

- [ ] Write tests for the exact catalog, multimodal/text message shapes, plan filtering, and malformed-plan fallback.
- [ ] Run the focused tests and confirm they fail because the new interfaces do not exist.
- [ ] Implement the minimal catalog, prompts, parsers, and message builder.
- [ ] Run the focused tests and confirm they pass.

### Task 2: Cantor orchestration and verification

**Files:**
- Modify: `prompt_methods/cantor/cantor.py`
- Test: `tests/test_cantor.py`

**Interfaces:**
- Produces: `cantor_forward(query: str, img_path: str | None, model) -> dict` with `response` and `cantor_trace`.

- [ ] Write tests for selected-expert execution, pass-through verification, and one-pass final fusion.
- [ ] Run the tests and confirm they fail because orchestration is absent.
- [ ] Implement plan, execute, synthesize, verify, and final fuse stages.
- [ ] Run the focused tests and confirm they pass.

### Task 3: VReST registration and regression verification

**Files:**
- Modify: `mllms/base_models.py`
- Test: `tests/test_cantor.py`

**Interfaces:**
- Consumes: `cantor_forward(query, img_path, model)`.
- Produces: `Model.get_response` dispatch for `prompt_method.name == "cantor"`.

- [ ] Write a dispatch behavior test that exercises the real `Model.get_response` branch with a lightweight model double.
- [ ] Run it and confirm failure from the disabled Cantor import.
- [ ] Enable the Cantor import without changing other dispatch branches.
- [ ] Run Cantor tests, then the full pytest suite, reporting any pre-existing failures.

