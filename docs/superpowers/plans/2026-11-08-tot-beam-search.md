# Beam-search ToT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement value-guided beam-search Tree of Thoughts for VReST multimodal QA.

**Architecture:** `prompt_methods/tot/utils_call.py` owns message construction, parsing, and batched model boundaries; `prompt_methods/tot/tot.py` owns immutable search states and beam selection. Candidate generation, partial-path evaluation, final generation, and final evaluation are distinct batched phases.

**Tech Stack:** Python, pytest, Hydra/OmegaConf-compatible configuration, VReST's existing vLLM model wrapper.

**Spec:** `docs/superpowers/specs/2026-11-08-tot-beam-search-design.md`

## Global Constraints

- Preserve `tot_forward(cfg, question, image_url, model)` and the top-level `{"response": ...}` result.
- Thought unit is exactly one sub-question plus its temporary answer.
- Defaults: tree width 3, beam width 2, maximum depth 4, one value sample, three final answers per state.
- All multi-prompt phases use `get_response_batch`; no real model is loaded in unit tests.
- Preserve unrelated remote changes and do not reset or reformat unrelated files.

## Review Focus

- A generation layer where every model output is malformed must still terminate safely and finalize the previous beam.
- Duplicate thoughts from one or multiple parents must not consume extra beam slots.
- Missing or out-of-range evaluator scores must receive a deterministic fallback score.
- Tied scores must preserve generation order for reproducible beam membership.
- Final candidates without an explicit answer marker must never become the returned answer.

---

### Task 1: ToT model-boundary and parsing helpers

**Files:**
- Modify: `prompt_methods/tot/prompts.py`
- Modify: `prompt_methods/tot/utils_call.py`
- Create: `tests/test_tot.py`

**Interfaces:**
- Produces: `build_messages(cfg, prompt, image_url) -> list[dict]`, `parse_thought(text) -> tuple[str, str] | None`, `parse_value(text) -> float`, `extract_explicit_answer(text) -> str | None`, and batched generation/evaluation helpers consumed by Task 2.

- [ ] **Step 1: Write failing helper tests**

Add tests proving Qwen2.5/Qwen3 multimodal message shapes, strict thought parsing, score clamping/fallback, case-insensitive explicit-answer extraction, batched candidate generation, and batched value evaluation.

- [ ] **Step 2: Run helper tests and verify RED**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_tot.py -q --tb=short`

Expected: FAIL because the new helper interfaces do not exist.

- [ ] **Step 3: Implement the minimal prompts and helpers**

Implement the exact interfaces above. Normalize both `{"response": [...]}` and raw batch-list results. Deduplicate thoughts by normalized question-and-answer text while preserving first occurrence.

- [ ] **Step 4: Run helper tests and verify GREEN**

Run the Task 1 pytest command; expected PASS.

### Task 2: Beam search and final-answer selection

**Files:**
- Modify: `prompt_methods/tot/tot.py`
- Modify: `configs/prompt_method/tot.yaml`
- Modify: `tests/test_tot.py`

**Interfaces:**
- Consumes: Task 1 helpers.
- Produces: `Thought`, `SearchState`, `validate_search_config(cfg)`, and `tot_forward(cfg, question, image_url, model)`.

- [ ] **Step 1: Write failing search behavior tests**

Add deterministic fake-model tests proving Top-K pruning at every depth, stable tie ordering, the four-step depth bound, malformed-layer fallback to finalization, invalid configuration rejection before model calls, final-answer scoring, and exclusion of answers without explicit markers.

- [ ] **Step 2: Run search tests and verify RED**

Run the Task 1 pytest command; expected FAIL because existing `tot_forward` exhaustively expands without value selection.

- [ ] **Step 3: Implement minimal beam search**

Use frozen dataclasses for serializable thought/state records. Expand the current beam, batch-score resulting states, retain stable Top-K, then independently generate and score final candidates. Return `response`, `answer_extract_status`, and a JSON-serializable `tot_trace`.

- [ ] **Step 4: Update ToT configuration**

Replace `decompose_question_num`/`return_num` with the selected search parameters while retaining `attempt_num`, `data_id`, and existing prompt-method metadata.

- [ ] **Step 5: Run focused tests and verify GREEN**

Run the Task 1 pytest command; expected PASS.

### Task 3: Integration regression and remote verification

**Files:**
- Verify: `mllms/base_models.py`
- Verify: `utils/generate.py`
- Modify only if a failing integration test proves necessary.

**Interfaces:**
- Consumes: unchanged `tot_forward` and response contract.
- Produces: a prompt method selectable as `prompt_method=tot` without dispatcher changes.

- [ ] **Step 1: Add a dispatcher/config composition test if existing coverage does not exercise ToT**

Assert Hydra composes `prompt_method=tot` with the new defaults and `Model.get_response` continues to dispatch to `tot_forward` through the existing branch.

- [ ] **Step 2: Run focused ToT and relevant model-wrapper tests**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_tot.py tests/test_mctsv8_qwen25vl.py -q --tb=short`

Expected: PASS.

- [ ] **Step 3: Run the complete project suite**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest -q --tb=short`

Expected: PASS, or report every pre-existing/environmental failure by name.

- [ ] **Step 4: Inspect the remote diff**

Confirm only the ToT implementation, ToT config, new tests, and approved design/plan changed; preserve `mllms/cache_hit_ratio.txt` as an unrelated pre-existing modification.
