# MCTSv8 VPW Rescoring V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `mctsv8_vpw_rescoring_v2`, which jointly ranks sibling candidates and combines geometric-mean absolute quality with relative rank using weights `0.3/0.7`.

**Architecture:** V2 is a new prompt-method package and node type so V1 remains unchanged and checkpoints stay auditable. One scorer request contains all candidates for a parent and returns ten sampled joint evaluations; generation code converts those samples into component, absolute, relative, final-question, and answer scores consumed by the existing VPW MCTS machinery.

**Tech Stack:** Python 3.10, pytest, Hydra/OmegaConf, existing VReST VPW MCTS and model batch API.

**Spec:** `docs/superpowers/specs/2026-11-15-mctsv8-vpw-rescoring-v2-design.md`

## Global Constraints

- The method name is exactly `mctsv8_vpw_rescoring_v2`.
- Preserve `mctsv8_vpw_rescoring` behavior and files unchanged.
- Use ten joint scorer samples and a fixed denominator of ten for absolute judgments.
- Use geometric mean for absolute question quality.
- Use `final_score = 0.3 * absolute_score + 0.7 * relative_rank_score`.
- Never force terminal question dimensions or final question score to `1.0`.
- Do not add Bayesian smoothing, score caps, depth penalties, or random tie-breaking.
- Preserve unrelated dirty-worktree changes, especially the existing Cantor edit in `mllms/base_models.py`.

## Review Focus

- A ranking with duplicate, missing, unknown, or non-integer candidate IDs must contribute neutral `0.5`, not partially reorder candidates; covered in Task 1 malformed-ranking tests.
- An evaluation with a missing candidate or malformed field must count as `No` only for the affected candidate/field; covered in Task 1 parser and aggregation tests.
- A single candidate has no relative comparison and must receive neutral `0.5`; covered in Task 1 rank-normalization tests.
- Terminal candidates must retain sampled component scores and geometric absolute score; covered in Tasks 1 and 2 terminal tests.
- V2 resume must reject V1 and legacy VPW checkpoints with a clear type error; covered in Task 2 checkpoint tests.

---

### Task 1: Joint Candidate Scoring

**Files:**
- Create: `prompt_methods/mctsv8_vpw_rescoring_v2/__init__.py`
- Create: `prompt_methods/mctsv8_vpw_rescoring_v2/prompts.py`
- Create: `prompt_methods/mctsv8_vpw_rescoring_v2/generation.py`
- Create: `tests/test_mctsv8_vpw_rescoring_v2_generation.py`

**Interfaces:**
- Consumes: existing `generate_message`, model `get_response_batch(messages_batch, n, continue_final_message)`, and VPW candidate tuples `(sub_question, sub_answer)`.
- Produces: `score_candidates_joint(...) -> list[dict[str, float | bool]]`, ordered exactly like the input candidates, with component rewards, `absolute_question_reward`, `relative_rank_score`, `sub_question_reward`, `sub_answer_reward`, `base_sub_answer_reward`, and `p3pro_applied`.

- [ ] **Step 1: Write failing prompt and parser tests**

Test that one joint message contains the original problem, complete history, every candidate with stable IDs, the four judgment keys, and ranking instructions. Test complete JSON, code fences, leading text, malformed fields, missing candidates, and invalid permutations.

- [ ] **Step 2: Run generation tests and verify import/function failures**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_mctsv8_vpw_rescoring_v2_generation.py -q --tb=short`

Expected: FAIL because the V2 package/functions do not exist.

- [ ] **Step 3: Implement joint prompt construction and defensive parsing**

Define `build_joint_rescoring_messages(...)`, `parse_joint_rescoring_response(text, candidate_count)`, and rank validation. Invalid rankings return neutral rank contributions; invalid judgment fields return `False` without hiding valid fields.

- [ ] **Step 4: Write failing aggregation tests**

Pin ten-sample component means, geometric mean, best/middle/worst normalized rank scores, neutral `0.5` for invalid rankings and one candidate, exact `0.3/0.7` final score, fixed input order, and terminal candidates using sampled values rather than forced ones.

- [ ] **Step 5: Implement aggregation and the one-message joint batch call**

Define `aggregate_joint_rescoring_responses(responses, candidate_count)` and `score_candidates_joint(...)`. Call the model with one-element `messages_batch`, `n=10`, retry with existing `attempt_num`, validate the returned outer group count is one, and return one reward dictionary per candidate.

- [ ] **Step 6: Run Task 1 tests**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_mctsv8_vpw_rescoring_v2_generation.py -q --tb=short`

Expected: PASS.

### Task 2: V2 Node, Expansion, Audit, and Resume

**Files:**
- Create: `prompt_methods/mctsv8_vpw_rescoring_v2/chartqa_mcts.py`
- Create: `tests/test_mctsv8_vpw_rescoring_v2_mcts.py`

**Interfaces:**
- Consumes: Task 1 `score_candidates_joint(...)` reward dictionaries and existing VPW candidate generation/policy/MCTS classes.
- Produces: `RescoringV2VPWReasoningNode` and `mcts_forward_vpw_rescoring_v2(...)` with the existing forward return structure.

- [ ] **Step 1: Write failing node and expansion tests**

Test persistence of component, absolute, relative, final, and answer scores; `sqrt(final * answer)` search reward; one joint scoring call over normal plus reserve candidates; preserved candidate order; and no terminal score override.

- [ ] **Step 2: Run MCTS tests and verify failures**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_mctsv8_vpw_rescoring_v2_mcts.py -q --tb=short`

Expected: FAIL because the V2 node/forward do not exist.

- [ ] **Step 3: Implement the V2 node and expansion integration**

Subclass `VPWReasoningNode`, store all V2 audit fields, build only V2 child nodes, and call `score_candidates_joint` once for the combined normal/reserve candidate list before splitting children and reserve pool.

- [ ] **Step 4: Write failing audit, pickle, forward, and checkpoint tests**

Test state/pickle round trips, audit coverage for visible and reserve nodes, compatible vote output, V2 checkpoint resume, and explicit rejection of V1 and legacy roots.

- [ ] **Step 5: Implement audit and forward behavior**

Implement `_tree_audit` and `mcts_forward_vpw_rescoring_v2` following V1's external return contract while requiring `RescoringV2VPWReasoningNode` checkpoints.

- [ ] **Step 6: Run Task 2 and focused V1 regression tests**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_mctsv8_vpw_rescoring_v2_mcts.py tests/test_mctsv8_vpw_rescoring_mcts.py -q --tb=short`

Expected: PASS.

### Task 3: Configuration, Dispatch, and Regression Gate

**Files:**
- Create: `configs/prompt_method/mctsv8_vpw_rescoring_v2.yaml`
- Create: `tests/test_mctsv8_vpw_rescoring_v2_dispatch.py`
- Modify: `mllms/base_models.py`

**Interfaces:**
- Consumes: Task 2 `mcts_forward_vpw_rescoring_v2(...)`.
- Produces: Hydra composition via `prompt_method=mctsv8_vpw_rescoring_v2` and exact `Model.get_response` dispatch.

- [ ] **Step 1: Write failing Hydra and dispatch tests**

Test exact method name, V1-matching search policy fields, exact V2 forward dispatch, and unchanged V1/legacy VPW dispatch.

- [ ] **Step 2: Run dispatch tests and verify failures**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_mctsv8_vpw_rescoring_v2_dispatch.py -q --tb=short`

Expected: FAIL because the config and dispatch do not exist.

- [ ] **Step 3: Add configuration and exact model dispatch**

Copy the confirmed V1 search settings into the V2 YAML, import the V2 forward, and add the exact V2 name branch before V1 and broad MCTSv8 branches. Preserve the pre-existing Cantor import modification in `mllms/base_models.py`.

- [ ] **Step 4: Run focused V2 and V1 test suites**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests/test_mctsv8_vpw_rescoring_v2_generation.py tests/test_mctsv8_vpw_rescoring_v2_mcts.py tests/test_mctsv8_vpw_rescoring_v2_dispatch.py tests/test_mctsv8_vpw_rescoring_generation.py tests/test_mctsv8_vpw_rescoring_mcts.py tests/test_mctsv8_vpw_rescoring_dispatch.py tests/test_mctsv8_vpw_policy.py -q --tb=short`

Expected: PASS.

- [ ] **Step 5: Run the maintained regression suite**

Run: `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests -q --tb=short`

Expected: PASS, or report pre-existing unrelated failures separately with evidence.

- [ ] **Step 6: Inspect the final diff**

Run: `git diff --check` and `git diff -- prompt_methods/mctsv8_vpw_rescoring_v2 configs/prompt_method/mctsv8_vpw_rescoring_v2.yaml tests/test_mctsv8_vpw_rescoring_v2_*.py mllms/base_models.py`

Expected: no whitespace errors; only V2 additions plus the two precise V2 import/dispatch edits in `mllms/base_models.py`, with unrelated dirty changes preserved.

