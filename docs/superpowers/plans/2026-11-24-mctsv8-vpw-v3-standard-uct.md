# MCTSv8 VPW v3 Standard UCT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `mctsv8_vpw_v3`, identical to VPW except for standard mean-value UCT and mean backup.

**Architecture:** Reuse the existing VPW node, generation, reserve policy, and audit code. Introduce a small MCTS subclass that owns the changed backup/selection semantics and a v3 forward wrapper that instantiates it; register it explicitly through Hydra and `Model.get_response`.

**Tech Stack:** Python, pytest, Hydra/OmegaConf

**Spec:** `docs/superpowers/specs/2026-11-24-mctsv8-vpw-v3-standard-uct-design.md`

## Global Constraints

- Existing `prompt_methods/mctsv8_vpw` files and behavior must remain unchanged.
- Python package/config name is `mctsv8_vpw_v3`; display descriptions may call it `mctsv8_vpw-v3`.
- Standard UCT exploitation is `Q/N`; unvisited visible children receive priority.
- Reserve activation, widths, reward generation, rollout count, voting, and audit remain identical to VPW.
- Preserve unrelated dirty-worktree changes.

## Review Focus

- A child with a lucky historical maximum but lower mean must not beat a child with a higher mean when exploration terms are equal.
- Backpropagation must not overwrite the immutable node reward used for reserve ordering and activation.
- An unvisited child must be selected before visited children without division-by-zero or `log(0)`.
- Reserve activation must still use the parent backpropagated mean and strict `> 0.8`.
- Explicit v3 dispatch must not fall through to legacy `mctsv8` or alter existing VPW dispatch.

---

### Task 1: Standard mean-value UCT core

**Files:**
- Create: `prompt_methods/mctsv8_vpw_v3/__init__.py`
- Create: `prompt_methods/mctsv8_vpw_v3/mcts.py`
- Create: `tests/test_mctsv8_vpw_v3_mcts.py`

**Interfaces:**
- Consumes: `prompt_methods.mctsv8_vpw.mcts.VPWMCTS`
- Produces: `StandardUCTVPWMCTS._back_propagate(path, reward=0.0)` and `StandardUCTVPWMCTS._uct(node, log_n_f)`

- [ ] Write failing tests for mean UCT, unvisited priority, mean backup, immutable node reward, and unchanged activation.
- [ ] Run `python -m pytest tests/test_mctsv8_vpw_v3_mcts.py -q --tb=short` and verify import/test failures.
- [ ] Implement `StandardUCTVPWMCTS` by subclassing `VPWMCTS`; accumulate `Q` and `N`, do not call `set_reward`, return positive infinity for unvisited children, and use `Q/N` for visited-child exploitation.
- [ ] Run the focused test and verify all v3 MCTS tests pass.

### Task 2: VPW-compatible forward path and configuration

**Files:**
- Create: `prompt_methods/mctsv8_vpw_v3/chartqa_mcts.py`
- Create: `configs/prompt_method/mctsv8_vpw_v3.yaml`
- Modify: `tests/test_mctsv8_vpw_v3_mcts.py`

**Interfaces:**
- Consumes: `VPWReasoningNode`, `_tree_audit`, VPW voting behavior, and `StandardUCTVPWMCTS`
- Produces: `mcts_forward_vpw_v3(query, img_path, is_pkl, tree_save_path, model, cfg=None, embedding_model=None)`

- [ ] Add failing tests proving the v3 forward path instantiates the standard-UCT class and can restore a v3 checkpoint.
- [ ] Run the focused test and verify failure before implementation.
- [ ] Implement the v3 forward wrapper with the same result/memory schema, rollout loop, reserve behavior, audit, and final voting as VPW.
- [ ] Copy VPW Hydra values into `mctsv8_vpw_v3.yaml`, changing only `name` and `file_introduction`.
- [ ] Run the focused test and verify it passes.

### Task 3: Explicit dispatch and regression safety

**Files:**
- Modify: `mllms/base_models.py`
- Create: `tests/test_mctsv8_vpw_v3_dispatch.py`

**Interfaces:**
- Consumes: `mcts_forward_vpw_v3`
- Produces: Hydra selection and `Model.get_response` dispatch for `mctsv8_vpw_v3`

- [ ] Add failing tests for Hydra config values, explicit v3 dispatch, existing VPW dispatch, and legacy MCTSv8 fallback.
- [ ] Run `python -m pytest tests/test_mctsv8_vpw_v3_dispatch.py -q --tb=short` and verify failure.
- [ ] Add the v3 import and exact-name dispatch branch before the existing VPW/generic MCTSv8 branches.
- [ ] Run v3 MCTS and dispatch tests.
- [ ] Run existing VPW core, policy, generation, and dispatch tests to prove the previous method is unchanged.
- [ ] Inspect the scoped Git diff and confirm no original VPW source file changed.
