# Math500 Level-4 VPW-v3 traced GPU1 implementation plan

**Goal:** Queue the traced rollout-8 VPW-v3 level-4 experiment next on GPU1.

### Task 1: Specify trace behavior with failing tests

- Extend `tests/test_mctsv8_vpw_v3_mcts.py` with assertions for one JSONL record
  per rollout, selected node IDs, candidate UCT components, post-backprop stats,
  reserve-opening metadata, and readable TXT paths.
- Run the focused test and confirm it fails before implementation.

### Task 2: Implement v3-only trace recording

- Update `prompt_methods/mctsv8_vpw_v3/mcts.py` with deterministic node IDs,
  traced standard-UCT selection, and incremental JSONL/TXT writers.
- Update `prompt_methods/mctsv8_vpw_v3/chartqa_mcts.py` to initialize per-question
  trace paths from `tree_save_path` for new searches.
- Run focused v3 tests.

### Task 3: Add and validate the GPU1 task set

- Add failing scheduler tests for the exact v3 task definition and v3-before-
  CharXiv ordering.
- Update `scripts/gpu_queue.py` with the dedicated task set and CLI mapping.
- Run scheduler tests.

### Task 4: Materialize and validate the 128-row dataset

- Generate `data/MATH/math500_level4.json` from the authoritative ID list and
  full dataset, preserving order and all row fields.
- Validate 128 unique input IDs, 128 unique output IDs, and exact normalized ID
  equality in order.

### Task 5: Verify and perform the live handoff

- Run all v3 and scheduler tests, then the repository `tests/` suite.
- Recheck the active baseline PID, scheduler PID, GPU1, and empty v3 output.
- Stop only the old scheduler, verify the baseline PID remains alive, and start
  the replacement queue with the new task set.
- Confirm the new scheduler is waiting on GPU1 and lists v3 as its first pending
  task.

