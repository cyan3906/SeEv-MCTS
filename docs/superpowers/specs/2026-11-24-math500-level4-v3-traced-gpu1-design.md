# Math500 Level-4 VPW-v3 traced GPU1 experiment

## Goal

Run `mctsv8_vpw_v3` with eight rollouts on the 128 Math500 level-4
questions, next on GPU1, without interrupting the active Math500 baseline.
Preserve enough search information to manually reconstruct every selection.

## Dataset

`math500_level4.txt` contains 128 unique underscore-form IDs. Convert
`test_<category>_<number>` to `test-<category>-<number>` and select the matching
rows from `rStar/data/MATH/test_all.json` in the ID-file order. Refuse to create
the subset if an ID is missing, duplicated, or maps ambiguously.

## Search trace

Only `mctsv8_vpw_v3` gains tracing. For each question, write next to the pickle
tree:

- `<id>.trace.jsonl`: one strict-JSON record per completed rollout, containing
  the selected path, each selection point, every visible child's reward, Q, N,
  mean, exploration and UCT value, reserve activation/opening information, and
  post-backpropagation statistics.
- `<id>.trace.txt`: an append-only human-readable path summary.

Use deterministic tree-position IDs (`0`, `0.1`, `0.1.2`, ...). Represent an
unvisited child's infinite UCT as the string `"inf"`, keeping JSON standards
compliant. Flush after every completed rollout. Keep the existing root and MCTS
pickle files unchanged.

## Scheduling handoff

Add a dedicated queue task set ordered as:

1. Math500 level-4 `mctsv8_vpw_v3`, rollout 8, Qwen2.5-7B.
2. The pending CharXiv unpruned recovery task from the current queue.

The running scheduler has already materialized its pending list, so source edits
cannot reprioritize it. After tests pass, stop only that scheduler process; do
not signal its independently sessioned inference child. Start the replacement
queue, which waits for GPU1 to become idle and then launches v3 first.

