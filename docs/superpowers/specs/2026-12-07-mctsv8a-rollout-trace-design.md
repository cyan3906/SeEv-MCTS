# MCTSv8-A Rollout Trace Design

## Intent

Add an opt-in trace for every MCTSv8-A rollout so experiments with, for example, `mcts_rollouts=10` retain ten inspectable search records per question, matching the V5.5 trace shape.

## Behavior

- Add `prompt_method.save_rollout_trace`, defaulting to `false` in `mctsv8_a.yaml`.
- When enabled and a tree output path is available, create one `<question>.trace.jsonl` and one `<question>.trace.txt` file.
- Append exactly one record after each rollout. JSONL records contain the selected path, candidate decisions, and post-backpropagation `Q`, `N`, and mean values. Text records provide a compact human-readable path.
- Keep `generation.json`, final voting, selection, expansion, simulation, reward backup, and all default MCTSv8-A behavior unchanged.
- When disabled, create no trace files and add no required output fields.

## Approach

Extend the existing legacy `MCTS` class with the same opt-in trace lifecycle used by V5.5, while reconstructing decision snapshots from the completed rollout path so the search algorithm itself is not changed. A small helper in `chartqa_mcts.py` maps the config switch and tree path to the two trace filenames.

Alternatives rejected: copying V5.5's VPW search class would change MCTSv8-A search semantics; saving only final answers would not match the confirmed full V5.5 trace requirement.
