# Unpruned Baseline Recovery Design

## Intent

Recover the affected baseline comparisons by running the repository's original,
unpruned MCTS method (`mctsv8_a`) on GPU 1 without deleting or overwriting the
existing pruned `mctsv8` results.

## Approved scope

- Skip AIME2025.
- Queue exactly five tasks in this order: MathVista rollout 6, GSM8K-Hard
  rollout 8, MathVision rollout 8, MATH500 rollout 8, CharXiv rollout 8.
- Use `mctsv8_a` for every task; its recorded configuration must have
  `prune_low_reward_nodes: false`.
- Preserve each affected experiment's model and dataset/input selection.
- Run on physical GPU 1 with the existing 1024 MiB / 10% idle gate.
- Do not interrupt or compete with the active MathVista VPW scheduler. Launch
  the recovery queue only after that scheduler exits.

## Output layout

- `newoutput/baseline_unpruned_rollout6/mathvista`
- `newoutput/baseline_unpruned_rollout8/GSM8KHARD_seed42_n300`
- `newoutput/baseline_unpruned_rollout8/mathvision`
- `newoutput/baseline_unpruned_rollout8/math500`
- `newoutput/baseline_unpruned_rollout8/charxiv`

Every task must refuse a non-empty output directory. Existing pruned baseline
and VPW outputs remain untouched and can be retained as separate ablations.

## Operational approach

Add one dedicated scheduler task-set factory and CLI choice. Start a lightweight
handoff process that waits for the currently active MathVista rollout-6
scheduler PID, verifies no other GPU1 queue is active, rechecks all five output
directories, and then launches the new task set in a detached session with a
dedicated scheduler log and PID file.

## Non-goals

- Do not change MCTS, pruning, prompting, reward, token accounting, or model
  code.
- Do not rerun AIME2025 or any VPW job.
- Do not overwrite or relabel existing output directories.
