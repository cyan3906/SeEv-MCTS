# Math500 GPU 1 VPW and Baseline Queue Design

## Intent

Run the remaining Math500 experiments on GPU 1 in a fixed order: the full
`mctsv8_vpw` run first, then the full `mctsv8` baseline.  Both use the existing
Qwen2.5-7B-Instruct and Math500 configs, eight rollouts, and distinct output
directories below `/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput`.

The already completed one-problem VPW smoke is not rerun or moved.

## Design

- Generalize the scheduler's target GPU from a module constant to a CLI option,
  retaining GPU 0 as the backward-compatible default.
- Add an `mctsv8` Math500 baseline task with
  `prompt_method.mcts_rollouts=8`.
- Add one combined task set ordered `[math500_vpw, math500_mctsv8_baseline]`.
- Launch that combined task set with `--gpu-index 1`.
- Preserve existing task sets and running jobs.

## Non-goals

- No VPW, MCTSv8, model, dataset, or answer-evaluation changes.
- No rerun of the successful smoke result.
- No changes outside the scheduler, its tests, and design/plan records.
