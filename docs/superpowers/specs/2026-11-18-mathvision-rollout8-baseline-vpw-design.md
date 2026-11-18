# MathVision Rollout-8 Baseline and VPW Design

## Intent

Add a fair MathVision comparison to the GPU1 scheduler: the same full 304-item
dataset and Qwen2.5-VL-7B model, with MCTSv8 baseline followed by MCTSv8 VPW,
both using eight rollouts.

## Approved requirements

- Run on physical GPU 1 through the existing idle-gated scheduler.
- Use `data_config="mathvision"` and `llm_config="qwen25vl_7b"` for both jobs.
- Run baseline first with `prompt_method="mctsv8"`, then VPW with
  `prompt_method="mctsv8_vpw"`.
- Set `prompt_method.mcts_rollouts=8` explicitly for both jobs.
- Write to `newoutput/baseline_rollout8/mathvision` and
  `newoutput/mctsv8_vpw_rollout8/mathvision`.
- Refuse to launch into either output directory when it is non-empty.
- Preserve the scheduler's 1024 MiB memory and 10% utilization idle gates.

## Approach

Add one isolated two-task factory and one CLI task-set entry, following the
existing CharXiv and AIME queue patterns. This keeps the experiments comparable
without changing generic queue behavior or historical outputs.

## Non-goals

- Do not change model, dataset, prompting, MCTS, VPW, or scheduler algorithms.
- Do not reuse or overwrite existing MathVision output directories.
- Do not modify unrelated dirty runtime files.
