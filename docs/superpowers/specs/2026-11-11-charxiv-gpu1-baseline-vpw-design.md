# CharXiv GPU 1 Baseline and VPW Design

## Intent

Add one scheduler task set that runs two full CharXiv reasoning-validation experiments sequentially on physical GPU 1: `mctsv8` baseline first, then `mctsv8_vpw`.

## Fixed configuration

- Dataset: `data=charxiv`, resolving to `data/CharXiv/data/reasoning_val.json`.
- Model: `llm=qwen25vl_7b` for both tasks.
- Rollouts: `prompt_method.mcts_rollouts=8` for both tasks.
- Baseline output: `/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput/baseline/charxiv`.
- VPW output: `/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput/mctsv8_vpw/charxiv`.
- Execution order: baseline, then VPW, using the existing single-GPU queue and `--gpu-index 1`.

## Non-goals and safety

Do not alter scoring logic, model configuration, dataset files, scheduler behavior, or existing task sets. Do not overwrite a non-empty target output directory. If GPU 1 is busy, the scheduler waits for it to satisfy its existing idle thresholds.

## Approach

Use one combined task-set builder because it preserves deterministic ordering and lets the existing scheduler perform GPU-idle waiting. Separate scheduler processes were rejected because they could race for GPU 1 and reverse the intended order.
