# V5.5 Qwen2.5-VL MathVision/MathVista Design

## Intent

Run the existing `mctsv8_vpw_v5_5` search method on full multimodal MathVision and MathVista with Qwen2.5-VL-7B, after proving the image path works on one sample from each dataset.

## Confirmed Design

- Use GPU 0 only; do not modify or interrupt the active GPU 1 scheduler.
- Use `qwen25vl_7b`, `mctsv8_vpw_v5_5`, and `prompt_method.mcts_rollouts=6` for every task.
- Smoke-test one MathVision item, then one MathVista item.
- Start the full MathVision (304 items) then MathVista (1000 items) queue only if both smoke tasks exit successfully and persist a valid response and tree checkpoint.
- Keep smoke and full outputs separate and refuse to overwrite non-empty output directories.

## Outputs

- Smoke: `newoutput/mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke/{mathvision,mathvista}`
- Full: `newoutput/mctsv8_vpw_v5_5_qwen25vl_rollout6/{mathvision,mathvista}`

## Approaches Considered

- **Selected:** smoke on GPU 0, then full jobs on GPU 0. This uses the idle device and validates multimodal compatibility before committing many GPU-hours.
- Queue full jobs on GPU 1 after a GPU 0 smoke. Rejected because GPU 1 is occupied and the user explicitly selected GPU 0 for the full run.
- Start full jobs directly. Rejected because a one-item smoke cheaply catches VL message, image-loading, and checkpoint failures.

## Non-goals

- Do not change V5.5 search semantics unless the smoke test demonstrates a concrete multimodal incompatibility.
- Do not merge MathVision and MathVista into one dataset.
- Do not commit or push the dirty live checkout.
