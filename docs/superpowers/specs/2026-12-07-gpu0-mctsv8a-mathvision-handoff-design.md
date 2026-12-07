# GPU0 MCTSv8-A MathVision Queue Handoff Design

## Intent

Insert a full MCTSv8-A MathVision rollout-6 experiment immediately before the existing final V5.5 MathVista task on GPU 0, without interrupting the currently running V5.5 MathVision process.

## Confirmed Queue

1. Let the current V5.5 MathVision child process finish unchanged.
2. Run MCTSv8-A MathVision with Qwen2.5-VL-7B and rollout 6.
3. Run the existing V5.5 MathVista task last.

## Runtime Handoff

The old scheduler stores its pending MathVista task in memory, so code edits cannot reorder it. After the replacement queue is tested, terminate only the old scheduler parent. Its inference child uses a separate session and must remain alive. Start a new GPU0 scheduler containing the two pending tasks; it waits for the current child to release GPU0 before launching them in order.

## Outputs and Safety

- MCTSv8-A MathVision: `newoutput/mctsv8_a_qwen25vl_rollout6/mathvision`
- V5.5 MathVista: `newoutput/mctsv8_vpw_v5_5_qwen25vl_rollout6/mathvista`
- Both pending tasks require empty output directories.
- Do not stop PID 2796912 or otherwise alter its current output.
- Preserve the dirty checkout; do not commit or push.
