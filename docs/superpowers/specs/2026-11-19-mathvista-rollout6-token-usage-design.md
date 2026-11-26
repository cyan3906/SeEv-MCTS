# MathVista Rollout-6 Token Usage Design

## Intent

Run a fair full-MathVista comparison between MCTSv8 baseline and MCTSv8 VPW
at rollout 6 while recording the exact output-token cost of every internal
vLLM generation used to produce each answer.

## Approved requirements

- Use all 1000 MathVista `testmini.json` records and `qwen25vl_7b` for both jobs.
- Run baseline `mctsv8` before VPW `mctsv8_vpw`, both with six rollouts.
- Write to `newoutput/baseline_rollout6/mathvista` and
  `newoutput/mctsv8_vpw_rollout6/mathvista` with non-empty-directory protection.
- Count vLLM-native output token IDs for every retained and discarded response,
  batched diverse candidate, and reward/verification sequence.
- Persist per-record totals, calls, sequence counts, and breakdowns for
  `response`, `response_batch`, and `reward_batch` in `generation.json`.
- Reset accounting at the start of each record and preserve partial usage on a
  failed record.
- Do not count prompt/input tokens in this change.
- Use physical GPU 1 with the existing 1024 MiB / 10% idle gate.
- Do not run a second competing scheduler. Start this independent task set only
  after the active GSM8K-Hard GPU1 scheduler exits.

## Approach

Instrument the three Qwen2.5-VL vLLM call paths used by baseline and VPW,
accumulating exact `candidate.token_ids` in a model-local counter. The MathVista
generator resets and snapshots that counter around each record. Add a protected
two-task scheduler factory and a dependency handoff that launches it only after
the current GPU1 queue has finished.

## Alternatives considered

- Re-tokenizing decoded text was rejected because it can differ from actual
  generation and misses discarded/internal sequences.
- Global vLLM metrics were rejected because they cannot be attributed reliably
  to individual records or resumed runs.

## Non-goals

- Do not change prompting, search, reward, answer selection, or model settings.
- Do not retrofit token usage into historical outputs.
- Do not count prompt tokens or translate tokens into monetary cost.
