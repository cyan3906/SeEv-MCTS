# Beam-search ToT Design

## Intent

Replace VReST's existing exhaustive sub-question tree with a bounded Tree of Thoughts search suitable for multimodal QA. Each thought is one `sub-question + temporary answer` pair, so a state is the original problem plus the ordered pairs accumulated so far.

## Goals

- Generate multiple candidate thoughts at each reasoning depth.
- Score every resulting partial reasoning path with the same underlying model.
- Keep only the highest-valued `beam_width` states at each depth.
- Stop reasoning after `max_depth` steps, then generate and score explicit final answers separately.
- Support the Qwen2-VL, Qwen2.5-VL, and Qwen3-VL message formats already used by VReST.
- Return the existing `{"response": ...}` contract and expose a serializable search trace for diagnosis.

## Non-goals

- Reproduce one paper benchmark prompt verbatim.
- Add MCTS, learned value models, or external verification.
- Change VReST's top-level prompt-method dispatcher.

## Search

At each depth, candidate generation is batched over the current beam. Each parent requests `tree_width` outputs in a strict two-line format. Malformed and duplicate candidates are discarded. Candidate paths are then evaluated in one batched call; the evaluator emits a numeric score in `[0, 10]`. Stable descending selection retains `beam_width` states, using generation order to break equal scores.

After `max_depth`, each surviving state generates `final_answer_count` final-answer candidates containing an explicit `The answer is ...` marker. A second value pass scores complete solutions, and the highest-scoring valid answer is returned. If a layer has no valid generated thoughts, the previous beam proceeds directly to finalization. If no final candidate contains a valid explicit answer, ToT returns an empty response with parse status in the trace rather than inventing an answer.

## Configuration

The initial defaults are `tree_width: 3`, `beam_width: 2`, `max_depth: 4`, `value_samples: 1`, and `final_answer_count: 3`. Configuration must reject non-positive widths, depths, and sample counts before making model calls.

## Approaches considered

- Repair exhaustive BFS: smallest change, but retains exponential cost and has no value-guided search.
- Beam-search ToT: selected because it matches the paper's bounded BFS skeleton while fitting VReST's local multimodal inference interface.
- Plan-first ToT: cheaper, but cannot reconsider intermediate decomposition choices as effectively.

## Constraints

- Preserve unrelated changes in the remote checkout.
- Do not change the `tot_forward(cfg, question, image_url, model)` signature.
- Use batched model methods when multiple prompts are ready in the same search phase.
- Tests use deterministic fake models and exercise observable search behavior without loading a real model.
