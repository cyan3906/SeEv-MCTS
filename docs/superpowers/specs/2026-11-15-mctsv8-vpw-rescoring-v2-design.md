# MCTSv8 VPW Rescoring V2 Design

## Intent

Add an independent `mctsv8_vpw_rescoring_v2` prompt method that reduces score saturation and sibling ties without changing the existing `mctsv8_vpw_rescoring` implementation. V2 must compare candidates generated under the same parent, preserve auditable absolute dimension scores, and give relative preference most of the influence on the question-side node score.

## Goals

- Jointly evaluate all normal and reserve candidates produced by one node expansion.
- Collect ten scorer samples containing per-candidate judgments and a complete candidate ranking.
- Compute absolute question quality as the geometric mean of relevance, non-redundancy, and progress.
- Compute a normalized relative rank score where the best candidate is `1.0` and the worst is `0.0`.
- Set `final_score = 0.3 * absolute_score + 0.7 * relative_rank_score` and use it as `sub_question_reward`.
- Score terminal candidates normally; never force their three question dimensions or final question score to `1.0`.
- Preserve `sub_answer_reward` as the ten-sample mean of `answer_correctness`.
- Persist absolute, relative, final, component, and answer scores in nodes, checkpoints, and tree audits.
- Register an isolated Hydra method and model dispatch named exactly `mctsv8_vpw_rescoring_v2`.

## Non-goals

- Do not modify the behavior, files, config, checkpoints, or tests of `mctsv8_vpw_rescoring`.
- Do not change candidate generation, VPW stage policy, MCTS rollout count, voting, or answer extraction.
- Do not add Bayesian smoothing, depth penalties, random jitter, or score caps in V2.

## Scoring contract

One joint prompt contains the original question, complete reasoning history, and every sibling candidate with a stable zero-based `candidate_id`. Each of ten responses returns:

- one evaluation per candidate for `relevance`, `non_redundancy`, `progress`, and `answer_correctness` using `Yes` or `No`;
- one ranking that is a permutation of all candidate IDs from best to worst.

For candidate `i`, each component score is its Yes count divided by ten. The absolute score is:

```python
absolute_score = (
    relevance_reward
    * non_redundancy_reward
    * progress_reward
) ** (1 / 3)
```

For a valid ranking of `k > 1` candidates, rank position `r` is converted to:

```python
relative_rank_score = 1 - r / (k - 1)
```

The candidate's relative score is the mean over ten samples. A malformed or incomplete ranking contributes neutral `0.5` to every candidate; `k == 1` also uses `0.5`. A malformed or missing evaluation contributes `No` for the affected fields, preserving the fixed ten-sample denominator.

The final question-side score is:

```python
sub_question_reward = 0.3 * absolute_score + 0.7 * relative_rank_score
```

The MCTS node continues to use the existing combined search reward:

```python
search_reward = sqrt(sub_question_reward * sub_answer_reward)
```

## Structure

- `prompt_methods/mctsv8_vpw_rescoring_v2/prompts.py`: joint comparison prompt.
- `prompt_methods/mctsv8_vpw_rescoring_v2/generation.py`: prompt construction, defensive parsing, ranking normalization, and aggregation.
- `prompt_methods/mctsv8_vpw_rescoring_v2/chartqa_mcts.py`: V2 node, expansion integration, audit, checkpoint validation, and forward function.
- `configs/prompt_method/mctsv8_vpw_rescoring_v2.yaml`: isolated method configuration matching existing VPW search settings.
- `mllms/base_models.py`: exact import and dispatch before broad MCTSv8 fallback branches.

## Compatibility and validation

V2 checkpoints must use their own node class and reject legacy or V1 roots on resume. Tests must cover prompt completeness, valid and malformed joint JSON, geometric mean, rank normalization, neutral malformed-ranking behavior, terminal non-forcing, node persistence, tree audit fields, checkpoint compatibility, Hydra composition, exact dispatch, and unchanged V1/legacy VPW dispatch.

