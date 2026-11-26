# MCTSv8 VPW v3 Standard UCT Design

## Intent

Add an independent `mctsv8_vpw_v3` prompt method that keeps the current
`mctsv8_vpw` candidate generation, progressive-widening policy, reserve
activation, final voting, and audit behavior while replacing max-backup child
selection with standard mean-value UCT.

## Goals

- Use `Q(child) / N(child) + c * sqrt(log(N(parent)) / N(child))`.
- Accumulate rollout returns in `Q` and visit counts in `N`.
- Prioritize unvisited visible children.
- Keep node-local/original rewards immutable during backpropagation.
- Keep reserve activation based on `0.5 * original_score + 0.5 * Q/N > 0.8`.
- Register the new method without changing the behavior of `mctsv8_vpw`.

## Non-goals

- Do not change thresholds, widths, prompts, reward calls, rollout count, or final terminal voting.
- Do not modify existing VPW result files or launch new experiments.
- Do not refactor the legacy `mctsv8_vpw` implementation.

## Architecture

Create the importable package `prompt_methods/mctsv8_vpw_v3` (underscore is
required for Python imports). Reuse the existing VPW node, generation, policy,
and audit implementation. Add a v3 MCTS subclass that overrides only
backpropagation and UCT scoring, plus a v3 forward function that instantiates
that class. Add a Hydra config and an explicit model dispatch branch.

## Selected approach

Use a focused subclass and forward wrapper instead of copying the whole VPW
package. This makes all non-UCT behavior identical by construction while
leaving the original files untouched.

## Validation

Unit tests must prove mean backup, unvisited-child priority, immutable node
reward, unchanged reserve activation semantics, explicit v3 dispatch, v3
configuration loading, and continued passage of the existing VPW tests.
