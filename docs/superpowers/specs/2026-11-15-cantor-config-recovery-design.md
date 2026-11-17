# Cantor Configuration Recovery Design

## Intent

Restore the four queued Cantor experiments that exited before inference because the prompt-method configuration did not satisfy VReST's shared runtime contract.

## Goals

- Make a composed Cantor configuration safe for the existing inference and generation entry points.
- Add a regression test for every shared field consumed before Cantor dispatch.
- Prove startup with one real sample before restarting full experiments.
- Preserve the failed output directories and logs for diagnosis.

## Non-goals

- Do not change Cantor's planner, expert routing, verification, or fusion behavior.
- Do not make `inference.py` silently default malformed prompt-method configurations.
- Do not refactor configuration handling for unrelated methods.

## Constraints

- Work in `/home/jncsnlp4/SSD2/ZJJ/VReST` and preserve its unrelated dirty changes.
- Use the existing values established by working prompt methods: `is_rephrasing_question: false`, `data_id: -1`, and `attempt_num: 3`.
- Keep `is_kv_cache: true` for the vLLM adapter.
- Archive, rather than delete or overwrite, the failed Hydra output directories.

## Approaches

1. **Complete the Cantor configuration and test its runtime contract (selected).** Smallest change that fixes the source of the failure and prevents recurrence.
2. Add defaults in `inference.py`. Rejected because it hides malformed configurations and does not cover downstream required fields.
3. Introduce a schema for every prompt method. Deferred because it is a broader cross-method project.

## Verification

The regression test must fail on the current two-field configuration, then pass after the missing fields are added. The full relevant test file must pass. A one-record real Cantor invocation must progress beyond configuration setup and produce a generation artifact before the full queue is restarted.
