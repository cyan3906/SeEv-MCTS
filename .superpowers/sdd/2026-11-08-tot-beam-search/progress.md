# SDD ledger — plan: docs/superpowers/plans/2026-11-08-tot-beam-search.md

Setup: Ruling: work in the user-specified remote checkout `/home/jncsnlp4/SSD2/ZJJ/VReST` on `dev` instead of creating another worktree — the user explicitly requested this path and the only pre-existing modification is generated `mllms/cache_hit_ratio.txt` — cost if wrong: ToT edits share the checkout, mitigated by source hashes, targeted uploads, and no reset/checkout/commit.

Baseline: Ruling: use `/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -m pytest tests -q --tb=short` as the maintained-suite regression gate — repository-wide discovery includes legacy executable experiments that fail before this change (GPU allocation: `code/KV/people_hash_test.py`, `test_vqa.py`, `tools/vllm_test.py`; missing artifacts: `number_test.py`, `test_zjj.py`; syntax errors: `prompt_methods/ours{1,2,3}/ost_test.py`) — cost if wrong: legacy/root scripts are not regression-covered by this change.

Pre-flight: Task 1 produces message/parsing/batch helpers consumed by Task 2; names and return shapes match.

Pre-flight: Task 2 preserves `tot_forward(cfg, question, image_url, model)` and `response`, which Task 3's dispatcher consumes; no interface conflict.

Task 1: Ruling: keep legacy ToT helpers temporarily while adding the new beam-search boundary helpers — this keeps the existing `tot.py` importable until Task 2 replaces it — cost if wrong: dead compatibility code remains for one task and is removed during the search rewrite.

Task 1: complete (no commit in user-specified remote checkout; RED import failure for missing `build_messages`; GREEN `pytest tests/test_tot.py -q --tb=short` -> 12 passed; maintained regression `pytest tests -q --tb=short` -> 112 passed).

Task 2: Ruling: deduplicate the same normalized `sub-question + temporary answer` globally within each layer, even when proposed under different parents — this follows the approved requirement that duplicate thoughts not consume beam slots — cost if wrong: a repeated thought reached through a different history is treated as redundant and only its first path is evaluated.

Task 2: complete (no commit in user-specified remote checkout; RED import failure for missing `SearchState`; GREEN `pytest tests/test_tot.py -q --tb=short` -> 20 passed; maintained regression `pytest tests -q --tb=short` -> 120 passed).

Task 3: Ruling: integration tests characterize the already-present `Model.get_response` ToT branch rather than forcing a production dispatcher edit — the signature and return contract already match — cost if wrong: a future dispatcher refactor must keep this new test green instead of relying on a redundant source change.

Task 3: complete (no commit in user-specified remote checkout; focused `pytest tests/test_tot.py tests/test_mctsv8_qwen25vl.py -q --tb=short` -> 29 passed; maintained regression `pytest tests -q --tb=short` -> 122 passed; `py_compile` and `git diff --check` exit 0).

Final review: self-review (subagent dispatch not authorized by current session rules); no Critical, Important, or Minor findings in the ToT diff.

Final: Ruling: do not run a real Qwen/vLLM ToT smoke generation while the device has only 1.63/23.64 GiB free and unrelated GPU processes are active — deterministic fake-model search tests plus the existing wrapper tests verify orchestration without interrupting active workloads — cost if wrong: live prompt adherence and answer quality remain unmeasured until a GPU is available.
