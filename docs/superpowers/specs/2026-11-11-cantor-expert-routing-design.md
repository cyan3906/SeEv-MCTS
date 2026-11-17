# Cantor Capability Expert Routing Design

## Intent

Replace the legacy four-role Cantor prompt pipeline with a capability-based workflow that covers MathVision, MathVista, CharXiv, and MATH-500 without routing by dataset name.

## Goals

- Define exactly eight experts: visual text, diagram, chart, geometry, algebra/function, discrete mathematics, visual pattern, and verifier.
- Let a planner select only the problem-solving experts needed from the question and optional image.
- Aggregate structured expert evidence into a draft, verify the draft, and always perform one final fusion pass.
- Support both multimodal Qwen models and text-only MATH-500 models through the existing model adapter.
- Return the final answer in the existing `{"response": ...}` contract while retaining a diagnostic `cantor_trace`.

## Non-goals

- No tree search, scoring, beam search, or BFS.
- No routing from dataset names.
- No new model training or external tools.
- No concurrent model execution in the first version; compatibility with all current adapters takes priority.

## Architecture

`cantor_forward` performs five stages: plan, selected expert execution, draft synthesis, verifier check, and final fusion. The verifier is the eighth expert and always runs after synthesis; the planner selects from the other seven. All model-facing outputs are JSON prompts parsed with tolerant fenced/prose JSON extraction, and malformed plans fall back to a modality-appropriate expert set rather than aborting evaluation.

## Integration

- Replace `prompt_methods/cantor/cantor.py` with the orchestrator and parsing/message helpers.
- Add `prompt_methods/cantor/prompts.py` for the expert catalog and stage prompts.
- Enable the existing `cantor_forward` import in `mllms/base_models.py`; retain its current three-argument dispatch contract.
- Add behavior tests in `tests/test_cantor.py`.

## Approaches Considered

- Dataset-specific experts: smallest implementation, rejected because it overfits benchmark identity and duplicates capabilities.
- Capability experts: selected because it shares perception and mathematical skills across all four benchmarks.
- Highly granular domain experts: rejected for the first version because routing errors and call cost grow quickly.

## Failure Handling

- Unknown or duplicate expert names are removed.
- The verifier cannot be selected as an execution-stage expert.
- A malformed/empty plan uses visual specialists plus math solvers when an image exists, and math solvers only for text-only input.
- Malformed synthesis/check responses preserve raw text where possible and are passed into final fusion instead of crashing.

