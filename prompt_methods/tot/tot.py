"""Value-guided beam-search Tree of Thoughts for multimodal QA."""

from dataclasses import dataclass

from .utils_call import (
    evaluate_final_answers,
    evaluate_reasoning_paths,
    extract_explicit_answer,
    generate_final_candidates,
    generate_thought_candidates,
)


@dataclass(frozen=True)
class Thought:
    sub_question: str
    temporary_answer: str

    def as_pair(self):
        return self.sub_question, self.temporary_answer

    def to_dict(self):
        return {
            "sub_question": self.sub_question,
            "temporary_answer": self.temporary_answer,
        }


@dataclass(frozen=True)
class SearchState:
    thoughts: tuple = ()
    score: float = 0.0

    @property
    def depth(self):
        return len(self.thoughts)

    def history(self):
        return [thought.as_pair() for thought in self.thoughts]

    def extend(self, candidate):
        return SearchState(
            thoughts=self.thoughts + (Thought(*candidate),),
            score=0.0,
        )

    def with_score(self, score):
        return SearchState(thoughts=self.thoughts, score=float(score))

    def to_dict(self):
        return {
            "depth": self.depth,
            "score": self.score,
            "thoughts": [thought.to_dict() for thought in self.thoughts],
        }


def validate_search_config(cfg):
    for field in (
        "tree_width",
        "beam_width",
        "max_depth",
        "value_samples",
        "final_answer_count",
    ):
        value = getattr(cfg.prompt_method, field, None)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{field} must be positive")


def _candidate_key(candidate):
    return tuple(" ".join(part.split()).casefold() for part in candidate)


def _expand_beam(beam, candidates_by_parent):
    expanded = []
    seen = set()
    for parent, candidates in zip(beam, candidates_by_parent):
        for candidate in candidates:
            key = _candidate_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            expanded.append(parent.extend(candidate))
    return expanded


def _select_top_states(states, beam_width):
    return sorted(states, key=lambda state: state.score, reverse=True)[:beam_width]


def tot_forward(cfg, question, image_url, model):
    validate_search_config(cfg)

    beam = [SearchState()]
    layers = []
    stopped_early = False

    for depth in range(1, cfg.prompt_method.max_depth + 1):
        candidates_by_parent = generate_thought_candidates(
            cfg,
            image_url,
            model,
            question,
            [state.history() for state in beam],
        )
        expanded = _expand_beam(beam, candidates_by_parent)

        if not expanded:
            stopped_early = True
            layers.append(
                {
                    "depth": depth,
                    "generated_count": 0,
                    "selected": [state.to_dict() for state in beam],
                }
            )
            break

        scores = evaluate_reasoning_paths(
            cfg,
            image_url,
            model,
            question,
            [state.history() for state in expanded],
        )
        if len(scores) != len(expanded):
            raise ValueError("ToT value count does not match expanded state count")

        scored_states = [
            state.with_score(score) for state, score in zip(expanded, scores)
        ]
        beam = _select_top_states(scored_states, cfg.prompt_method.beam_width)
        layers.append(
            {
                "depth": depth,
                "generated_count": len(expanded),
                "selected": [state.to_dict() for state in beam],
            }
        )

    final_groups = generate_final_candidates(
        cfg,
        image_url,
        model,
        question,
        [state.history() for state in beam],
    )
    valid_candidates = []
    solutions = []
    for parent_index, (state, group) in enumerate(zip(beam, final_groups)):
        for raw_response in group:
            answer = extract_explicit_answer(raw_response)
            if answer is None:
                continue
            valid_candidates.append(
                {
                    "parent_index": parent_index,
                    "raw_response": raw_response,
                    "answer": answer,
                }
            )
            solutions.append((state.history(), raw_response))

    trace = {
        "search_strategy": "beam",
        "tree_width": cfg.prompt_method.tree_width,
        "beam_width": cfg.prompt_method.beam_width,
        "max_depth": cfg.prompt_method.max_depth,
        "stopped_early": stopped_early,
        "layers": layers,
        "final_candidates": [],
        "selected_final_index": None,
    }

    if not valid_candidates:
        return {
            "response": "",
            "raw_response": None,
            "answer_extract_status": "parse_failed",
            "tot_trace": trace,
        }

    final_scores = evaluate_final_answers(
        cfg,
        image_url,
        model,
        question,
        solutions,
    )
    if len(final_scores) != len(valid_candidates):
        raise ValueError("ToT final value count does not match candidate count")

    for candidate, score in zip(valid_candidates, final_scores):
        candidate["score"] = float(score)
    selected_index = max(
        range(len(valid_candidates)),
        key=lambda index: valid_candidates[index]["score"],
    )
    selected = valid_candidates[selected_index]
    trace["final_candidates"] = valid_candidates
    trace["selected_final_index"] = selected_index

    return {
        "response": selected["answer"],
        "raw_response": selected["raw_response"],
        "answer_extract_status": "ok",
        "tot_trace": trace,
    }
