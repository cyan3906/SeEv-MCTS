"""Response parsing / diagnostics shared by best_of_n and self_consistency.

Nothing in here looks at the gold answer except `answers_match`, which is only used for
post-hoc metrics (pass@N, selected_correct); it never influences which answer is selected.
"""
import json
import re
from typing import Any, Dict, List, Optional, Tuple

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
# a backslash that does not start a valid JSON escape (LaTeX like \( \, \sqrt breaks json.loads)
_BAD_ESCAPE = re.compile(r'\\(?!["\\/bfnrtu])')
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_FINAL = re.compile(r"final answer is[:：\s]*\$?([^\s$.,;]+)", re.IGNORECASE)
_ANSWER_FIELD = re.compile(r'"answer"\s*:\s*"?([^",}\n]+)')


def unpack_response(response: Any) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """-> (text, metas). Handles {"response": [...], "meta": [...]}, {"content": ...} and plain str."""
    text, metas = None, []
    if isinstance(response, dict):
        metas = response.get("meta") or []
        if "response" in response:
            resp = response["response"]
            if isinstance(resp, list) and resp:
                text = resp[0]
            elif isinstance(resp, str):
                text = resp
        elif "content" in response:
            text = response["content"]
    elif isinstance(response, str):
        text = response
    return text, metas


def call_info(metas: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-call diagnostics from the model's meta (None-valued if the model does not provide it)."""
    m = (metas[0] if metas else None) or {}
    finish = m.get("finish_reason")
    return {
        "prompt_tokens": m.get("prompt_tokens"),
        "completion_tokens": m.get("completion_tokens"),
        "finish_reason": finish,
        "truncated": finish == "length",   # hit max_tokens -> answer is probably cut off
        "attempts": m.get("attempts"),
        "latency_seconds": m.get("latency_seconds"),
        "error": m.get("error"),
    }


def parse_json_object(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Best-effort JSON extraction. -> (dict | None, mode).

    mode: "json" (plain), "json_fenced", "json_embedded", "json_sanitized", "regex_field", "failed".
    Handles ```json fences, text before/after the object (e.g. the 'The final answer is N.' line the
    model wrapper appends) and invalid LaTeX backslashes.
    """
    if not text:
        return None, "failed"
    candidates = [("json", text.strip())]
    fenced = _FENCE.search(text)
    if fenced:
        candidates.append(("json_fenced", fenced.group(1).strip()))
    lo, hi = text.find("{"), text.rfind("}")
    if 0 <= lo < hi:
        candidates.append(("json_embedded", text[lo:hi + 1]))
    for mode, cand in candidates:
        for sanitize in (False, True):
            body = _BAD_ESCAPE.sub(r"\\\\", cand) if sanitize else cand
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if isinstance(obj, dict):
                return obj, ("json_sanitized" if sanitize else mode)
    m = _ANSWER_FIELD.search(text)
    if m:
        return {"answer": m.group(1).strip()}, "regex_field"
    return None, "failed"


def extract_final_answer(text: str) -> str:
    """Answer from free text: \\boxed{} > 'final answer is N' > last integer. '' if nothing found."""
    if not text:
        return ""
    for pat in (_BOXED, _FINAL):
        found = pat.findall(text)
        if found:
            return found[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else ""


def classify_failure(text: Optional[str], answer: str, info: Dict[str, Any]) -> Optional[str]:
    """Why a sample produced no usable answer (None = usable)."""
    if answer:
        return None
    if text is None or text == "":
        return "request_failed" if info.get("error") else "empty_response"
    return "truncated_no_answer" if info.get("truncated") else "no_answer_extracted"


def _to_number(x: Any):
    s = str(x).strip().replace(",", "")
    try:
        f = float(s)
        return int(f) if f == int(f) else f
    except Exception:
        return None


def answers_match(pred: Any, gold: Any) -> bool:
    """Numeric-aware equality for post-hoc metrics."""
    if pred is None or gold is None or str(pred).strip() == "":
        return False
    p = _to_number(pred)
    if p is None:
        p = _to_number(extract_final_answer(str(pred)))
    g = _to_number(gold)
    if p is not None and g is not None:
        return p == g
    return str(pred).strip().lower() == str(gold).strip().lower()


def gold_metrics(answers: List[str], selected: Any, gold: Any) -> Dict[str, Any]:
    """pass@N etc. Separates 'generation limit' (no candidate right) from 'selection limit'."""
    if gold is None:
        return {}
    flags = [answers_match(a, gold) for a in answers]
    return {
        "gold_answer": gold,
        "candidate_correct_flags": flags,
        "n_correct_candidates": sum(flags),
        "pass_at_n": any(flags),
        "selected_correct": answers_match(selected, gold),
    }
