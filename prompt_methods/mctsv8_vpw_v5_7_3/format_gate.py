"""v5.7.3 first-layer sub-answer filter: format and simplification, applied before the reward is used.

It does not judge correctness. It rejects answers whose written form cannot be right:
  * the final value is not simplified (sympy decides, in format_gate_worker.py, never the model);
  * the value is not a real number or plain expression where one is expected (complex, `m + n`, a
    sentence, "None", "not determined");
  * on the terminal step, the value is not an integer inside the answer range (AIME: 0..999).

A candidate that fails keeps its place in the tree but its sub-answer reward is capped at
`format_gate_penalty_score` (default 0.1). The gate fails open: if the worker crashes or times out,
nothing is penalized.
"""
import json
import os
import re
import subprocess
import sys

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "format_gate_worker.py")
_ANSWER_IS = re.compile(r"the answer is\s*[:：]?\s*(.+?)\s*$", re.I | re.S)
_TAG = re.compile(r"\s*\[Type\s*[ABC]\]\s*$", re.I)
_NON_ANSWER = re.compile(r"^(not\b|cannot\b|can't\b|unable\b|undetermined\b|unknown\b|none\b|n/?a\b|no\b)", re.I)
_NAME_EQ = re.compile(r"^[A-Za-z_][A-Za-z_0-9 ]*=(?!=)\s*")


def _pm(cfg, name, default):
    return getattr(cfg.prompt_method, name, default)


def extract_value(answer):
    """The value a sub-answer states: the text after the last 'The answer is', without trailing
    period or [Type X] tag and without a leading 'name =' ."""
    text = _TAG.sub("", str(answer or "")).strip()
    matches = list(_ANSWER_IS.finditer(text))
    if matches:
        value = text[matches[-1].start(1):]
        # "The answer is X. The answer is Y." leaves only the last statement; cut a trailing sentence.
        value = re.split(r"\.\s+[A-Z]", value, maxsplit=1)[0]
    elif len(text) <= 40:
        value = text
    else:
        return ""
    value = value.strip().rstrip(".。").strip()
    if ";" not in value and value.count("=") == 1:
        value = _NAME_EQ.sub("", value, count=1).strip()
    return value


def _analyze(values, timeout):
    """One sympy worker process for the whole batch. Returns a list of dicts, or None on failure."""
    if not values:
        return []
    try:
        proc = subprocess.run(
            [sys.executable, "-I", _WORKER], input=json.dumps(values), capture_output=True, text=True,
            timeout=timeout, encoding="utf-8", errors="replace",
        )
        results = json.loads(proc.stdout)
        return results if isinstance(results, list) and len(results) == len(values) else None
    except Exception:
        return None


def _verdict(info, value, terminal, lo, hi, need_integer):
    """List of failure reasons for one value (empty list = passes)."""
    if not value:
        return ["no value was stated"] if terminal else []
    if _NON_ANSWER.match(value):
        return ["the answer states no value"]
    kind = info.get("kind")
    if kind == "timeout":
        return []  # cannot decide: fail open
    if kind == "unparsed":
        # Prose is fine for an intermediate step; the final step must be a number.
        return ["the final answer is not a number"] if terminal else []
    reasons = []
    if info.get("reason"):
        reasons.append(info["reason"])
    if info.get("simplified") is False:
        reasons.append(f"not simplified (simplest form: {info.get('canonical')})")
    if kind == "number":
        if info.get("real") is False or (info.get("real") and info.get("number") is None):
            reasons.append("the value is not a finite real number")
        elif terminal and need_integer:
            number = info.get("number")
            if not info.get("integer"):
                reasons.append("the final answer must be an integer")
            elif number is not None and not (lo <= number <= hi):
                reasons.append(f"the final answer is outside {lo}..{hi}")
    elif terminal and need_integer:
        reasons.append("the final answer is an expression, not a number")
    return reasons


def apply_gate(cfg, sub_questions, candidates, rewards):
    """Caps `sub_answer_reward` of every candidate that fails the format check. Mutates `rewards`."""
    if not _pm(cfg, "format_gate_enabled", False) or not candidates:
        return rewards
    penalty = float(_pm(cfg, "format_gate_penalty_score", 0.1))
    lo, hi = (list(_pm(cfg, "format_gate_answer_range", [0, 999])) + [None, None])[:2]
    lo = 0 if lo is None else lo
    hi = 999 if hi is None else hi
    need_integer = bool(_pm(cfg, "format_gate_terminal_integer", True))
    last_step = len(sub_questions) + 1 >= int(_pm(cfg, "decompose_question_num", 8))

    values = [extract_value(c[1]) for c in candidates]
    infos = _analyze(values, 8.0 * max(len(values), 1) + 15)
    if infos is None:
        print("[v5.7.3 Format Gate] worker unavailable, gate skipped")
        return rewards
    for cand, reward, value, info in zip(candidates, rewards, values, infos):
        terminal = last_step or "now we can answer" in str(cand[0]).lower()
        reasons = _verdict(info, value, terminal, lo, hi, need_integer)
        gate = {"passed": not reasons, "value": value, "reasons": reasons, "terminal": terminal}
        reward["format_gate"] = gate
        if len(cand) >= 4 and isinstance(cand[3], dict):
            cand[3]["format_gate"] = gate
        if reasons:
            reward["sub_answer_reward_before_gate"] = reward["sub_answer_reward"]
            reward["sub_answer_reward"] = min(reward["sub_answer_reward"], penalty)
            # ascii-only: a redirected Windows stdout is gbk and a stray "²" in a value would raise
            line = f"[v5.7.3 Format Gate] rejected '{value[:60]}': {'; '.join(reasons)}"
            print(line.encode("ascii", "replace").decode("ascii"))
    return rewards
