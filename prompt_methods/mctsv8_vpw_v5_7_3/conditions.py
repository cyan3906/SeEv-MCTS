"""v5.7.3 problem conditions: a checked list of what the problem states and what it asks for.

The list (objects, givens, target, answer form) is prepared once per problem, in advance, and stored in
`geom_conditions_file`. It is looked up by the hash of the whitespace-normalized problem text, so the
search code never needs a problem id. Nothing is solved in the list.

`with_conditions` appends the list to the problem text. Every prompt that takes the problem text (candidate
generation including the terminal step, diverse candidates, reward scoring, Python solving) then carries it,
on every branch. The tree itself keeps the original problem text.
"""
import hashlib
import json
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent
_HEADER = ("CONDITIONS AND TARGET (a checked list of what the problem states and asks; use it as given, "
           "never contradict it, and do not assume anything beyond it):")
_table = {}


def _key(text):
    return hashlib.sha1(re.sub(r"\s+", " ", text or "").strip().encode("utf-8")).hexdigest()


def _entries(path):
    if path not in _table:
        full = Path(path) if Path(path).is_absolute() else _ROOT / path
        try:
            _table[path] = json.loads(full.read_text(encoding="utf-8")).get("entries", {})
        except (OSError, ValueError):
            print(f"[v5.7.3 conditions] cannot read {full}")
            _table[path] = {}
    return _table[path]


def conditions_for(cfg, root):
    """The condition list of this problem ('' if none). Cached on the problem's root node."""
    cached = getattr(root, "v573_conditions", None)
    if cached is not None:
        return cached
    text = ""
    pm = cfg.prompt_method
    if getattr(pm, "geom_conditions_enabled", False):
        entry = _entries(getattr(pm, "geom_conditions_file", "data/AIME2026/c_conditions.json")).get(_key(root.question))
        text = entry["conditions"] if entry else ""
    root.v573_conditions = text
    return text


def with_conditions(question, conditions):
    return f"{question}\n\n{_HEADER}\n{conditions}" if conditions else question
