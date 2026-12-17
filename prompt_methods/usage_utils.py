"""Token / request accounting shared by the prompt-only baselines (best_of_n, self_consistency).

The model wrappers (e.g. Qwen30B_Model, DeepSeek) keep cumulative counters and expose
``usage_snapshot()``. A span's cost is ``snapshot_after - snapshot_before``.

Caveat: the counters are per model object, so a delta is exact only while no other thread is
using the same model object. Running problems one after another (as the run_* scripts do) is fine;
if you ever run several problems concurrently on one model, the per-problem numbers will mix.
"""
from typing import Any, Dict, Optional

_FIELDS = ("requests", "failed", "retries", "prompt_tokens", "completion_tokens")


def take_snapshot(model) -> Optional[Dict[str, Any]]:
    """Cumulative counters of `model`, or None if the model does not track usage."""
    fn = getattr(model, "usage_snapshot", None)
    if not callable(fn):
        return None
    try:
        return fn()
    except Exception:
        return None


def usage_between(after: Optional[Dict[str, Any]], before: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Usage consumed between two snapshots. `available` is False if either snapshot is missing."""
    if after is None or before is None:
        return {
            "available": False,
            "requests": 0, "failed": 0, "retries": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        }
    out = {"available": True}
    for field in _FIELDS:
        out[field] = int(after.get(field, 0)) - int(before.get(field, 0))
    out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


def merge_usage(*parts: Dict[str, Any]) -> Dict[str, Any]:
    """Sum several usage dicts (e.g. generation + verification)."""
    out = {"available": all(p.get("available", False) for p in parts) if parts else False}
    for field in _FIELDS + ("total_tokens",):
        out[field] = sum(int(p.get(field, 0)) for p in parts)
    return out


def _flat_total(row: Dict[str, Any]) -> Dict[str, Any]:
    """Pull the overall usage dict out of a per-problem row (BoN nests it under 'total')."""
    tu = row.get("token_usage") or {}
    return tu.get("total", tu) if isinstance(tu, dict) else {}


def aggregate_usage(rows) -> Dict[str, Any]:
    """Experiment-level token summary from per-problem rows that carry a 'token_usage' field."""
    totals = [_flat_total(r) for r in rows if r.get("token_usage")]
    n = len(rows)
    out = {
        "prompt_tokens": sum(int(t.get("prompt_tokens", 0)) for t in totals),
        "completion_tokens": sum(int(t.get("completion_tokens", 0)) for t in totals),
        "requests": sum(int(t.get("requests", 0)) for t in totals),
        "failed_requests": sum(int(t.get("failed", 0)) for t in totals),
        "retries": sum(int(t.get("retries", 0)) for t in totals),
    }
    out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    out["avg_tokens_per_problem"] = out["total_tokens"] / n if n else 0
    out["problems_with_usage"] = len(totals)
    return out


def aggregate_diagnostics(rows) -> Dict[str, Any]:
    """Experiment-level pass@N / selection / failure summary from per-problem rows."""
    n = len(rows)
    with_gold = [r for r in rows if "pass_at_n" in r]
    reasons: Dict[str, int] = {}
    for r in rows:
        for k, v in (r.get("failure_reasons") or {}).items():
            reasons[k] = reasons.get(k, 0) + int(v)
    return {
        "pass_at_n": sum(1 for r in with_gold if r["pass_at_n"]) / len(with_gold) if with_gold else None,
        "selected_correct": sum(1 for r in with_gold if r.get("selected_correct")) / len(with_gold) if with_gold else None,
        "oracle_gap": (
            sum(1 for r in with_gold if r["pass_at_n"] and not r.get("selected_correct"))
        ) if with_gold else None,  # 有正确候选却没选中的题数 = 选择环节的损失
        "failure_reasons": reasons,
        "n_truncated_samples": sum(int(r.get("n_truncated_candidates") or r.get("n_truncated_paths") or 0) for r in rows),
        "problems": n,
    }


def usage_from_calls(usages) -> Optional[Dict[str, Any]]:
    """Sum per-call usage dicts (from the model's `meta`). None if any call lacks token info."""
    if not usages or any(u is None or u.get("prompt_tokens") is None for u in usages):
        return None
    out = {"available": True, "source": "per_call"}
    out["requests"] = len(usages)
    out["failed"] = sum(1 for u in usages if u.get("error"))
    out["retries"] = sum(max(0, int(u.get("attempts") or 1) - 1) for u in usages)
    out["prompt_tokens"] = sum(int(u["prompt_tokens"]) for u in usages)
    out["completion_tokens"] = sum(int(u["completion_tokens"] or 0) for u in usages)
    out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out
