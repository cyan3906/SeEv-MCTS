"""Direct (single-shot) model accuracy on AIME. No MCTS, no tools.

Usage:
    python scripts/eval_aime_direct.py [--data PATH] [--out DIR] [--limit N]
        [--samples K] [--max-tokens T] [--workers W] [--model-prefix PREFIX]

Reads {PREFIX}_API_KEY / {PREFIX}_API_URL / {PREFIX}_MODEL from the project's .env.
Standard library only. Never prints the key.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPT = (
    "Solve the following AIME problem. The answer is an integer from 0 to 999.\n"
    "Reason step by step, then give the final answer as \\boxed{{N}}.\n\n"
    "Problem:\n{problem}"
)

COT_SYSTEM = "You are an expert competition mathematician who solves problems with careful, explicit reasoning."
COT_PROMPT = (
    "Solve the following AIME problem. The answer is an integer from 0 to 999.\n\n"
    "Let's think step by step. Write your chain of thought in these stages:\n"
    "1. Understand: restate what is given and what is asked, with all quantities and constraints.\n"
    "2. Plan: name the key idea or method (e.g. casework, symmetry, modular arithmetic, "
    "generating functions, coordinates, invariants).\n"
    "3. Derive: carry out the plan in numbered steps. Show each intermediate result and check "
    "arithmetic as you go.\n"
    "4. Verify: sanity-check the result (small cases, substitution back into the conditions, "
    "or an independent second method). If the check fails, find the error and redo the step.\n"
    "5. Answer: if the problem asks for a combination such as m+n, compute it explicitly.\n\n"
    "End with exactly one line: Therefore, the final answer is $\\boxed{{N}}$ where N is an integer.\n\n"
    "Problem:\n{problem}"
)


def load_env():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def last_boxed(text):
    """Content of the last \\boxed{...}, with balanced braces. None if absent."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i]
    return None


def to_int(s):
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}|\\[,!; ]|[$\s,]", "", s)
    m = re.fullmatch(r"-?\d+(\.0+)?", s)
    return int(float(s)) if m else None


def call(url, key, body, timeout, retries=6):
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                payload = json.loads(r.read())
            msg = payload["choices"][0]["message"]
            return {
                "text": msg.get("content") or "",
                "usage": payload.get("usage") or {},
                "finish": payload["choices"][0].get("finish_reason"),
                "error": None,
            }
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
            if e.code in (400, 401, 403, 404, 422):
                break
            time.sleep(min(2 ** (attempt + 1), 30) if e.code == 429 else min(2 ** attempt, 8))
        except Exception as e:  # network, timeout, bad JSON
            err = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 8))
    return {"text": "", "usage": {}, "finish": None, "error": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/AIME2026/aime2026.jsonl"))
    ap.add_argument("--mode", choices=["direct", "cot"], default="direct")
    ap.add_argument("--model-prefix", default="DEEPSEEK", help="Env var prefix: DEEPSEEK, QWEN30B, etc.")
    ap.add_argument("--out", default=None, help="default: newoutputs/aime2026_<model>_<mode>")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=900)
    args = ap.parse_args()

    load_env()
    prefix = args.model_prefix
    key, url, model = (os.environ.get(f"{prefix}_{k}") for k in ("API_KEY", "API_URL", "MODEL"))
    if not (key and url and model):
        sys.exit(f"{prefix}_API_KEY / {prefix}_API_URL / {prefix}_MODEL missing in .env")

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    # Default output: extract model base name for cleaner paths
    if args.out:
        out = Path(args.out)
    else:
        model_short = model.replace("xop", "").replace("deepseek", "deepseek").replace("qwen", "qwen")
        out = Path(ROOT / f"newoutputs/aime2026_{model_short}_{args.mode}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"model={model} problems={len(rows)} samples={args.samples} max_tokens={args.max_tokens}", flush=True)

    jobs = [(r, s) for r in rows for s in range(args.samples)]

    def run(job):
        r, s = job
        if args.mode == "cot":
            messages = [
                {"role": "system", "content": COT_SYSTEM},
                {"role": "user", "content": COT_PROMPT.format(problem=r["problem"])},
            ]
        else:
            messages = [{"role": "user", "content": PROMPT.format(problem=r["problem"])}]
        body = {
            "model": model,
            "messages": messages,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        }
        res = call(url, key, body, args.timeout)
        pred = to_int(last_boxed(res["text"]))
        gold = int(r["answer"])
        rec = {
            "id": r.get("id"), "sample": s, "gold": gold, "pred": pred,
            "correct": pred == gold, "finish_reason": res["finish"],
            "completion_tokens": res["usage"].get("completion_tokens"),
            "error": res["error"], "response": res["text"],
        }
        print(f"id={rec['id']:>2} s={s} gold={gold} pred={pred} {'OK' if rec['correct'] else 'X'}"
              f" finish={rec['finish_reason']} err={bool(rec['error'])}", flush=True)
        return rec

    with ThreadPoolExecutor(args.workers) as pool:
        recs = list(pool.map(run, jobs))

    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n = len(recs)
    correct = sum(r["correct"] for r in recs)
    by_id = {}
    for r in recs:
        by_id.setdefault(r["id"], []).append(r["correct"])
    summary = {
        "model": model, "mode": args.mode, "data": args.data, "problems": len(rows), "samples": args.samples,
        "temperature": args.temperature, "max_tokens": args.max_tokens,
        "correct": correct, "total": n, "accuracy": correct / n if n else None,
        "no_boxed_answer": sum(r["pred"] is None for r in recs),
        "api_errors": sum(bool(r["error"]) for r in recs),
        "truncated": sum(r["finish_reason"] == "length" for r in recs),
        "wrong_ids": sorted(i for i, v in by_id.items() if not all(v)),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
