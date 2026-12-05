"""Direct (single-shot) model accuracy on MATH500. No MCTS, no tools.

Usage:
    python scripts/eval_math500_direct.py --mode qa [--data PATH] [--out DIR] [--limit N]
    python scripts/eval_math500_direct.py --mode cot [--data PATH] [--out DIR] [--limit N]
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
QA_PROMPT = (
    "Solve the following math problem step by step.\n"
    "Give your final answer in a \\boxed{{}} at the end.\n\n"
    "Problem:\n{problem}"
)

COT_SYSTEM = "You are an expert mathematician who solves problems with careful, explicit reasoning."
COT_PROMPT = (
    "Solve the following math problem using this structured approach:\n\n"
    "1. UNDERSTAND: Restate what the problem is asking in your own words.\n"
    "2. PLAN: Outline your solution strategy before diving into calculations.\n"
    "3. DERIVE: Work through the solution step by step, showing all work.\n"
    "4. VERIFY: Check whether your answer satisfies the problem constraints.\n"
    "5. ANSWER: State your final answer clearly in \\boxed{{}}.\n\n"
    "Problem:\n{problem}"
)


def load_env():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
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


def normalize_answer(s):
    """Normalize answer for comparison."""
    if s is None:
        return None
    # Remove LaTeX formatting
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\,", "", s)
    s = re.sub(r"\\ ", " ", s)
    # Remove whitespace and dollar signs
    s = s.replace("$", "").replace(" ", "").replace(",", "")
    return s.strip()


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
            time.sleep(min(2 ** (attempt + 1), 30))
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** (attempt + 1), 30))
    return {"text": "", "usage": {}, "finish": "error", "error": err}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "math500_level4.json"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--samples", type=int, default=1, help="samples per problem")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model-prefix", default="DEEPSEEK", help="e.g. DEEPSEEK, QWEN30B")
    parser.add_argument("--mode", required=True, choices=["qa", "cot"], help="qa=direct, cot=chain-of-thought")
    args = parser.parse_args()

    load_env()
    model = os.environ.get(f"{args.model_prefix}_MODEL")
    url = os.environ.get(f"{args.model_prefix}_API_URL")
    key = os.environ.get(f"{args.model_prefix}_API_KEY")
    if not all([model, url, key]):
        sys.exit(f"Missing {args.model_prefix}_MODEL / _API_URL / _API_KEY in .env")

    rows = json.load(open(args.data, encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]

    model_short = model.split("/")[-1].replace("-", "").replace("_", "").lower()
    out = Path(args.out or ROOT / f"newoutputs/math500_level4_{args.mode}_{model_short}")
    out.mkdir(parents=True, exist_ok=True)

    dataset_name = Path(args.data).stem  # e.g., "math500_level4"
    print(f"model={model} dataset={dataset_name} problems={len(rows)} mode={args.mode} samples={args.samples} max_tokens={args.max_tokens}", flush=True)

    jobs = [(r, s) for r in rows for s in range(args.samples)]

    def run(job):
        r, s = job
        if args.mode == "cot":
            messages = [
                {"role": "system", "content": COT_SYSTEM},
                {"role": "user", "content": COT_PROMPT.format(problem=r["problem"])},
            ]
        else:  # qa
            messages = [{"role": "user", "content": QA_PROMPT.format(problem=r["problem"])}]

        body = {
            "model": model,
            "messages": messages,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
        }
        res = call(url, key, body, args.timeout)
        pred_boxed = last_boxed(res["text"])
        gold = r["extra_info"]["answer"]

        # Normalize both for comparison
        pred_norm = normalize_answer(pred_boxed)
        gold_norm = normalize_answer(gold)
        correct = pred_norm == gold_norm if pred_norm and gold_norm else False

        return {
            "id": r["id"],
            "subject": r["extra_info"].get("subject"),
            "level": r["extra_info"].get("level"),
            "sample": s,
            "gold": gold,
            "pred": pred_boxed,
            "correct": correct,
            "response": res["text"],
            "usage": res["usage"],
            "finish": res["finish"],
            "error": res["error"],
        }

    results_path = out / "results.jsonl"
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, result in enumerate(ex.map(run, jobs), 1):
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            status = "OK" if result["correct"] else ("ERR" if result["error"] else "WRONG")
            print(f"[{i}/{len(jobs)}] {result['id']} sample={result['sample']} {status} pred={str(result['pred'])[:30]}", flush=True)

    # Summary
    results = [json.loads(l) for l in open(results_path, encoding="utf-8")]
    by_problem = {}
    for r in results:
        pid = r["id"]
        if pid not in by_problem:
            by_problem[pid] = []
        by_problem[pid].append(r)

    # Vote: majority answer per problem
    final_results = []
    for pid, samples in by_problem.items():
        from collections import Counter
        votes = Counter(normalize_answer(s["pred"]) for s in samples if s["pred"])
        majority_pred = votes.most_common(1)[0][0] if votes else None
        gold_norm = normalize_answer(samples[0]["gold"])
        correct = majority_pred == gold_norm if majority_pred and gold_norm else False
        final_results.append({
            "id": pid,
            "correct": correct,
            "gold": samples[0]["gold"],
            "pred": samples[0]["pred"] if len(samples) == 1 else f"voted:{majority_pred}",
            "samples": len(samples),
        })

    correct_count = sum(1 for r in final_results if r["correct"])
    total_usage = {}
    for r in results:
        for k, v in r["usage"].items():
            total_usage[k] = total_usage.get(k, 0) + v

    summary = {
        "method": f"{args.mode}_baseline",
        "model": model,
        "dataset": dataset_name,
        "problems": len(final_results),
        "samples_per_problem": args.samples,
        "correct": correct_count,
        "accuracy": correct_count / len(final_results) if final_results else 0,
        "total_usage": total_usage,
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Results saved to: {out}")


if __name__ == "__main__":
    main()
