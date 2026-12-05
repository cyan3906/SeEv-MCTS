"""Run QA (Direct Question Answering) on MATH500 Level 5 with qwen30b - concurrent version.

This script runs direct QA inference without chain-of-thought reasoning.

Usage:
    python scripts/run_qa_math500_level5_concurrent.py --workers 8
"""
import argparse
import json
import re
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf
from mllms.qwen30b_model import Qwen30B_Model


def load_records(path):
    """Load MATH dataset records."""
    with open(path, 'r', encoding='utf-8') as f:
        rows = json.load(f)
    records = []
    for r in rows:
        records.append({
            "id": r["id"],
            "problem": r["problem"],
            "gold": r["extra_info"]["answer"]
        })
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("duplicate question ids")
    return records


def normalize_answer(s):
    """Normalize answer for comparison."""
    if s is None:
        return None
    s = str(s)
    # Remove LaTeX formatting
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\,", "", s)
    s = re.sub(r"\\ ", " ", s)
    # Remove whitespace, dollar signs, braces
    s = s.replace("$", "").replace(" ", "").replace(",", "")
    s = s.replace("\\", "").replace("{", "").replace("}", "")
    return s.strip().lower()


def extract_answer_from_response(response_text):
    """Extract final answer from QA response."""
    if not response_text:
        return None

    # Priority 1: Look for \boxed{...}
    boxed_pattern = r"\\boxed\{([^}]+)\}"
    matches = re.findall(boxed_pattern, response_text)
    if matches:
        return matches[-1].strip()

    # Priority 2: Look for explicit answer markers
    answer_patterns = [
        r"(?:final answer|answer|therefore|thus|so)[\s:]*(?:is[\s:]*)?[\$]?([^\n\.]+)",
        r"####\s*(.+)",
    ]

    for pattern in answer_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    # Priority 3: Look for last mathematical expression
    math_expressions = re.findall(r"\$\$([^\$]+)\$\$|\$([^\$]+)\$", response_text)
    if math_expressions:
        for expr_pair in reversed(math_expressions):
            for expr in expr_pair:
                if expr and expr.strip():
                    return expr.strip()

    # If nothing found, return the whole response (truncated)
    return response_text.strip()[:200]


def qa_inference(problem, model):
    """Run direct QA inference without chain-of-thought."""
    qa_prompt = f"""Please solve the following math problem directly and provide your final answer in \\boxed{{}} format.

Problem: {problem}

Answer:"""

    messages = [
        {
            "role": "user",
            "content": qa_prompt
        }
    ]

    try:
        response = model.get_response(messages)
        if isinstance(response, dict):
            response_text = response.get("response", [""])[0] if isinstance(response.get("response"), list) else response.get("response", "")
        else:
            response_text = str(response)

        # Extract final answer
        final_answer = extract_answer_from_response(response_text)

        return {
            "response": final_answer,
            "full_response": response_text,
            "error": None
        }
    except Exception as e:
        return {
            "response": None,
            "full_response": None,
            "error": f"{type(e).__name__}: {e}"
        }


def usage_delta(after, before):
    """Calculate usage difference."""
    out = {}
    for key, value in after.items():
        if isinstance(value, dict):
            out[key] = usage_delta(value, before.get(key, {}))
        elif isinstance(value, (int, float)):
            out[key] = value - before.get(key, 0)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run QA on MATH500 Level 5 with concurrent workers")
    p.add_argument("--out", default=None, help="output directory")
    p.add_argument("--data", default=None, help="dataset path")
    p.add_argument("--workers", type=int, default=8, help="number of parallel workers (default: 8)")
    p.add_argument("--max-concurrency", type=int, default=16)
    p.add_argument("--max-rps", type=int, default=100)
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--retries", type=int, default=4)
    args = p.parse_args()

    if args.data is None:
        args.data = str(ROOT / "data" / "math500_level5.json")
    if args.out is None:
        args.out = str(ROOT / "newoutputs" / "math500_level5_qa_qwen30b")

    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Load problems
    records = load_records(args.data)

    print(f"="*70)
    print(f"Running QA (Direct) on MATH500 Level 5")
    print(f"Model: qwen30b")
    print(f"Total problems: {len(records)}")
    print(f"Workers: {args.workers}")
    print(f"="*70)

    # Setup model
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "qwen30b.yaml")
    llm_cfg.max_concurrency = args.max_concurrency
    llm_cfg.max_rps = args.max_rps
    llm_cfg.max_workers = max(llm_cfg.max_workers, args.max_concurrency)
    llm_cfg.timeout = args.timeout
    llm_cfg.retries = args.retries

    cfg = OmegaConf.create({"llm": llm_cfg})
    model = Qwen30B_Model(cfg.llm, cfg)

    # Save config
    (out / "config.json").write_text(json.dumps({
        "method": "qa_direct",
        "dataset": "math500_level5",
        "data_file": args.data,
        "n_questions": len(records),
        "model": "qwen30b",
        "model_id": model.model_id,
        "workers": args.workers,
        "llm": OmegaConf.to_container(llm_cfg),
        "description": "Direct QA on MATH500 Level 5 (no chain-of-thought)",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    results_path = out / "results.jsonl"
    done = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error"):
                    done[str(row["id"])] = row

    # Filter todo
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"Status: {len(records)} total, {len(done)} done, {len(todo)} to run")
    print(f"model={model.model_id}")
    print(f"Output: {out}", flush=True)

    t_all = time.time()
    rows = list(done.values())

    # Thread-safe write lock
    write_lock = threading.Lock()

    def run_one(record):
        """Process one problem."""
        qid = str(record["id"])
        before, t0 = model.usage_snapshot(), time.time()
        row = {"id": record["id"], "question": record["problem"], "gold": record["gold"]}

        try:
            res = qa_inference(record["problem"], model)
            row.update({
                "pred": res["response"],
                "full_response": res["full_response"],
                "error": res["error"],
            })
        except Exception as exc:
            row.update({
                "pred": None,
                "full_response": None,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1500:],
            })

        usage = usage_delta(model.usage_snapshot(), before)
        row.update({
            "seconds": round(time.time() - t0, 1),
            "requests": usage.get("requests", 0),
            "failed_requests": usage.get("failed", 0),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        })

        # Normalize answers for comparison
        pred_norm = normalize_answer(row.get("pred"))
        gold_norm = normalize_answer(row["gold"])
        row["correct"] = pred_norm == gold_norm if pred_norm and gold_norm else False

        with write_lock:
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        status = "OK" if row["correct"] else ("X" if not row.get("error") else "ERROR")
        print(f"[{status}] {qid}: pred={str(pred_norm)[:30]}, gold={str(gold_norm)[:30]}, {row['seconds']}s", flush=True)
        return row

    # Run with ThreadPoolExecutor
    print(f"Running with {args.workers} parallel workers...")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_one, record): record for record in todo}
        completed = 0
        for future in as_completed(futures):
            try:
                row = future.result()
                rows.append(row)
                completed += 1
                if completed % 10 == 0:
                    print(f"Progress: {completed}/{len(todo)} completed", flush=True)
            except KeyboardInterrupt:
                print("\n[interrupted]", flush=True)
                executor.shutdown(wait=False, cancel_futures=True)
                break
            except Exception as exc:
                record = futures[future]
                print(f"[error] ID {record['id']}: {exc}", flush=True)
                traceback.print_exc()

    # Summary
    rows = sorted(rows, key=lambda r: r["id"])
    correct = sum(1 for r in rows if r.get("correct"))
    errors = sum(1 for r in rows if r.get("error"))

    summary = {
        "method": "qa_direct",
        "model": "qwen30b",
        "dataset": "math500_level5",
        "questions": len(rows),
        "errors": errors,
        "correct": correct,
        "accuracy": correct / len(rows) if rows else 0,
        "wall_seconds": round(time.time() - t_all, 1),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in rows),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),
        "requests": sum(r.get("requests", 0) for r in rows),
        "failed_requests": sum(r.get("failed_requests", 0) for r in rows),
    }

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'='*70}")
    print(f"QA (Direct) Results on MATH500 Level 5 (qwen30b):")
    print(f"  Correct: {correct}/{len(rows)} ({100*correct/len(rows):.1f}%)")
    print(f"  Errors: {errors}")
    print(f"  Wall time: {summary['wall_seconds']}s")
    print(f"{'='*70}")
    print(f"Output saved to: {out}")
