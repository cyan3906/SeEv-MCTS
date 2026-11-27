import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, "/home/jncsnlp4/SSD2/ZJJ/rStar")
from eval_src.Evaluator import GSM8KHARDEvaluator

BASE = Path("/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput/mctsv8_vpw_v4_1_rollout8/GSM8KHARD_seed42_n300_correct50_incorrect50")
OUT = Path("/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput/codegen_qwen25_rollout1/GSM8KHARD_v41_missing47")
MODEL = "/home/jncsnlp4/SSD2/model/Qwen2.5-7b-Instruct"


def parse_answer(text):
    try:
        return GSM8KHARDEvaluator().extract_answer_from_model_completion(text)
    except Exception:
        return None


def allowed_code(code):
    tree = ast.parse(code, mode="exec")
    banned = ("os", "sys", "subprocess", "socket", "requests", "shutil", "pathlib")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names]
            if any(n not in {"math", "decimal", "fractions"} for n in names):
                return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "open", "compile", "__import__", "input"}:
                return False
        if isinstance(node, ast.Name) and node.id in banned:
            return False
    return True


def extract_code(text):
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.S | re.I)
    return (blocks[0] if blocks else text).strip()


def main():
    data = json.load(open(BASE / "generation.json"))
    evaluator = GSM8KHARDEvaluator()
    selected = []
    for key, item in data.items():
        if item.get("response") in (None, "Failed to generate response!"):
            continue
        gold = evaluator.extract_answer_from_gold_solution(item["solution"])
        pred = parse_answer(item["response"])
        if evaluator.check_answers_equiv(pred, gold):
            continue
        candidates = item["decision"]["memory"]["max_vote_terminal"]["answer_extractions"]
        if any(evaluator.check_answers_equiv(parse_answer(c.get("raw_response", "")), gold) for c in candidates):
            continue
        selected.append((key, item, gold, pred))

    OUT.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")
    results = []
    for index, (key, item, gold, pred) in enumerate(selected, 1):
        prompt = (
            "Solve this arithmetic word problem by writing a short Python program. "
            "Use the numbers exactly as written. The program must print only the final numeric answer. "
            "Do not explain outside the code. Allowed imports: math, decimal, fractions.\n\n"
            f"Problem: {item['problem']}\n"
        )
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=700,
        ).choices[0].message.content or ""
        code = extract_code(response)
        execution = {"status": "rejected", "stdout": "", "stderr": ""}
        if allowed_code(code):
            with tempfile.TemporaryDirectory(prefix="codegen_gsm_") as td:
                path = Path(td) / "solve.py"
                path.write_text(code, encoding="utf-8")
                try:
                    run = subprocess.run(
                        [sys.executable, "-I", str(path)],
                        cwd=td,
                        env={"PATH": os.environ.get("PATH", "")},
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    execution = {"status": "ok" if run.returncode == 0 else "error", "stdout": run.stdout[-2000:], "stderr": run.stderr[-2000:]}
                except Exception as exc:
                    execution = {"status": "error", "stdout": "", "stderr": repr(exc)}
        code_answer = parse_answer(execution["stdout"])
        results.append({"id": key, "problem": item["problem"], "gold": gold, "v41_answer": pred, "code": code, "execution": execution, "code_answer": code_answer, "code_correct": evaluator.check_answers_equiv(code_answer, gold)})
        json.dump(results, open(OUT / "results.json", "w"), indent=2, ensure_ascii=False)
        print(f"[{index}/{len(selected)}] id={key} code_answer={code_answer} gold={gold} correct={results[-1]['code_correct']}", flush=True)
    json.dump({"total": len(results), "code_correct": sum(r["code_correct"] for r in results), "code_accuracy": sum(r["code_correct"] for r in results) / len(results) if results else 0}, open(OUT / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
