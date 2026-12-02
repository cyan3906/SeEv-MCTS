"""Probe: can DeepSeek do GenPRM's analyze -> verify(python) -> execute -> judgement loop?

Nothing in bg-mcts is modified. Each trial scores ONE step of a short solution whose
correct answer is known, with a correct step and a deliberately wrong step.

    .venv/Scripts/python.exe -I scripts/probe_deepseek_verify.py [--trials 3]

Model-written code is executed in a child process: empty temp dir as cwd, `python -I`,
10 s timeout, environment without any API key. There is NO filesystem/network sandbox.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SYSTEM_A = (
    "You are a math teacher. Your task is to review and critique the paragraphs in solution "
    "step by step. Each user message gives the next paragraph of one solution; judge only the "
    "newest paragraph, using the earlier paragraphs as context. First write your analysis "
    "inside <analyze>...</analyze>. Then write <output> containing "
    "**Judgement**: $\\boxed{Yes}$ if the paragraph is correct, or $\\boxed{No}$ if it "
    "contains an error, followed by </output>."
)
SYSTEM_B = SYSTEM_A.replace(
    "Then write <output>",
    "Then write <verify> containing one short python code block (```python ... ```) that "
    "checks the paragraph's claims by exact computation and prints what it finds; you will "
    "then be shown [Code Output]. Then write <output>",
)
PROBLEM = "Find the sum of all integer bases $b>9$ for which $17_{b}$ is a divisor of $97_{b}$."
STEPS = {
    "correct": "Step 1: Write 17_b = b + 7 and 97_b = 9b + 7. Since 9b + 7 = 9(b + 7) - 56, "
               "b + 7 must divide 56.",
    "wrong": "Step 1: Write 17_b = b + 7 and 97_b = 9b + 7. Since 9b + 7 = 9(b + 7) - 63, "
             "b + 7 must divide 63.",
}
ANALYZE = "<analyze>\nLet's analyze the Paragraph 1 step by step: "
VERIFY = "<verify>\nLet's use python code to find any potential error:\n```python\n"
OUTPUT = "<output>\n**Judgement**: $\\boxed"
STRIP = " {}$\\"


def load_env():
    env = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    return env


ENV = load_env()


def call(messages, prefill, max_tokens, stop, logprobs=False):
    body = {
        "model": ENV["DEEPSEEK_MODEL"], "temperature": 0.6, "top_p": 0.95, "max_tokens": max_tokens,
        "messages": messages + [{"role": "assistant", "content": prefill}],
        "stop": stop, "continue_final_message": True, "add_generation_prompt": False,
    }
    if logprobs:
        body.update(logprobs=True, top_logprobs=20)
    request = urllib.request.Request(
        ENV["DEEPSEEK_API_URL"], data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + ENV["DEEPSEEK_API_KEY"]})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read())
            return data["choices"][0], data.get("usage") or {}
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:200]
            if error.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {error.code}: {detail}")
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError("gave up: " + detail)


def run_code(code):
    """Run model-written code in a child process. Returns (status, output)."""
    with tempfile.TemporaryDirectory() as workdir:
        script = Path(workdir) / "snippet.py"
        script.write_text(code, encoding="utf-8")
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP") if k in os.environ}
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            done = subprocess.run([sys.executable, "-I", str(script)], cwd=workdir, env=env,
                                  capture_output=True, text=True, encoding="utf-8", timeout=10,
                                  stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return "timeout", "Code execute time out"
        text = (done.stdout or "").strip()
        if done.returncode != 0:
            return "error", (done.stderr or "").strip().splitlines()[-1][:200] if done.stderr else "nonzero exit"
        return "ok", text


def yes_probability(choice):
    text = choice["message"].get("content") or ""
    verdicts = re.findall(r"(Yes|No)\}", text)
    content = (choice.get("logprobs") or {}).get("content")
    if not verdicts or not content:
        return None
    chosen = verdicts[-1]
    other = "No" if chosen == "Yes" else "Yes"
    for item in reversed(content):
        if item["token"].strip(STRIP) != chosen:
            continue
        p_chosen = math.exp(item["logprob"])
        alts = item.get("top_logprobs") or []
        p_other = sum(math.exp(a["logprob"]) for a in alts if a["token"].strip(STRIP) == other)
        if p_other == 0.0 and alts:
            p_other = math.exp(min(a["logprob"] for a in alts))
        total = p_chosen + p_other
        return (p_chosen if chosen == "Yes" else p_other) / total if total else None
    return None


def trial(variant, system, step_kind, index):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Question: {PROBLEM}\n\n{STEPS[step_kind]}"}]
    row = {"variant": variant, "step": step_kind, "trial": index, "tokens_in": 0, "tokens_out": 0}
    try:
        choice, usage = call(messages, ANALYZE, 700, ["</analyze>"])
        row["tokens_in"] += usage.get("prompt_tokens", 0)
        row["tokens_out"] += usage.get("completion_tokens", 0)
        analysis = (choice["message"].get("content") or "").rstrip()
        row["analysis_repeats_prefill"] = analysis.lstrip().startswith("<analyze>")
        prefill = ANALYZE + analysis + "</analyze>\n" + VERIFY

        choice, usage = call(messages, prefill, 500, ["\n```\n"])
        row["tokens_in"] += usage.get("prompt_tokens", 0)
        row["tokens_out"] += usage.get("completion_tokens", 0)
        content = choice["message"].get("content") or ""
        row["finish"] = choice.get("finish_reason")
        row["code_has_fence_inside"] = "```" in content          # stop string should have cut it
        row["code_repeats_prefill"] = content.lstrip().startswith(("<verify>", "```python"))
        code = content.split("```")[0].strip()
        row["code_chars"] = len(code)
        if code:
            row["exec_status"], row["exec_output"] = run_code(code)
        else:
            row["exec_status"], row["exec_output"] = "no_code", ""
        prefill += code + "\n```\n[Code Output]\n\n```\n" + row["exec_output"] + "\n```\n</verify>\n" + OUTPUT

        choice, usage = call(messages, prefill, 24, ["</output>"], logprobs=True)
        row["tokens_in"] += usage.get("prompt_tokens", 0)
        row["tokens_out"] += usage.get("completion_tokens", 0)
        row["has_logprobs"] = bool((choice.get("logprobs") or {}).get("content"))
        row["verdict_text"] = (choice["message"].get("content") or "").strip()[:30]
        row["reward"] = yes_probability(choice)
    except Exception as error:
        row["error"] = str(error)[:200]
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    jobs = [(v, s, k, i) for v, s in (("A:orig-system", SYSTEM_A), ("B:verify-system", SYSTEM_B))
            for k in ("correct", "wrong") for i in range(args.trials)]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda j: trial(*j), jobs))
    for r in rows:
        print(ascii({k: v for k, v in r.items()}))
    print("\n=== summary (reward = P(Yes); correct step should be high, wrong step low) ===")
    for variant in ("A:orig-system", "B:verify-system"):
        for kind in ("correct", "wrong"):
            sel = [r for r in rows if r["variant"] == variant and r["step"] == kind]
            rewards = [r["reward"] for r in sel if r.get("reward") is not None]
            print(f"{variant:16} {kind:8} n={len(sel)} errors={sum('error' in r for r in sel)} "
                  f"code={sum(r.get('code_chars', 0) > 0 for r in sel)} "
                  f"exec_ok={sum(r.get('exec_status') == 'ok' for r in sel)} "
                  f"fence_inside={sum(bool(r.get('code_has_fence_inside')) for r in sel)} "
                  f"logprobs={sum(bool(r.get('has_logprobs')) for r in sel)} "
                  f"mean_reward={(sum(rewards) / len(rewards)) if rewards else float('nan'):.2f} "
                  f"avg_out_tokens={sum(r['tokens_out'] for r in sel) / max(1, len(sel)):.0f}")


if __name__ == "__main__":
    main()
