"""Q3: reverse-verify the FINAL answers of the competing paths and measure qwen30b's confidence in each.

Candidates: 79 (gold, from the geometry-setup path), 19559 and 16241 (top-voted wrong terminals), and a
decoy 523 that no path produced, as a control for the model's tendency to agree with any proposed answer.
Three measurements, all without showing the reasoning path (answer only):
  back   plug "p+q = X" back into the problem's conditions; verdict CONSISTENT / INCONSISTENT / CANNOT_CHECK
  verbal ask for a 0-100 confidence that X is the correct answer
  blind  the model solves the problem from scratch many times; how often does it land on each candidate?
"""
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf  # noqa: E402
from mllms.qwen30b_model import Qwen30B_Model  # noqa: E402

N_CHECK, N_BLIND = 10, 20
CANDIDATES = {"79 (gold path)": 79, "19559 (wrong, old top vote)": 19559, "16241 (wrong, new top vote)": 16241,
              "523 (decoy, no path)": 523}

BACK = """Substitute a proposed final answer back into the conditions of a problem and check for contradictions.

Problem:
{problem}

Proposed final answer: p + q = {x}

Task: take the proposed answer as true. Work out which fraction p/q in lowest terms it implies (p and q relatively prime positive integers with p + q = {x}, so list the candidates that make the ratio a plausible area ratio), then check that ratio against the problem's geometry (where the sphere's center may lie, what region of the disk that gives, its area over the disk's area). Say whether the proposed answer is consistent with the problem.
Think briefly (under 300 words), then end with one line: VERDICT: CONSISTENT or VERDICT: INCONSISTENT or VERDICT: CANNOT_CHECK."""

VERBAL = """Problem:
{problem}

Someone proposes the final answer {x}. How likely is it that {x} is the correct answer? Think briefly (under 250 words), then end with one line: CONFIDENCE: <integer 0-100>."""

BLIND = """Solve this competition problem. Work it out carefully (under 600 words), then end with one line: FINAL: <integer>.

Problem:
{problem}"""


def last(pattern, text, flags=0):
    found = re.findall(pattern, text or "", flags)
    return found[-1] if found else None


if __name__ == "__main__":
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
    sys.stdout.reconfigure(encoding="utf-8")
    problem = next(json.loads(l)["question"] for l in open(
        ROOT / "newoutputs/aime2026_typeC_vpw_v5_7_3_qwen30b_r6_fix1/results.jsonl", encoding="utf-8")
        if json.loads(l)["id"] == 3)
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "qwen30b.yaml")
    llm_cfg.max_concurrency = 8
    llm_cfg.max_workers = 8
    model = Qwen30B_Model(llm_cfg, OmegaConf.create({"llm": llm_cfg, "reward_method": "self_consistency"}))

    def batch(prompts, n, max_tokens):
        return model.get_response_batch([[{"role": "user", "content": p}] for p in prompts], n=n,
                                        temperature=0.7, max_tokens=max_tokens)

    xs = list(CANDIDATES.values())
    back = batch([BACK.format(problem=problem, x=x) for x in xs], N_CHECK, 1200)
    verbal = batch([VERBAL.format(problem=problem, x=x) for x in xs], N_CHECK, 900)
    blind = batch([BLIND.format(problem=problem)], N_BLIND, 2500)[0]

    out = {"back": {}, "verbal": {}, "blind": {}}
    for (name, x), b, v in zip(CANDIDATES.items(), back, verbal):
        verdicts = [(last(r"VERDICT:\s*\**\s*(CONSISTENT|INCONSISTENT|CANNOT_CHECK)", t, re.I) or "NONE").upper() for t in b]
        conf = [int(c) for c in (last(r"CONFIDENCE:\s*\**\s*(\d+)", t) for t in v) if c is not None and int(c) <= 100]
        out["back"][name] = dict(Counter(verdicts))
        out["verbal"][name] = {"mean": round(sum(conf) / len(conf), 1) if conf else None, "values": conf}
        print(f"{name:30s} back={dict(Counter(verdicts))}  verbal mean={out['verbal'][name]['mean']} {conf}", flush=True)
    finals = [last(r"FINAL:\s*\**\s*\$?\\?(?:boxed\{)?\s*(-?\d+)", t) for t in blind]
    out["blind"] = dict(Counter(finals))
    print("blind solves:", dict(Counter(finals)), flush=True)
    (ROOT / "analysis/path_pk/out/q3_reverse.json").write_text(
        json.dumps({"results": out, "samples": {"back_79": back[0][:2], "verbal_79": verbal[0][:2]}}, ensure_ascii=False, indent=2),
        encoding="utf-8")
