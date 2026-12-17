"""Run reverse-verification variants A / B / C on the labeled sample and save raw verdicts.

A  responsiveness : plug the sub-answer back into the sub-question - does it actually answer it?
B  back-substitution: plug the sub-answer back into the problem's conditions - any contradiction?
C  blind re-derivation (my reading of the user's "C"): solve the sub-question without seeing the
   candidate answer, then compare the two results.

Every stage is cached in out/<stage>.jsonl keyed by pid:uid so the run can be resumed.
"""
import json, re, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from omegaconf import OmegaConf  # noqa: E402
from mllms.qwen30b_model import Qwen30B_Model  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
CHUNK = 20
N_AB = 5          # samples per node for A and B
N_SOLVE = 3       # independent blind solves per node for C

TAG = re.compile(r"\[Type [ABC]\]", re.I)


def clean(t):
    return TAG.sub("", t or "").strip()


def history(n):
    if not n["history_q"]:
        return "(none)"
    return "\n".join(f"Step {i}: {clean(q)}\n  Result: {clean(a)}"
                     for i, (q, a) in enumerate(zip(n["history_q"], n["history_a"]), 1))


A_PROMPT = """Below is a sub-question and a proposed answer. Plug the answer back into the question and decide whether it actually RESPONDS to the question.

Sub-question:
{q}

Proposed answer:
{a}

The answer responds only if it states the specific thing the question asks for (a value, an expression, a named object, a definite statement). It does NOT respond if it repeats the question or the answer form, defers ("not determined", "can be computed"), or only describes a method. Do NOT judge whether the numbers are right, only whether the question is answered.

Reply with one line: VERDICT: YES or VERDICT: NO."""

B_PROMPT = """Substitute a proposed sub-answer back into the conditions of a problem and check for contradictions.

Problem:
{problem}

Earlier steps (not necessarily correct):
{hist}

Sub-question:
{q}

Proposed answer:
{a}

Task: take the proposed answer as true and plug it into the problem's stated conditions (given lengths, angles, relations, the figure's configuration). Check whether anything in the problem contradicts it, e.g. a stated value that it violates, an impossible configuration, a geometric fact it breaks. Do the arithmetic where needed.
- CONSISTENT: you checked and found no contradiction, or it is a statement the problem itself gives.
- INCONSISTENT: you found a concrete contradiction.
- CANNOT_CHECK: the answer contains no concrete claim that can be checked against the conditions.

Think briefly (under 250 words), then end with one line: VERDICT: CONSISTENT or VERDICT: INCONSISTENT or VERDICT: CANNOT_CHECK."""

C_SOLVE = """Solve the following sub-question of a competition problem on your own. The earlier steps were produced by someone else and may contain mistakes: use them only if you can verify them.

Problem:
{problem}

Earlier steps:
{hist}

Sub-question:
{q}

Work it out (under 400 words), then end with one line: FINAL: <your answer to the sub-question, as concisely as possible>."""

C_COMPARE = """Two answers to the same sub-question are given. Decide whether they state the same result.

Sub-question:
{q}

Answer 1 (independently derived):
{ref}

Answer 2 (candidate):
{cand}

They are the SAME if they give equivalent values/expressions/statements (different form is fine, e.g. 2/4 and 1/2). They are DIFFERENT if the results disagree, or if Answer 2 gives no specific result (empty, deferred, only restates the question).

Reply with one line: VERDICT: SAME or VERDICT: DIFFERENT."""

V_AB = re.compile(r"VERDICT:\s*\**\s*(YES|NO|CONSISTENT|INCONSISTENT|CANNOT_CHECK|SAME|DIFFERENT)", re.I)
FINAL = re.compile(r"FINAL:\s*(.+)", re.S)


def parse(text):
    if not text:
        return None
    m = V_AB.findall(text)
    return m[-1].upper() if m else None


def load(stage):
    p = OUT / f"{stage}.jsonl"
    return {json.loads(l)["key"]: json.loads(l) for l in open(p, encoding="utf-8")} if p.exists() else {}


def save(stage, rec):
    with open(OUT / f"{stage}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_stage(model, stage, nodes, build, n, temperature, max_tokens, post):
    done = load(stage)
    todo = [x for x in nodes if x["key"] not in done]
    print(f"[{stage}] {len(done)} cached, {len(todo)} to run", flush=True)
    for i in range(0, len(todo), CHUNK):
        chunk = todo[i:i + CHUNK]
        msgs = [[{"role": "user", "content": build(x)}] for x in chunk]
        t0 = time.time()
        replies = model.get_response_batch(msgs, n=n, temperature=temperature, max_tokens=max_tokens)
        for x, r in zip(chunk, replies):
            rec = {"key": x["key"], "n_requested": n, "replies": r}
            rec.update(post(x, r))
            save(stage, rec)
        print(f"[{stage}] {min(i + CHUNK, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


def main():
    llm_cfg = OmegaConf.load(ROOT / "configs" / "llm" / "qwen30b.yaml")
    llm_cfg.max_concurrency = 8
    llm_cfg.max_workers = 8
    llm_cfg.max_rps = 100
    cfg = OmegaConf.create({"llm": llm_cfg, "reward_method": "self_consistency"})
    model = Qwen30B_Model(cfg.llm, cfg)

    nodes = [json.loads(l) for l in open(HERE / "sample_labeled.jsonl", encoding="utf-8")]
    for x in nodes:
        x["key"] = f"{x['pid']}:{x['uid']}"
        x["q"] = clean(x["sub_question"])
        x["a"] = clean(x["sub_answer"]) or "(empty)"
    only = sys.argv[1:]  # optional: stage names to run

    def votes(x, r):
        return {"verdicts": [parse(t) for t in r]}

    if not only or "A" in only:
        run_stage(model, "A", nodes, lambda x: A_PROMPT.format(q=x["q"], a=x["a"]),
                  N_AB, 0.7, 300, votes)
    if not only or "B" in only:
        run_stage(model, "B", nodes,
                  lambda x: B_PROMPT.format(problem=x["problem"], hist=history(x), q=x["q"], a=x["a"]),
                  N_AB, 0.7, 1200, votes)

    def finals(x, r):
        outs = []
        for t in r:
            m = FINAL.findall(t or "")
            outs.append(m[-1].strip()[:600] if m else None)
        return {"finals": outs}

    if not only or "C" in only:
        run_stage(model, "C_solve", nodes,
                  lambda x: C_SOLVE.format(problem=x["problem"], hist=history(x), q=x["q"]),
                  N_SOLVE, 0.7, 2500, finals)
        solves = load("C_solve")
        # one compare request per (node, independent solve that produced a FINAL line)
        pairs = []
        for x in nodes:
            for j, f in enumerate(solves[x["key"]]["finals"]):
                if f:
                    pairs.append({**x, "key": f"{x['key']}#{j}", "ref": f})
        run_stage(model, "C_compare", pairs,
                  lambda x: C_COMPARE.format(q=x["q"], ref=x["ref"], cand=x["a"]),
                  1, 0.0, 200, votes)
    print("stats:", model.stats if hasattr(model, "stats") else "")


if __name__ == "__main__":
    main()
