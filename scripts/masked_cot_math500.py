import json
import re
from pathlib import Path
from openai import OpenAI

INPUT = Path("/home/jncsnlp4/SSD2/ZJJ/VReST/data/math500_mask5.json")
OUTPUT = Path("/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput/masked_cot_qwen25/math500_mask5/results.json")
MODEL = "/home/jncsnlp4/SSD2/model/Qwen2.5-7b-Instruct"

def normalize(s):
    return re.sub(r"\\+?boxed\{|[{}$\\ ]", "", str(s)).lower()

def main():
    rows = json.load(open(INPUT))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url="http://127.0.0.1:8010/v1", api_key="EMPTY")
    results = []
    for row in rows:
        visible = row["steps"][:-2]
        context = "\n".join(f"Step {i+1}: {q}\nCorrect answer: {a}" for i, (q, a) in enumerate(visible))
        prompt = (
            "You are given a math problem and a verified correct chain of earlier subproblem answers. "
            "The final two steps are hidden. Continue the reasoning yourself, show the next two steps, "
            "and end with FINAL: followed by the exact answer. Do not assume the hidden steps or final answer.\n\n"
            f"Problem: {row['problem']}\n\nVerified earlier steps:\n{context}\n\nContinue from here."
        )
        text = client.chat.completions.create(model=MODEL, messages=[{"role":"user","content":prompt}], temperature=0.0, max_tokens=700).choices[0].message.content or ""
        final = text.split("FINAL:")[-1].strip().splitlines()[0] if "FINAL:" in text else ""
        results.append({"id": row["id"], "problem": row["problem"], "visible_steps": visible, "hidden_steps": row["steps"][-2:], "gold": row["gold"], "model_output": text, "model_final": final, "final_match": normalize(final) == normalize(row["gold"])})
        json.dump(results, open(OUTPUT, "w"), indent=2, ensure_ascii=False)
        print(row["id"], "match=", results[-1]["final_match"], "final=", final, flush=True)
    json.dump({"total": len(results), "correct": sum(r["final_match"] for r in results), "accuracy": sum(r["final_match"] for r in results)/len(results)}, open(OUTPUT.parent/"summary.json", "w"), indent=2)

if __name__ == "__main__":
    main()
