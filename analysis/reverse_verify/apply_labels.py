"""Merge hand-written labels (labels/*.json: {"<pid>:<uid>": "C"|"W"|"U"}) into sample.jsonl."""
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent
labels = {}
for p in sorted((OUT / "labels").glob("*.json")):
    labels.update(json.load(open(p, encoding="utf-8")))

sample = [json.loads(l) for l in open(OUT / "sample.jsonl", encoding="utf-8")]
missing = []
with open(OUT / "sample_labeled.jsonl", "w", encoding="utf-8") as f:
    for n in sample:
        key = f"{n['pid']}:{n['uid']}"
        n["label"] = labels.get(key)
        if n["label"] is None:
            missing.append(key)
        f.write(json.dumps(n, ensure_ascii=False) + "\n")
print("labels:", dict(Counter(n["label"] for n in map(json.loads, open(OUT / "sample_labeled.jsonl", encoding="utf-8")))))
print("unlabeled:", len(missing), missing[:20])
