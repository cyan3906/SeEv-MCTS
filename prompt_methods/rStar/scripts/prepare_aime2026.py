# Convert data/AIME2026/aime2026.jsonl ({problem, answer, id}) to rStar's MATH format ({id, problem, solution})
# The answer is put into \boxed{} so MATHEvaluator.extract_answer_from_gold_solution works.

import json, os

SRC = r'D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\data\AIME2026\aime2026.jsonl'
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'MATH', 'aime2026.json')

rows = []
with open(SRC, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        ans = str(d['answer'])
        rows.append(
            {
                'id': d['id'],
                'problem': d['problem'],
                'solution': chr(92) + 'boxed{' + ans + '}',
                'source': 'AIME2026',
                'extra_info': {'answer': ans},
            }
        )

# ensure_ascii=True so any reader encoding works on Windows
with open(DST, 'w', encoding='utf-8') as f:
    json.dump(rows, f, indent=2)
print('wrote %d problems to %s' % (len(rows), os.path.abspath(DST)))
