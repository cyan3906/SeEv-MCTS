# One-off patch for run_src/MCTS_for_reasoning.py: save every rollout's record and survive 'no valid solution'.
import os, sys

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'run_src', 'MCTS_for_reasoning.py')
raw = open(p, 'rb').read().decode('utf-8')
crlf = chr(13) + chr(10) in raw
s = raw.replace(chr(13) + chr(10), chr(10))

if 'Rollout Records' in s:
    print('already patched')
    sys.exit(0)


def rep(old, new):
    global s
    n = s.count(old)
    assert n == 1, ('expected exactly one match, got %d' % n, old[:80])
    s = s.replace(old, new)


# 1. import time
rep('import numpy as np, os, random, json, math', 'import numpy as np, os, random, json, math, time')

# 2. helpers
rep(
    '''def verbose_print(s: str, verbose: bool):''',
    '''def _api_stats():
    try:
        from models.Qwen30B_API import get_stats

        return get_stats()
    except Exception:
        return {}


def _final_text_of_trace(trace):
    try:
        keys = sorted(int(k) for k in trace.keys())
        last = trace[keys[-1]] if keys[-1] in trace else trace[str(keys[-1])]
        if 'direct_answer' in last:
            return last['direct_answer']['text']
        if last.get('ost_step'):
            return last['ost_step'][max(last['ost_step'].keys())]
        if 'subanswer' in last:
            return last['subanswer']['text']
    except Exception:
        pass
    return None


def verbose_print(s: str, verbose: bool):''',
)

# 3. init + timers
rep(
    '''    model_rollout_nodes = []
    for i in (pbar := trange(args.num_rollouts, disable=True, position=0)):
        rollout_node = mcts_searcher.do_rollout(root_node, i)
        model_rollout_nodes.append(rollout_node)
''',
    '''    model_rollout_nodes = []
    rollout_records = []
    all_solution_nodes = []
    for i in (pbar := trange(args.num_rollouts, disable=True, position=0)):
        _t0 = time.time()
        _s0 = _api_stats()
        rollout_node = mcts_searcher.do_rollout(root_node, i)
        model_rollout_nodes.append(rollout_node)
''',
)

# 4. robust unpack + per-rollout record (written after every rollout)
rep(
    '''        _, best_solution, _, chosen_node, all_solution_nodes, all_solutions = stochastic_find_best_solution(
            root_node, generator.evaluator, enable_potential_score=args.enable_potential_score
        )
        model_solutions.append(best_solution)
        model_all_solutions.append(all_solutions)
''',
    '''        _found = stochastic_find_best_solution(
            root_node, generator.evaluator, enable_potential_score=args.enable_potential_score
        )
        if len(_found) == 6:
            _, best_solution, _, chosen_node, all_solution_nodes, all_solutions = _found
        else:  # no valid solution node in the tree yet
            best_solution, chosen_node, all_solution_nodes, all_solutions = None, None, [], []
        model_solutions.append(best_solution)
        model_all_solutions.append(all_solutions)

        #! record this rollout (saved after every rollout so nothing is lost on a crash)
        _s1 = _api_stats()
        try:
            _best_answer = generator.evaluator.extract_answer_from_model_completion(best_solution) if best_solution else None
        except Exception:
            _best_answer = None
        rollout_records.append(
            {
                'rollout_id': i,
                'seconds': round(time.time() - _t0, 2),
                'requests': _s1.get('requests', 0) - _s0.get('requests', 0),
                'failed_requests': _s1.get('failed_requests', 0) - _s0.get('failed_requests', 0),
                'prompt_tokens': _s1.get('prompt_tokens', 0) - _s0.get('prompt_tokens', 0),
                'completion_tokens': _s1.get('completion_tokens', 0) - _s0.get('completion_tokens', 0),
                'rollout_node_type': str(getattr(rollout_node, 'node_type', None)),
                'rollout_depth': getattr(rollout_node, 'depth', None),
                'rollout_trace': rollout_node.solution_trace,
                'rollout_final_text': _final_text_of_trace(rollout_node.solution_trace),
                'num_valid_solution_nodes': len(all_solution_nodes),
                'best_solution_so_far': best_solution,
                'best_answer_so_far': _best_answer,
                'all_solutions_so_far': all_solutions,
            }
        )
        with open(
            os.path.join(args.answer_sheets_dir, f'Question {question_id:04d} - Rollout Records.json'),
            'w',
            encoding='utf-8',
        ) as f:
            json.dump(rollout_records, f)
''',
)

# 5. tree dump only when a node was chosen
rep('        if args.save_tree:', '        if args.save_tree and chosen_node is not None:')

out = s.replace(chr(10), chr(13) + chr(10)) if crlf else s
open(p, 'wb').write(out.encode('utf-8'))
print('patched', os.path.abspath(p), 'crlf=%s' % crlf)
