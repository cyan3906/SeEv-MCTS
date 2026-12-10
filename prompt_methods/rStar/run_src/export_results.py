# Licensed under the MIT license.
# Helpers that write rStar outputs in the same layout as newoutputs/aime2026_vpw_v5_7_1_interactive_r6:
#   config.json, results.jsonl, summary.json, trees/<problem_id>.*

import os, json, shutil

RESULT_KEYS = [
    'id', 'question', 'gold', 'pred', 'raw_response', 'answer_extract_status', 'valid_votes',
    'excluded_votes', 'terminal_answers', 'error', 'seconds', 'requests', 'failed_requests',
    'prompt_tokens', 'completion_tokens', 'correct',
]


def get_api_stats():
    try:
        from models.Qwen30B_API import get_stats

        return get_stats()
    except Exception:
        return {}


def _dump(obj, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_config(args, n_questions, data_file):
    cfg = {
        'method': 'rstar',
        'dataset': args.test_json_filename,
        'data_file': os.path.abspath(data_file),
        'n_questions': n_questions,
        'model': args.api,
        'model_id': args.model_ckpt,
        'llm': {
            'name': args.api,
            'text_only': True,
            'call_method': 'api',
            'api_model': args.model_ckpt,
            'temperature': args.temperature,
            'top_p': args.top_p,
            'top_k': args.top_k,
            'max_output_len': args.max_tokens,
            'max_workers': 8,
            'timeout': int(os.environ.get('QWEN30B_TIMEOUT', '90')),
            'retries': int(os.environ.get('QWEN30B_RETRIES', '10')),
            'max_concurrency': int(os.environ.get('QWEN30B_MAX_CONCURRENCY', '6')),
            'seed': args.seed,
        },
        'prompt_method': {
            'name': 'rstar',
            'mcts_rollouts': args.num_rollouts,
            'num_a1_steps': args.num_a1_steps,
            'num_subquestions': args.num_subquestions,
            'num_votes': args.num_votes,
            'max_depth_allowed': args.max_depth_allowed,
            'mcts_exploration_weight': args.mcts_exploration_weight,
            'mcts_weight_scheduler': args.mcts_weight_scheduler,
            'mcts_discount_factor': args.mcts_discount_factor,
            'mcts_num_last_votes': args.mcts_num_last_votes,
            'disable_a1': args.disable_a1,
            'disable_a5': args.disable_a5,
            'enable_potential_score': args.enable_potential_score,
            'prompts_dataset': args.dataset_name,
            'save_tree': args.save_tree,
            'final_answer': 'majority vote over all valid terminal solution nodes of the MCTS tree (rStar generator, no discriminator)',
        },
        'description': 'rStar (ICLR 2025) MCTS generator with majority-vote answer selection on %s, %d rollouts, per-rollout records saved' % (args.test_json_filename, args.num_rollouts),
    }
    _dump(cfg, os.path.join(args.run_outputs_dir, 'config.json'))


def format_trace(trace):
    lines = []
    for k, step in trace.items():
        if str(k) == '0':
            lines.append('question: ' + str(step.get('user_question')))
        else:
            if 'subquestion' in step:
                lines.append('  subquestion %s: %s' % (k, step['subquestion']))
            if 'subanswer' in step:
                sa = step['subanswer']
                lines.append('  subanswer %s: %s' % (k, sa.get('text') if isinstance(sa, dict) else sa))
        for sid, txt in (step.get('ost_step') or {}).items():
            lines.append('  ost_step %s.%s: %s' % (k, sid, txt))
        if 'direct_answer' in step:
            da = step['direct_answer']
            lines.append('  direct_answer %s: %s' % (k, da.get('text') if isinstance(da, dict) else da))
    return chr(10).join(lines)


def write_question_trees(run_dir, qidx, problem_id):
    '''Copy per-rollout records of one question into trees/ (named by problem id).'''
    sheets = os.path.join(run_dir, 'answer_sheets')
    trees = os.path.join(run_dir, 'trees')
    os.makedirs(trees, exist_ok=True)

    rec_path = os.path.join(sheets, 'Question %04d - Rollout Records.json' % qidx)
    if os.path.exists(rec_path):
        with open(rec_path, encoding='utf-8') as f:
            records = json.load(f)
        with open(os.path.join(trees, '%s.rollouts.jsonl' % problem_id), 'w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + chr(10))
        with open(os.path.join(trees, '%s.trace.txt' % problem_id), 'w', encoding='utf-8') as f:
            for r in records:
                f.write(
                    'rollout %s | type=%s | depth=%s | best_answer_so_far=%s'
                    % (r.get('rollout_id'), r.get('rollout_node_type'), r.get('rollout_depth'), r.get('best_answer_so_far'))
                    + chr(10)
                )
                f.write(format_trace(r.get('rollout_trace') or {}) + chr(10) + chr(10))

    prefix = 'Question %04d - Rollout ' % qidx
    for name in os.listdir(sheets):
        if name.startswith(prefix) and name.endswith('.tree'):
            k = name[len(prefix): -len('.tree')]
            shutil.copyfile(os.path.join(sheets, name), os.path.join(trees, '%s.rollout%s.tree.txt' % (problem_id, k)))


def _load_results(run_dir):
    sheets = os.path.join(run_dir, 'answer_sheets')
    out = []
    for name in os.listdir(sheets):
        if name.startswith('Question ') and name.endswith(' - Result.json'):
            try:
                with open(os.path.join(sheets, name), encoding='utf-8') as f:
                    out.append(json.load(f))
            except Exception:
                pass
    out.sort(key=lambda r: r.get('end_ts', 0))
    return out


def export_results(run_dir):
    '''Rebuild results.jsonl and summary.json from all finished questions (safe with several shards).'''
    results = _load_results(run_dir)
    if not results:
        return None

    with open(os.path.join(run_dir, 'results.jsonl'), 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps({k: r.get(k) for k in RESULT_KEYS}, ensure_ascii=False) + chr(10))

    cfg = {}
    cfg_path = os.path.join(run_dir, 'config.json')
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding='utf-8') as f:
            cfg = json.load(f)

    n = len(results)
    correct = sum(1 for r in results if r.get('correct'))
    starts = [r['start_ts'] for r in results if 'start_ts' in r]
    ends = [r['end_ts'] for r in results if 'end_ts' in r]
    summary = {
        'method': cfg.get('method', 'rstar'),
        'model': cfg.get('model'),
        'dataset': cfg.get('dataset'),
        'rollouts': (cfg.get('prompt_method') or {}).get('mcts_rollouts'),
        'questions': n,
        'errors': sum(1 for r in results if r.get('error')),
        'correct': correct,
        'accuracy': correct / n,
        'wall_seconds_this_run': round(max(ends) - min(starts), 1) if starts and ends else None,
        'prompt_tokens': sum(r.get('prompt_tokens') or 0 for r in results),
        'completion_tokens': sum(r.get('completion_tokens') or 0 for r in results),
        'requests': sum(r.get('requests') or 0 for r in results),
        'failed_requests': sum(r.get('failed_requests') or 0 for r in results),
    }
    _dump(summary, os.path.join(run_dir, 'summary.json'))
    return summary
