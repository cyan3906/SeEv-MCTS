# Licensed under the MIT license.

import sys
import os, json, time, traceback
from tqdm import tqdm

sys.path.append('.')

from common.utils import fix_seeds, setup_model_parallel, read_json
from common.arguments import get_parser, post_process_args, save_args
from run_src.rstar_utils import GeneratorError
from MCTS_for_reasoning import Generator, search_for_answers
from eval_src.Evaluator import *
from run_src.export_results import get_api_stats, write_config, write_question_trees, export_results


def vote_answer(evaluator, completions):
    '''Majority vote over terminal solutions that contain the answer marker.'''
    valid = [c for c in completions if isinstance(c, str) and c and evaluator.validate_completion(c)]
    excluded = len(completions) - len(valid)
    if len(valid) == 0:
        return None, None, valid, excluded, 'no_valid_completion'
    try:
        answer, completion, _, _ = evaluator.find_most_confident_answer(valid)
        return answer, completion, valid, excluded, 'ok'
    except Exception as e:
        return None, None, valid, excluded, 'vote_failed: %s' % e


def main(args):
    fix_seeds(args.seed)
    if args.model_parallel:
        args.local_rank, args.world_size = setup_model_parallel()
    else:
        args.local_rank, args.world_size = 0, 1

    test_file = os.path.join(args.data_root, args.dataset_name, args.test_json_filename + '.json')
    assert os.path.exists(test_file), f'Test file {test_file} does not exist.'
    data_item_list = read_json(test_file)

    evaluator = eval(f'{args.dataset_name}Evaluator()')

    tokenizer, model = None, None
    if args.api == 'huggingface':
        from models.HuggingFace_API import load_HF_model

        tokenizer, model = load_HF_model(args.model_ckpt)
    elif args.api == 'vllm':
        from models.vLLM_API import load_vLLM_model

        tokenizer, model = load_vLLM_model(args.model_ckpt, args.seed, args.tensor_parallel_size, args.half_precision)
    elif args.api == 'gpt3.5-turbo':
        from models.OpenAI_API import load_OpenAI_model

        tokenizer, model = load_OpenAI_model(args.model_ckpt)
    elif args.api == 'qwen30b':
        from models.Qwen30B_API import load_Qwen30B_model

        tokenizer, model = load_Qwen30B_model(args.model_ckpt)
    generator = Generator(args, tokenizer, model, evaluator)

    write_config(args, len(data_item_list), test_file)

    num_tested = 0
    start_time = time.time()

    for i, data_item in enumerate(
        (pbar := tqdm(data_item_list, disable=args.local_rank > 0 or args.verbose, position=1))
    ):
        if i < args.start_idx or i >= args.end_idx:
            continue

        problem_id, problem, gt_solution = data_item['id'], data_item['problem'], data_item['solution']

        result_path = os.path.join(args.answer_sheets_dir, 'Question %04d - Result.json' % i)
        if os.path.exists(result_path):
            print('==> Question %d (id=%s) already finished, skipping (resume).' % (i, problem_id))
            continue

        gt_answer = evaluator.extract_answer_from_gold_solution(gt_solution)

        js = {
            'id': problem_id,
            'problem': problem,
            'model_completion': None,
            'model_answer': None,
            'all_model_completions': {},
            'gold_solution': gt_solution,
            'gold_answer': gt_answer,
        }

        t0 = time.time()
        s0 = get_api_stats()
        error = None
        try:
            search_for_answers(
                args=args, user_question=problem, question_id=i, gt_answer=gt_solution, generator=generator
            )
        except Exception as e:
            error = '%s: %s' % (type(e).__name__, e)
            traceback.print_exc()
        t1 = time.time()
        s1 = get_api_stats()

        # all valid terminal solutions of the tree after the last finished rollout
        records = []
        rec_path = os.path.join(args.answer_sheets_dir, 'Question %04d - Rollout Records.json' % i)
        if os.path.exists(rec_path):
            with open(rec_path, encoding='utf-8') as f:
                records = json.load(f)
        completions = (records[-1].get('all_solutions_so_far') or []) if records else []

        pred, raw, valid, excluded, status = vote_answer(evaluator, completions)
        try:
            correct = bool(evaluator.check_answers_equiv(pred, gt_answer))
        except Exception:
            correct = False

        num_tested += 1

        js['model_completion'] = raw
        js['model_answer'] = pred
        js['all_model_completions'] = {str(k): c for k, c in enumerate(completions)}
        js['correct'] = correct
        js['error'] = error
        with open(os.path.join(args.answer_sheets_dir, 'Question %04d - Answer.json' % i), 'w', encoding='utf-8') as f:
            json.dump(js, f)

        result = {
            'id': problem_id,
            'question': problem,
            'gold': gt_answer,
            'pred': pred,
            'raw_response': raw,
            'answer_extract_status': status,
            'valid_votes': len(valid),
            'excluded_votes': excluded,
            'terminal_answers': completions,
            'error': error,
            'seconds': round(t1 - t0, 1),
            'requests': s1.get('requests', 0) - s0.get('requests', 0),
            'failed_requests': s1.get('failed_requests', 0) - s0.get('failed_requests', 0),
            'prompt_tokens': s1.get('prompt_tokens', 0) - s0.get('prompt_tokens', 0),
            'completion_tokens': s1.get('completion_tokens', 0) - s0.get('completion_tokens', 0),
            'correct': correct,
            'num_rollouts_done': len(records),
            'start_ts': t0,
            'end_ts': t1,
        }
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)

        write_question_trees(args.run_outputs_dir, i, problem_id)
        export_results(args.run_outputs_dir)
        print('==> Question %d (id=%s): pred=%s gold=%s correct=%s error=%s (%.1fs)' % (i, problem_id, pred, gt_answer, correct, error, t1 - t0))

        stats = get_api_stats()
        with open(os.path.join(args.run_outputs_dir, 'intermediate_result.txt'), 'w') as f:
            f.write(f'Total calls: {generator.io.call_counter}, Avg calls: {generator.io.call_counter/num_tested:.2f}\n')
            f.write(f"Total tokens: {stats.get('prompt_tokens', 0) + stats.get('completion_tokens', 0)}\n")

    end_time = time.time()
    n = max(num_tested, 1)
    stats = get_api_stats()

    print(f'==> Total calls: {generator.io.call_counter}, Avg calls: {generator.io.call_counter/n:.2f}')
    print(f"==> Total tokens: {stats.get('prompt_tokens', 0) + stats.get('completion_tokens', 0)}")
    print(f'==> Total time: {end_time-start_time:.2f}s, Avg time: {(end_time-start_time)/n:.2f}s')

    with open(os.path.join(args.run_outputs_dir, 'final_result.txt'), 'w') as f:
        f.write(f'Total calls: {generator.io.call_counter}, Avg calls: {generator.io.call_counter/n:.2f}\n')
        f.write(f"Total tokens: {stats.get('prompt_tokens', 0) + stats.get('completion_tokens', 0)}\n")
        f.write(f'Total time: {end_time-start_time:.2f}s, Avg time: {(end_time-start_time)/n:.2f}s\n')

    summary = export_results(args.run_outputs_dir)
    print('==> Summary:', summary)


if __name__ == '__main__':
    #! -------------------------------- Arguments --------------------------------
    parser = get_parser()

    parser.add_argument('--num_rollouts', type=int, default=15)
    parser.add_argument(
        '--num_subquestions', type=int, default=3, help='Number of trials for proposing the next subquestion'
    )
    parser.add_argument('--num_votes', type=int, default=10)
    parser.add_argument('--max_depth_allowed', type=int, default=5)

    # output directory (used as-is, no timestamp subfolder); finished questions are skipped on re-run
    parser.add_argument('--output_dir', type=str, default=None)

    # MCTS
    parser.add_argument('--mcts_discount_factor', type=float, default=1.0)
    parser.add_argument('--mcts_exploration_weight', type=float, default=2.0)
    parser.add_argument('--mcts_weight_scheduler', choices=['exp', 'lin', 'const'], default='const')
    parser.add_argument('--mcts_num_last_votes', type=int, default=None)
    parser.add_argument('--save_tree', action='store_true')

    # Action1: Propose an one-step thought.
    parser.add_argument('--num_a1_steps', type=int, default=None)
    parser.add_argument('--disable_a1', action='store_true')

    # Paraphrasing
    parser.add_argument('--modify_prompts_for_rephrasing', action='store_true')
    parser.add_argument('--disable_a5', action='store_true')

    #! -------------------------- Used for selecting answer --------------------------
    parser.add_argument('--enable_potential_score', action='store_true')

    #! -------------------------------------------------------------------------------

    args = parser.parse_args()

    if args.mcts_num_last_votes is None:
        args.mcts_num_last_votes = 32

    if not args.disable_a1:
        if args.num_a1_steps is None:
            args.num_a1_steps = 3

    #! ----------------------------------------------------------------------------

    prompts_dir = os.path.join(args.prompts_root, args.dataset_name)

    args.fewshot_cot_prompt_path = os.path.join(prompts_dir, 'fewshot_cot', 'fewshot_cot_prompt.txt')
    args.fewshot_cot_config_path = os.path.join(prompts_dir, 'fewshot_cot', 'fewshot_cot_config.json')

    args.fewshot_ost_prompt_path = os.path.join(prompts_dir, 'fewshot_ost', 'fewshot_ost_prompt.txt')
    args.fewshot_ost_config_path = os.path.join(prompts_dir, 'fewshot_ost', 'fewshot_ost_config.json')

    args.decompose_template_path = os.path.join(prompts_dir, 'decompose', 'decompose_template.json')
    args.decompose_prompt_path = os.path.join(prompts_dir, 'decompose', 'decompose_prompt.txt')

    if not args.disable_a5:
        args.rephrasing_prompt_template_path = os.path.join(prompts_dir, 'rephrasing_prompt_template.txt')
        if args.modify_prompts_for_rephrasing:
            args.fewshot_cot_prompt_rephrased_path = os.path.join(
                prompts_dir, 'fewshot_cot', 'fewshot_cot_prompt_rephrased.txt'
            )
            args.fewshot_ost_prompt_rephrased_path = os.path.join(
                prompts_dir, 'fewshot_ost', 'fewshot_ost_prompt_rephrased.txt'
            )
            args.decompose_prompt_rephrased_path = os.path.join(
                prompts_dir, 'decompose', 'decompose_prompt_rephrased.txt'
            )
        else:
            args.fewshot_cot_prompt_rephrased_path = os.path.join(prompts_dir, 'fewshot_cot', 'fewshot_cot_prompt.txt')
            args.fewshot_ost_prompt_rephrased_path = os.path.join(prompts_dir, 'fewshot_ost', 'fewshot_ost_prompt.txt')
            args.decompose_prompt_rephrased_path = os.path.join(prompts_dir, 'decompose', 'decompose_prompt.txt')

    args = post_process_args(args)
    print(args)
    save_args(args)
    main(args)
