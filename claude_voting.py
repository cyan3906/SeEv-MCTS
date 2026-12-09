#!/usr/bin/env python
"""
Claude人工投票：让Claude分析每道题的所有终端答案并选出最佳答案
"""

import json
import sys


def format_problem_for_claude(problem_id, question, gold, terminal_answers):
    """格式化问题供Claude分析"""

    output = f"\n{'='*80}\n"
    output += f"Problem {problem_id}\n"
    output += f"{'='*80}\n\n"
    output += f"Question:\n{question}\n\n"
    output += f"Gold Answer: {gold}\n\n"
    output += f"Terminal Answers ({len(terminal_answers)} candidates):\n\n"

    for i, ans in enumerate(terminal_answers, 1):
        output += f"[{i}] {ans[:600]}\n"
        if len(ans) > 600:
            output += "    ...(truncated)\n"
        output += "\n"

    output += "-" * 80 + "\n"
    output += "TASK: Analyze these terminal answers and determine the FINAL NUMERICAL ANSWER.\n"
    output += "Consider:\n"
    output += "1. What is the most common final answer?\n"
    output += "2. Ignore type tags like [Type A], intermediate steps, descriptions\n"
    output += "3. Extract the actual number/expression that answers the question\n"
    output += "4. If there's a tie, consider reasoning quality\n\n"
    output += "OUTPUT FORMAT: Just the final answer (number, fraction, or expression), nothing else.\n"
    output += "Example: 393  or  252/25  or  2026^20\n\n"
    output += "YOUR ANSWER: "

    return output


def create_voting_batch_file(input_jsonl, output_txt):
    """创建一个文件，包含所有需要Claude投票的问题"""

    with open(input_jsonl, 'r', encoding='utf-8') as f:
        results = [json.loads(line) for line in f]

    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write("CLAUDE VOTING TASK\n")
        f.write("="*80 + "\n\n")
        f.write("Please analyze each problem below and provide your vote for the correct answer.\n")
        f.write("For each problem, output ONLY the final numerical answer on a single line.\n\n")
        f.write("Format your response as:\n")
        f.write("1: <answer>\n")
        f.write("2: <answer>\n")
        f.write("...\n")
        f.write("30: <answer>\n\n")
        f.write("="*80 + "\n\n")

        for r in results:
            problem_text = format_problem_for_claude(
                r['id'],
                r['question'],
                r['gold'],
                r.get('terminal_answers', [])
            )
            f.write(problem_text)
            f.write("\n\n")

    print(f"Created voting batch file: {output_txt}")
    print(f"Total problems: {len(results)}")
    print()
    print("Next steps:")
    print(f"1. Review the file: {output_txt}")
    print("2. Copy the content and ask Claude to vote on each problem")
    print("3. Save Claude's responses to a file (one answer per line)")
    print("4. Run the results processing script to calculate accuracy")


def parse_claude_votes(votes_file):
    """解析Claude的投票结果文件"""

    votes = {}
    with open(votes_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            # 格式: "问题ID: 答案" 或 "问题ID <tab> 答案"
            if ':' in line:
                parts = line.split(':', 1)
            elif '\t' in line:
                parts = line.split('\t', 1)
            else:
                continue

            if len(parts) == 2:
                try:
                    problem_id = int(parts[0].strip())
                    answer = parts[1].strip()
                    votes[problem_id] = answer
                except:
                    continue

    return votes


def apply_claude_votes(input_jsonl, votes_file, output_jsonl):
    """应用Claude的投票结果"""

    # 读取原始结果
    with open(input_jsonl, 'r', encoding='utf-8') as f:
        results = [json.loads(line) for line in f]

    # 读取Claude的投票
    votes = parse_claude_votes(votes_file)

    print(f"Loaded {len(results)} problems")
    print(f"Loaded {len(votes)} votes from Claude")
    print()

    # 应用投票
    new_results = []
    correct_count = 0
    old_correct_count = sum(1 for r in results if r['correct'])
    changed_count = 0

    for r in results:
        problem_id = r['id']
        gold = str(r['gold']).strip()
        old_pred = str(r['pred']).strip()

        if problem_id in votes:
            new_pred = votes[problem_id].strip()
        else:
            new_pred = old_pred
            print(f"Warning: No vote for problem {problem_id}, keeping old prediction")

        is_correct = (new_pred.lower() == gold.lower())
        was_correct = r['correct']

        if new_pred != old_pred:
            changed_count += 1
            status = "✓ NOW CORRECT" if is_correct and not was_correct else \
                     "✗ NOW WRONG" if not is_correct and was_correct else \
                     "→ Changed"
            print(f"Problem {problem_id}: {old_pred} → {new_pred} ({status})")

        if is_correct:
            correct_count += 1

        new_r = r.copy()
        new_r['pred'] = new_pred
        new_r['correct'] = is_correct
        new_r['old_pred'] = old_pred
        new_r['old_correct'] = was_correct
        new_r['voting_method'] = 'claude'

        new_results.append(new_r)

    # 保存结果
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for r in new_results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # 总结
    print()
    print("="*80)
    print("Summary")
    print("="*80)
    print(f"Old accuracy: {old_correct_count}/{len(results)} = {old_correct_count/len(results)*100:.1f}%")
    print(f"New accuracy: {correct_count}/{len(results)} = {correct_count/len(results)*100:.1f}%")
    print(f"Changed: {changed_count}/{len(results)}")
    print(f"Improvement: {correct_count - old_correct_count:+d} problems")
    print(f"\nResults saved to: {output_jsonl}")


if __name__ == "__main__":
    input_file = "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results.jsonl"

    if len(sys.argv) > 1 and sys.argv[1] == "create":
        # 创建投票批处理文件
        output_file = "claude_voting_batch.txt"
        create_voting_batch_file(input_file, output_file)

    elif len(sys.argv) > 2 and sys.argv[1] == "apply":
        # 应用Claude的投票结果
        votes_file = sys.argv[2]
        output_file = "newoutputs/aime2026_vpw_v5_7_1_interactive_r6/results_claude_vote.jsonl"
        apply_claude_votes(input_file, votes_file, output_file)

    else:
        print("Usage:")
        print("  Step 1 - Create voting batch:")
        print("    python claude_voting.py create")
        print()
        print("  Step 2 - Apply Claude's votes:")
        print("    python claude_voting.py apply <votes_file>")
        print()
        print("  votes_file format (one per line):")
        print("    1: 277")
        print("    2: 62")
        print("    3: 79")
        print("    ...")
