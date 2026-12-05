"""
集成方案：在MCTS答案投票时应用格式转换

插入位置：答案提取和投票阶段
目标：让代码验证的答案转换为数学格式后再投票
"""

def integrated_answer_extraction(mcts, root, converter):
    """
    集成格式转换的答案提取

    流程：
    1. 收集所有terminal节点的答案
    2. 对每个答案检测是否是代码输出格式
    3. 如果是，转换为数学格式
    4. 使用转换后的答案进行投票
    """
    terminal_nodes = mcts.get_terminal_nodes(root)

    formatted_answers = []

    for node in terminal_nodes:
        raw_answer = node.sub_answers[-1] if node.sub_answers else None

        if not raw_answer:
            continue

        # 检测是否是代码输出格式
        if is_code_format(raw_answer):
            # 转换为数学格式
            math_format = converter.convert(raw_answer)

            # 保留原始答案作为备注
            node.original_answer = raw_answer
            node.formatted_answer = math_format

            # 使用数学格式进行投票
            formatted_answers.append((node, math_format))

            print(f"[Format Conversion]")
            print(f"  Original: {raw_answer}")
            print(f"  Formatted: {math_format}")
        else:
            # 非代码格式，直接使用
            formatted_answers.append((node, raw_answer))

    return formatted_answers


def is_code_format(answer_str):
    """
    检测答案是否是代码输出格式

    特征：
    - 包含Python虚数单位 j
    - 包含变量赋值 w=, x=, min_value=等
    - 包含Python函数 sqrt(), Fraction()
    """
    code_markers = [
        'j',  # Python虚数
        'min_value=', 'max_value=', 'count=', 'total=',  # 描述性前缀
        'Fraction(', 'sqrt(',  # Python函数
        '+-',  # Python复数格式特征
    ]

    answer_lower = str(answer_str).lower()
    return any(marker.lower() in answer_lower for marker in code_markers)


# =============================================================================
# 修改位置示例
# =============================================================================

# 原始代码 (在 scripts/run_v5_4_math500_level5_full.py 或类似文件)
def run_one(record):
    # ... MCTS执行 ...
    res = _solve(record, tree_path, model, cfg, entry_func)
    mcts, root = res["mcts"], res["root"]

    # 原始：直接获取terminal节点
    terminals = mcts.max_vote_terminal(root)

    # 新方案：先格式转换，再投票
    # from format_converter import MathFormatConverter
    # converter = MathFormatConverter()
    # formatted_terminals = []
    #
    # for node, value in terminals:
    #     raw_answer = node.sub_answers[-1]
    #     if is_code_format(raw_answer):
    #         formatted_answer = converter.convert(raw_answer)
    #         # 更新节点的答案
    #         node.formatted_answer = formatted_answer
    #         formatted_terminals.append((node, value))
    #     else:
    #         formatted_terminals.append((node, value))
    #
    # # 使用格式化后的答案
    # final_answer = formatted_terminals[0][0].formatted_answer

    final_answer = res["response"]
    # ...
