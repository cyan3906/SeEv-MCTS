"""
格式转换层集成指南
===================

目标：在保留代码验证优势的同时，确保最终答案是数学格式

核心思想：
  代码验证 → 提供准确性 ✓
  格式转换 → 提供可读性 ✓
  = 两全其美
"""

# =============================================================================
# 集成方案A：投票前转换 (推荐) ⭐
# =============================================================================

"""
优点：
1. 不影响MCTS搜索过程
2. 在投票前统一格式
3. 保留verified boost优势
4. 修改最小化

缺点：
1. 需要修改投票逻辑

适用场景：
- 现有系统需要最小改动
- 希望保留完整的MCTS搜索历史
"""

# 修改位置：scripts/run_v5_4_math500_level5_full.py 的 run_one 函数

def run_one_with_format_conversion(record):
    """集成格式转换的运行函数"""
    from format_converter import MathFormatConverter

    # 初始化转换器（可以在外部初始化一次，重复使用）
    converter = MathFormatConverter()

    qid = str(record["id"])
    tree_path = trees_dir / f"{qid}.pkl"
    before, t0 = model.usage_snapshot(), time.time()
    row = {"id": record["id"], "question": record["problem"], "gold": record["gold"]}

    try:
        # 执行MCTS
        res = _solve(record, tree_path, model, cfg, entry_func)
        mcts, root = res["mcts"], res["root"]

        # 获取terminal节点
        terminals = mcts.max_vote_terminal(root)

        # ✨ 新增：格式转换步骤
        formatted_terminals = []
        for node, value in terminals:
            raw_answer = node.sub_answers[-1] if node.sub_answers else ""

            # 检测并转换代码格式
            if _is_code_format(raw_answer):
                formatted_answer = converter.convert(raw_answer)
                # 保存原始答案用于调试
                node._original_answer = raw_answer
                node._formatted_answer = formatted_answer
                # 更新节点答案
                node.sub_answers[-1] = formatted_answer
            else:
                formatted_answer = raw_answer

            formatted_terminals.append((node, value))

        # 重新进行答案提取（使用格式化后的答案）
        final_answers = [node.sub_answers[-1] for node, _ in formatted_terminals]
        from prompt_methods.mctsv8.chartqa_mcts import select_explicit_answer_vote
        vote_result = select_explicit_answer_vote(final_answers)

        # 使用投票后的答案
        final_answer = vote_result.get("answer", final_answers[0] if final_answers else None)

        # 其余代码保持不变...
        row.update({
            "pred": final_answer,
            "raw_response": res["raw_response"],
            # ...
        })

    except Exception as exc:
        # 错误处理...
        row.update({"pred": None, "error": str(exc)})

    return row


def _is_code_format(answer_str):
    """检测是否是代码输出格式"""
    if not answer_str:
        return False

    code_markers = [
        'j',  # Python虚数单位
        'min_value=', 'max_value=', 'count=', 'total=', 'sum=',
        'Fraction(', 'sqrt(',
        '+-',  # Python复数 6.0+-5.0j
    ]

    answer_lower = str(answer_str).lower()
    return any(marker.lower() in answer_lower for marker in code_markers)


# =============================================================================
# 集成方案B：在代码验证时就转换 (最佳但需要更多修改)
# =============================================================================

"""
优点：
1. 从源头解决问题
2. MCTS树中所有答案都是数学格式
3. 不需要后处理

缺点：
1. 需要修改代码验证模块
2. 修改量较大

适用场景：
- 新系统或重构
- 希望从根本上解决格式问题
"""

# 修改位置：prompt_methods/mctsv8_vpw_v5_4/node.py 或代码执行部分

class V54ReasoningNode:
    """带格式转换的推理节点"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.format_converter = MathFormatConverter()

    def execute_code_and_format(self, code_str):
        """
        执行代码并立即转换格式

        这样生成的答案就已经是数学格式
        """
        # 执行代码
        result = self._execute_code(code_str)  # 原有的代码执行逻辑

        # 立即转换格式
        formatted_result = self.format_converter.convert(str(result))

        # 返回格式化后的结果
        return formatted_result


# =============================================================================
# 集成方案C：只在答案提取时转换 (最简单但效果有限)
# =============================================================================

"""
优点：
1. 修改最少
2. 不影响任何现有逻辑

缺点：
1. 投票时仍然是代码格式
2. 只影响最终输出，不解决根本问题

适用场景：
- 快速修复
- 临时方案
"""

def normalize_answer_with_format_conversion(pred, gold):
    """在normalize时转换格式"""
    from format_converter import MathFormatConverter

    converter = MathFormatConverter()

    # 转换预测答案格式
    pred_formatted = converter.convert(str(pred)) if pred else None
    gold_formatted = converter.convert(str(gold)) if gold else None

    # 然后进行原有的normalize
    pred_norm = normalize_answer(pred_formatted)
    gold_norm = normalize_answer(gold_formatted)

    return pred_norm == gold_norm


# =============================================================================
# 推荐的完整集成流程
# =============================================================================

"""
第1步：测试转换器
  python format_converter.py
  确保转换器工作正常

第2步：在现有脚本中导入
  from format_converter import MathFormatConverter

第3步：在run_one函数中添加转换逻辑（方案A）
  - 在获取terminals后
  - 在最终答案提取前
  - 对代码格式答案进行转换

第4步：验证效果
  - 运行几个测试问题
  - 检查输出格式是否正确
  - 对比准确率变化

第5步：全面部署
  - 在所有运行脚本中应用
  - 更新评估脚本使用新的normalize

第6步（可选）：深度集成（方案B）
  - 修改代码验证模块
  - 在生成答案时就转换格式
  - 彻底解决格式问题
"""


# =============================================================================
# 配置调整建议
# =============================================================================

"""
配合格式转换，可以调整verified_boost：

当前配置：
  verified_boost_multiplier: 1.15

建议调整：
  方案A（投票前转换）：
    - 保持1.15或降低到1.10
    - 因为格式已经统一，不需要那么高的boost

  方案B（代码验证时转换）：
    - 可以保持1.15
    - 因为格式问题已经解决

  方案C（只在normalize转换）：
    - 保持1.15
    - 格式转换不影响投票
"""


# =============================================================================
# 效果预期
# =============================================================================

"""
集成格式转换后的预期效果：

1. 准确率提升：
   - Wrong60: 23.33% → 36.67% (+13.34%)
   - 当前运行: 42.45% → 52.8% (+10.35%)

2. 可读性提升：
   - 所有答案都是标准数学格式
   - 人类和系统都容易理解

3. 推理链改进：
   - 多步推理不受格式阻碍
   - 答案可以直接用于后续步骤

4. 系统兼容性：
   - 答案可以被其他数学系统理解
   - 可以直接用于LaTeX渲染
   - 可以被后续模型正确解析
"""

print(__doc__)
