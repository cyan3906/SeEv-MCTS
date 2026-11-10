# MCTSv8 VPW 重评分方法实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**目标：** 新增独立的 `mctsv8_vpw_rescoring` 方法，每个候选只用一个统一评分提示词，经10次采样同时得到三个子问题维度分数和子答案正确性分数，并将三个维度持久化到节点和树审计中。

**架构：** 新包拥有独立的提示词、统一评分解析、节点类型和 forward 入口；复用旧 `mctsv8_vpw` 的候选生成函数、`VPWMCTS` 和阶段策略。旧 `mctsv8_vpw` 不作行为修改，`mllms/base_models.py` 通过精确方法名选择新入口。

**技术栈：** Python、pytest、Hydra/OmegaConf、vLLM 模型批量接口、pickle。

**设计文档：** `docs/superpowers/specs/2026-11-10-mctsv8-vpw-rescoring-design.md`

## 全局约束

- 方法名严格为 `mctsv8_vpw_rescoring`，`return_num` 严格为10。
- 每个候选只能构造一个统一评分提示词；每条回复包含 `relevance`、`non_redundancy`、`progress`、`answer_correctness` 四项 Yes/No。
- 综合子问题分严格为 `0.4 * relevance + 0.4 * progress + 0.2 * non_redundancy`。
- 最终问题的三个子问题维度和综合分固定为 `1.0`，子答案分仍来自同一组10条回复中的 `answer_correctness`。
- 搜索奖励公式继续为 `sqrt(sub_question_reward * sub_answer_reward)`。
- 不修改旧 `mctsv8_vpw` 的评分逻辑和 checkpoint 类型。
- 远程工作区已有无关修改；每次暂存和提交只能包含本计划明确列出的文件。

## 重点审查风险

- 模型输出带 Markdown 代码围栏、额外文字或缺少单个键时，应只影响对应评分项；Task 1 添加解析测试。
- 模型返回的候选组数量与输入消息数量不一致时，应明确报错；Task 1 添加批量数量测试。
- 提前出现 `Now we can answer` 的候选也必须按现有终止语义处理；Task 1 和 Task 2 添加测试。
- 纯文本与多模态消息结构不同，但统一提示词内容必须一致；Task 1 添加两种配置测试。
- 用新方法恢复旧类型 checkpoint 时不能静默混用评分逻辑；Task 2 添加类型保护测试。

---

### Task 1：统一评分提示词、四项解析和批量评分

**文件：**
- 新建：`prompt_methods/mctsv8_vpw_rescoring/prompts.py`
- 新建：`prompt_methods/mctsv8_vpw_rescoring/generation.py`
- 新建：`tests/test_mctsv8_vpw_rescoring_generation.py`

**接口：**
- 输入：旧 VPW 的候选列表 `list[tuple[str, str]]`，完整历史，`cfg`、`model`、`image_url`。
- 输出：`build_rescoring_messages(...) -> list[dict]`；`parse_rescoring_response(text: str) -> dict[str, bool]`；`aggregate_rescoring_responses(responses: list[str], is_terminal: bool) -> dict[str, float]`；`score_candidates_batch(...) -> list[dict[str, float | bool]]`。

- [ ] **Step 1：编写失败测试，固定完整上下文和单提示词行为**

测试 `test_rescoring_message_contains_full_history_and_current_pair`，断言消息包含原始问题、全部历史子问题/子答案、当前候选子问题和当前候选子答案；测试 `test_one_rescoring_message_is_created_per_candidate`，断言三个候选只产生三条评分消息，而不是六条。

- [ ] **Step 2：运行测试并确认因新模块不存在而失败**

运行：`python -m pytest tests/test_mctsv8_vpw_rescoring_generation.py -q --tb=short`

预期：导入 `prompt_methods.mctsv8_vpw_rescoring` 失败。

- [ ] **Step 3：实现统一提示词和消息构造**

在 `prompts.py` 定义只允许输出四项 Yes/No 的结构化提示词；在 `generation.py` 实现：

```python
def build_rescoring_messages(
    cfg, image_url, question, sub_questions, sub_answers,
    curr_sub_question, curr_sub_answer,
): ...
```

使用现有 `generate_message` 保持文本和多模态消息构造规则。

- [ ] **Step 4：运行上下文测试并确认通过**

运行：`python -m pytest tests/test_mctsv8_vpw_rescoring_generation.py -q --tb=short`

预期：上下文和单消息测试通过。

- [ ] **Step 5：编写失败测试，固定四项解析、10次平均和权重**

增加测试：

- `test_ten_unified_responses_produce_four_independent_scores`
- `test_weighted_subquestion_reward_uses_040402_formula`
- `test_malformed_one_field_does_not_corrupt_other_fields`
- `test_json_code_fence_and_extra_text_are_parsed`
- `test_terminal_candidate_forces_question_dimensions_to_one`

断言10条回复分别形成0.1粒度分数；最终候选只强制前三项和综合分为1，`sub_answer_reward` 仍按 `answer_correctness` 的 Yes 数除以10。

- [ ] **Step 6：实现解析与聚合**

实现：

```python
def parse_rescoring_response(text: str) -> dict[str, bool]: ...
def aggregate_rescoring_responses(
    responses: list[str], is_terminal: bool
) -> dict[str, float]: ...
```

解析时只接受四个固定键和不区分大小写的 Yes；缺失或非法项按本次无 Yes 票处理，分母固定为10。

- [ ] **Step 7：编写失败测试，固定一次批量生成**

增加 `test_score_candidates_uses_one_batch_with_ten_samples` 和 `test_batch_response_count_mismatch_raises`。FakeModel 必须断言仅调用一次 `get_response_batch(messages_batch, n=10, continue_final_message=False)`；返回组数量不匹配时断言抛出 `ValueError`。

- [ ] **Step 8：实现候选批量评分**

实现：

```python
def score_candidates_batch(
    cfg, image_url, model, question, sub_questions, sub_answers, candidates
) -> list[dict[str, float | bool]]: ...
```

按 `reward_prompt_batch_size` 分块；每个候选一个消息、每个消息10条回复；使用 `is_terminal_question` 决定是否固定前三项为1；保留候选原顺序。

- [ ] **Step 9：运行 Task 1 测试**

运行：`python -m pytest tests/test_mctsv8_vpw_rescoring_generation.py -q --tb=short`

预期：全部通过。

- [ ] **Step 10：提交 Task 1**

```bash
git add prompt_methods/mctsv8_vpw_rescoring/prompts.py prompt_methods/mctsv8_vpw_rescoring/generation.py tests/test_mctsv8_vpw_rescoring_generation.py
git commit -m "feat: add unified VPW rescoring"
```

### Task 2：新节点类型、字段持久化和 forward

**文件：**
- 新建：`prompt_methods/mctsv8_vpw_rescoring/__init__.py`
- 新建：`prompt_methods/mctsv8_vpw_rescoring/chartqa_mcts.py`
- 新建：`tests/test_mctsv8_vpw_rescoring_mcts.py`

**接口：**
- 使用 Task 1 的 `score_candidates_batch(...)`。
- 产出 `RescoringVPWReasoningNode` 和 `mcts_forward_vpw_rescoring(...)`，返回结构与旧 `mcts_forward_vpw(...)` 兼容。

- [ ] **Step 1：编写失败测试，固定节点字段和奖励公式**

测试 `test_rescoring_node_keeps_dimension_scores`、`test_search_reward_uses_combined_question_and_answer_scores`、`test_terminal_node_keeps_forced_one_scores`，断言节点保存三个维度、综合分、答案分和 `_search_reward`。

- [ ] **Step 2：运行节点测试并确认失败**

运行：`python -m pytest tests/test_mctsv8_vpw_rescoring_mcts.py -q --tb=short`

预期：新节点类不存在。

- [ ] **Step 3：实现节点构造和扩展**

实现 `RescoringVPWReasoningNode`，继承旧 `VPWReasoningNode`，复用 `generate_normal_candidates`、`generate_diverse_candidates`、`get_stage_policy`，覆盖 `_child_node`、`_build_child` 和 `_get_children`，确保新扩展只调用 Task 1 的统一评分函数。

- [ ] **Step 4：运行节点奖励测试并确认通过**

运行：`python -m pytest tests/test_mctsv8_vpw_rescoring_mcts.py -q --tb=short`

预期：字段和奖励公式测试通过。

- [ ] **Step 5：编写失败测试，固定 pickle 和树审计字段**

增加 `test_pickle_state_contains_all_dimension_scores`、`test_tree_audit_contains_dimension_scores_for_normal_reserve_and_terminal_nodes`，并验证最终节点三个字段均为1.0。

- [ ] **Step 6：实现序列化和审计输出**

覆盖 `__getstate__`；实现新方法专属 `_tree_audit`，输出 `relevance_reward`、`progress_reward`、`non_redundancy_reward`、`sub_question_reward`、`sub_answer_reward` 以及旧 VPW 审计字段。

- [ ] **Step 7：编写失败测试，固定 forward 和 checkpoint 类型保护**

增加 `test_forward_returns_compatible_vote_structure` 和 `test_resume_rejects_non_rescoring_root`，避免新方法静默加载旧 VPW root。

- [ ] **Step 8：实现 `mcts_forward_vpw_rescoring`**

签名与旧 forward 一致：

```python
def mcts_forward_vpw_rescoring(
    query, img_path, is_pkl, tree_save_path, model,
    cfg=None, embedding_model=None,
): ...
```

复用 `VPWMCTS` 和最终答案投票逻辑；新运行创建 `RescoringVPWReasoningNode` root，恢复运行验证 root 类型。

- [ ] **Step 9：运行 Task 2 测试和旧 VPW MCTS 回归测试**

运行：`python -m pytest tests/test_mctsv8_vpw_rescoring_mcts.py tests/test_mctsv8_vpw_mcts.py tests/test_mctsv8_vpw_policy.py -q --tb=short`

预期：全部通过。

- [ ] **Step 10：提交 Task 2**

```bash
git add prompt_methods/mctsv8_vpw_rescoring/__init__.py prompt_methods/mctsv8_vpw_rescoring/chartqa_mcts.py tests/test_mctsv8_vpw_rescoring_mcts.py
git commit -m "feat: add rescoring VPW node and forward"
```

### Task 3：Hydra 配置和精确方法分发

**文件：**
- 新建：`configs/prompt_method/mctsv8_vpw_rescoring.yaml`
- 修改：`mllms/base_models.py`
- 新建：`tests/test_mctsv8_vpw_rescoring_dispatch.py`

**接口：**
- 使用 Task 2 的 `mcts_forward_vpw_rescoring(...)`。
- 产出可组合配置 `prompt_method=mctsv8_vpw_rescoring` 和 `Model.get_response` 精确分发。

- [ ] **Step 1：编写失败测试，固定配置内容和分发隔离**

测试 `test_rescoring_hydra_config_matches_vpw_search_policy`、`test_rescoring_dispatch_calls_new_forward`、`test_legacy_vpw_dispatch_remains_unchanged`，断言 `return_num == 10`、rollout/宽度/阈值与旧 VPW 一致，并分别命中新旧 forward。

- [ ] **Step 2：运行测试并确认失败**

运行：`python -m pytest tests/test_mctsv8_vpw_rescoring_dispatch.py -q --tb=short`

预期：配置或新分发入口不存在。

- [ ] **Step 3：新增配置并修改精确分发**

复制旧 VPW 配置参数到新 YAML，只修改 `name` 和说明；在 `mllms/base_models.py` 导入新 forward，并在宽泛 `mctsv8*` 分支之前加入 `name == "mctsv8_vpw_rescoring"` 的精确分支。

- [ ] **Step 4：运行新旧分发测试**

运行：`python -m pytest tests/test_mctsv8_vpw_rescoring_dispatch.py tests/test_mctsv8_vpw_dispatch.py -q --tb=short`

预期：全部通过。

- [ ] **Step 5：提交 Task 3**

```bash
git add configs/prompt_method/mctsv8_vpw_rescoring.yaml mllms/base_models.py tests/test_mctsv8_vpw_rescoring_dispatch.py
git commit -m "feat: register VPW rescoring method"
```

### Task 4：回归验证和设计一致性检查

**文件：**
- 修改：`docs/superpowers/specs/2026-11-10-mctsv8-vpw-rescoring-design.md`
- 新建：`docs/superpowers/plans/2026-11-10-mctsv8-vpw-rescoring.md`

**接口：**
- 使用 Tasks 1–3 的完整新方法。
- 产出经过验证且文档一致的新旧方法。

- [ ] **Step 1：运行全部相关测试**

运行：

```bash
python -m pytest \
  tests/test_mctsv8_vpw_rescoring_generation.py \
  tests/test_mctsv8_vpw_rescoring_mcts.py \
  tests/test_mctsv8_vpw_rescoring_dispatch.py \
  tests/test_mctsv8_vpw_generation.py \
  tests/test_mctsv8_vpw_mcts.py \
  tests/test_mctsv8_vpw_policy.py \
  tests/test_mctsv8_vpw_dispatch.py \
  tests/test_math500_vpw.py \
  -q --tb=short
```

预期：全部通过。

- [ ] **Step 2：运行语法编译检查**

运行：

```bash
python -m compileall -q \
  prompt_methods/mctsv8_vpw_rescoring \
  mllms/base_models.py
```

预期：退出码为0且没有语法错误。

- [ ] **Step 3：核对实际改动范围**

运行：`git status --short` 和 `git diff --stat HEAD~3..HEAD`，确认只包含新方法、精确分发、测试和本设计/计划文档，不包含已有无关修改。

- [ ] **Step 4：提交文档**

```bash
git add docs/superpowers/specs/2026-11-10-mctsv8-vpw-rescoring-design.md docs/superpowers/plans/2026-11-10-mctsv8-vpw-rescoring.md
git commit -m "docs: define VPW rescoring implementation"
```
