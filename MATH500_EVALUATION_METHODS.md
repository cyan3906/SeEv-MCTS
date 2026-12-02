# MATH500 答案评估方法规范

本文档统一 VReST 项目中 MATH500 生成结果的变量命名、预处理流程、判分方法和结果报告格式。所有实验（包括 MCTSv8 baseline、VPW 及后续方法）应遵循同一规范，以保证结果可直接比较。

## 1. 适用范围

- 数据集：MATH500。
- 生成结果：`generation.json`。
- 判分器：rStar 提供的 `latex_answer_check` 与 `metamath_utils.is_equiv`。
- 时间单位：秒。
- 评估对象：模型提取后的最终答案，不使用大模型作为裁判。

## 2. 统一输入变量

对 `generation.json` 中每一道题，统一使用以下变量：

| 变量 | 来源 | 类型 | 含义 |
|---|---|---|---|
| `item_id` | JSON 对象的 key | `str` | 题目唯一标识 |
| `prediction_raw` | `record["response"]` | `str` | 模型输出的最终答案 |
| `target_raw` | `record["extra_info"]["answer"]` | `str` | 标准答案 |
| `prediction` | 预处理后的 `prediction_raw` | `str` | 实际传入判分器的预测答案 |
| `target` | 预处理后的 `target_raw` | `str` | 实际传入判分器的标准答案 |
| `time_seconds` | `record["time"]` | `float \| null` | 该题推理耗时，单位为秒 |
| `failed` | 根据 `prediction` 判断 | `bool` | 是否为生成失败或空答案 |
| `latex_correct` | Latex checker 输出 | `bool` | Latex checker 是否判对 |
| `metamath_correct` | MetaMath 输出 | `bool` | MetaMath 是否判对 |
| `union_correct` | 两种判分结果的逻辑或 | `bool` | 任意一种方法判对即为正确 |

禁止使用含义不明确的 `answer1`、`answer2`、`pred`、`gt` 等变量作为最终评估文件中的字段名。

## 3. 公共预处理

两个判分器必须接收完全相同的 `prediction` 和 `target`。公共预处理只移除最外层数学定界符，不在判分器之外进行额外数学化简。

依次、重复移除以下成对定界符：

- `\(...\)`
- `\[...\]`
- `$$...$$`
- `$...$`

伪代码：

```python
prediction = clean_math_delimiters(prediction_raw)
target = clean_math_delimiters(target_raw)

failed = prediction in {"", "Failed to generate response!"}
```

如果 `failed is True`，则 `latex_correct`、`metamath_correct` 和 `union_correct` 均为 `False`。

## 4. Latex checker

### 4.1 调用

```python
from eval_src.toolkit_for_MATH.latex_answer_check import latex_answer_check

latex_correct = False if failed else bool(
    latex_answer_check(prediction, target)
)
```

当前调用使用判分器默认参数：

```python
split=None
extract_policy="flex"
eval_policy="aggressive"
```

由于 `split=None`，判分器不会从完整推理文本中重新抽取答案。因此 `prediction` 必须已经是生成流程提取出的最终答案。

### 4.2 判定流程

Latex checker 是确定性的混合判分器，按以下顺序判断：

1. 对答案进行字符串规范化。
2. 移除 `\boxed{...}` 等外部包装，但保留盒内内容。
3. 忽略部分空格、逗号和格式差异，尝试字面一致性比较。
4. 在 aggressive 模式下，对结构简单且只包含一个数值的答案进行数值抽取和比较。
5. 尝试将答案解析为整数或浮点数，并使用相对误差比较。
6. 尝试使用 SymPy 的 LaTeX/表达式解析器，并通过 `simplify(a - b) == 0` 判断符号等价。
7. 如果符号解析失败，再尝试数值近似比较。
8. 所有方法均无法确认相等时，返回 `False`。

数值近似比较主要使用约 `1e-3` 的相对容差。因此，该方法不仅接受格式相同的答案，也可能接受数学意义相同但写法不同的答案。

示例：

| `prediction` | `target` | 预期结果 | 原因 |
|---|---|---:|---|
| `\boxed{\frac{1}{2}}` | `\frac{1}{2}` | True | 移除 box 后一致 |
| `2/4` | `1/2` | True | 可通过数值或符号等价判断 |
| `x^2-1` | `(x-1)(x+1)` | True（解析成功时） | SymPy 化简后等价 |

### 4.3 特点与限制

- 优点：能够识别数值等价和一部分符号等价。
- 限制：结果依赖 SymPy 是否能够正确解析给定 LaTeX。
- 限制：`1e-3` 数值容差可能接受轻微近似误差。
- 限制：复杂集合、区间、分段表达式或非标准 LaTeX 可能无法正确解析。

## 5. MetaMath `is_equiv`

### 5.1 调用

```python
from eval_src.toolkit_for_MATH.metamath_utils import is_equiv

metamath_correct = False if failed else bool(
    is_equiv(prediction, target)
)
```

### 5.2 判定流程

这里的 MetaMath 是 rStar 中 `metamath_utils.is_equiv` 的函数名称，不是 MetaMath 定理证明器，也不执行通用符号推理。

它首先分别对 `prediction` 和 `target` 调用 `strip_string`，主要执行：

- 删除换行、空格和部分 LaTeX 间距符号。
- 将 `\\` 规范为 `\`。
- 将 `\tfrac`、`\dfrac` 统一为 `\frac`。
- 删除 `\left` 和 `\right`。
- 删除角度符号、百分号和部分右侧单位。
- 将短变量赋值前缀（例如 `x=`）移除。
- 将 `\sqrt3` 规范为 `\sqrt{3}`。
- 修复部分省略花括号的 `\frac` 表达式。
- 将简单的 `a/b` 规范为 `\frac{a}{b}`。
- 将精确字符串 `0.5` 特殊规范为 `\frac{1}{2}`。

完成规范化后，只进行精确字符串比较：

```python
metamath_correct = strip_string(prediction) == strip_string(target)
```

示例：

| `prediction` | `target` | 预期结果 | 原因 |
|---|---|---:|---|
| `0.5` | `\frac{1}{2}` | True | `0.5` 被特殊规范化 |
| `\dfrac{1}{2}` | `\frac{1}{2}` | True | `dfrac` 被统一为 `frac` |
| `2/4` | `1/2` | False | 规范化后仍是不同字符串 |
| `x^2-1` | `(x-1)(x+1)` | False | 不进行符号化简 |

### 5.3 特点与限制

- 优点：规则简单、确定、可重复，不依赖符号求解结果。
- 优点：能够吸收常见 LaTeX 表面格式差异。
- 限制：数学等价但规范化字符串不同的答案会被判错。
- 限制：名称中的 MetaMath 不代表使用了形式化证明。

## 6. 并集指标

统一定义：

```python
union_correct = latex_correct or metamath_correct
```

并集正确数不是两个方法正确数之和。同一道题如果被两个判分器同时判对，只计一次。

### 推荐报告方式

所有实验必须同时报告以下三项：

1. `latex_answer_check` 正确数和准确率。
2. `metamath_is_equiv` 正确数和准确率。
3. `union` 正确数和准确率。

为了与现有 MCTSv8 baseline 和 VPW 结果保持可比性，当前项目的主对比指标使用 `union`；同时必须保留 Latex checker 结果作为更偏数学等价判断的核心参考指标。

## 7. 异常处理

统一使用以下规则：

```python
try:
    latex_correct = False if failed else bool(
        latex_answer_check(prediction, target)
    )
    latex_grader_error = None
except Exception as exc:
    latex_correct = False
    latex_grader_error = repr(exc)

try:
    metamath_correct = False if failed else bool(
        is_equiv(prediction, target)
    )
    metamath_grader_error = None
except Exception as exc:
    metamath_correct = False
    metamath_grader_error = repr(exc)

union_correct = latex_correct or metamath_correct
```

评估报告必须统计：

- `total_items`
- `failed_responses`
- `missing_time`
- `latex_grader_errors`
- `metamath_grader_errors`
- `grader_disagreement_count`

其中：

```python
grader_disagreement = latex_correct != metamath_correct
```

## 8. 准确率与时间统计

对任一判分方法 `method_correct`：

```python
correct_count = sum(method_correct for item in items)
accuracy = correct_count / total_items
```

时间统计只纳入数值类型的 `time_seconds`，并至少报告：

- `count`
- `total_seconds`
- `total_hours`
- `mean_seconds`
- `median_seconds`
- `p75_seconds`
- `p90_seconds`
- `p95_seconds`
- `min_seconds`
- `max_seconds`
- `questions_per_hour`

公式：

```python
total_hours = total_seconds / 3600
questions_per_hour = 3600 / mean_seconds
```

注意：`total_seconds` 是每道题 `time_seconds` 的累计值。如果推理任务存在并行或批处理，它不一定等于实际墙钟运行时间。

## 9. 逐题输出字段

统一逐题评估输出至少包含：

```text
item_id
subject
level
prediction
target
latex_correct
metamath_correct
union_correct
answer_extract_status
failed
time_seconds
latex_grader_error
metamath_grader_error
```

对外共享的 CSV/JSON 不得只保存 `correct` 而不说明它来自哪一种判分方法。

## 10. 标准评估产物

每个实验的结果目录应保存：

```text
evaluation_latex_answer_check.json
evaluation_metamath_is_equiv.json
evaluation_union.json
evaluation_time.json
evaluation_items.csv
evaluation_manifest.json
```

`evaluation_manifest.json` 应明确记录：

- 输入的 `generation.json` 路径。
- 总题数。
- 每种判分方法的名称、正确数和准确率。
- 时间统计文件名。
- 逐题结果文件名。
- 两个判分器的分歧题数。

## 11. 当前实现来源

本规范对应服务器上的 rStar 实现：

```text
/home/jncsnlp4/SSD2/ZJJ/rStar/eval_src/toolkit_for_MATH/latex_answer_check.py
/home/jncsnlp4/SSD2/ZJJ/rStar/eval_src/toolkit_for_MATH/metamath_utils.py
```

如果上述实现发生修改，必须记录代码版本或提交哈希，并重新评估所有需要横向比较的实验，不能将不同版本判分器产生的结果直接比较。
