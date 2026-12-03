#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
直接测试Qwen30B生成的实际格式
"""
import sys
sys.path.insert(0, 'D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev')

from mllms.qwen30b_model import Qwen30B_Model
from omegaconf import OmegaConf

# 加载配置
cfg = OmegaConf.load('configs/llm/qwen30b.yaml')
model = Qwen30B_Model(cfg)

print("=" * 70)
print("测试 Qwen30B 实际生成格式")
print("=" * 70)

# v5_2 风格的prompt（带例子）
v5_2_prompt = """Given a question, please decompose it into sub-questions. For each sub-question, please answer it in a complete sentence, ending with "The answer is". When the original question is answerable, please start the sub-question with "Now we can answer the question:"

**Output Example:**

**Question:** Four years ago, Kody was only half as old as Mohamed. If Mohamed is currently twice as 30 years old, how old is Kody?

Sub-question 1: How old is Mohamed?
Answer 1: He is currently 30 * 2 = 60 years old. The answer is 60.

Sub-question 2: How old was Mohamed four years ago?
Answer 2: Four years ago, he must have been 60 - 4 = 56 years old. The answer is 56.

Sub-question 3: How old is Kody four years ago?
Answer 3: Four years ago, Kody was half as old as Mohamed. So Kody was 56 / 2 = 28 years old. The answer is 28.

Sub-question 4: How old is Kody now?
Answer 4: Kody is 28 + 4 = 32 years old. The answer is 32.

Sub-question 5: Now we can answer the question: How old is Kody?
Answer 5: Kody is currently 32 years old. The final answer is 32.


**Now solve this question:**

**Question:** If x + y = 10 and x - y = 4, what is x?
"""

print("\n测试 1: v5_2 风格 prompt (有例子)")
print("-" * 70)

messages = [{"role": "user", "content": v5_2_prompt}]
response = model.get_response(messages, n=1)

print("Qwen30B 生成的内容:")
print("=" * 70)
print(response['response'][0])
print("=" * 70)

# 检查是否包含需要的标记
text = response['response'][0]
print("\n格式检查:")
print(f"包含 'Sub-question 1:' ? {('Sub-question 1:' in text)}")
print(f"包含 'Answer 1:' ? {('Answer 1:' in text)}")
print(f"包含 'The answer is' ? {('The answer is' in text.lower())}")
print(f"包含 'The final answer is' ? {('The final answer is' in text.lower())}")

print("\n" + "=" * 70)
print("测试完成！")
