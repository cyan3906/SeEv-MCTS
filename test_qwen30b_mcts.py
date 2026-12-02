#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
最小测试案例：直接调用MCTS看哪里失败了
"""
import sys
sys.path.insert(0, 'D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev')

from mllms.qwen30b_model import Qwen30B_Model
from omegaconf import OmegaConf
import json

# 1. 初始化模型
print("=" * 60)
print("1. 初始化 Qwen30B_Model")
print("=" * 60)

cfg = OmegaConf.load('configs/llm/qwen30b.yaml')
model = Qwen30B_Model(cfg)
print("[OK] Model initialized successfully")
print(f"   API URL: {model.api_url}")
print(f"   Model ID: {model.model_id}")

# 2. 测试简单生成
print("\n" + "=" * 60)
print("2. 测试简单数学问题")
print("=" * 60)

test_msg = [{
    'role': 'user',
    'content': 'What is 15 + 27? Give the final answer as: The answer is X.'
}]

resp = model.get_response(test_msg, n=1)
print("Generated response:")
safe_text = resp['response'][0].encode('ascii', 'ignore').decode('ascii') if resp.get('response') else "[ERROR] No response"
print(safe_text)

# 3. 测试AIME风格的题目
print("\n" + "=" * 60)
print("3. 测试AIME风格题目")
print("=" * 60)

aime_msg = [{
    'role': 'user',
    'content': '''Solve this problem step by step:

If x + y = 10 and x - y = 4, what is x?

Think through it carefully and give your final answer as a single integer.'''
}]

resp2 = model.get_response(aime_msg, n=3)  # 生成3个候选
print(f"Generated {len(resp2['response'])} candidate answers")
for i, r in enumerate(resp2['response'], 1):
    # 避免编码问题，只打印ASCII字符
    safe_text = r.encode('ascii', 'ignore').decode('ascii')
    print(f"\nCandidate {i} (first 200 chars):")
    print(safe_text[:200])

# 4. 测试reward评估（yes/no判断）
print("\n" + "=" * 60)
print("4. 测试 reward 评估")
print("=" * 60)

reward_msg = [{
    'role': 'user',
    'content': 'Is the answer 7 correct for the equation x + y = 10, x - y = 4? Answer only Yes or No.'
}]

reward_resp = model.get_reward([reward_msg])
print("Reward响应:")
print(f"  yes_prob: {reward_resp.get('yes_prob', 'N/A')}")
print(f"  no_prob: {reward_resp.get('no_prob', 'N/A')}")

# 5. 加载完整的MCTS prompt配置
print("\n" + "=" * 60)
print("5. 加载 MCTS 配置")
print("=" * 60)

mcts_cfg = OmegaConf.load('configs/prompt_method/mctsv8_vpw_v5_2.yaml')
print(f"[OK] MCTS rollouts: {mcts_cfg.mcts_rollouts}")
print(f"[OK] Tree width: {mcts_cfg.tree_width}")
print(f"[OK] Normal tree width: {mcts_cfg.normal_tree_width}")

print("\n" + "=" * 60)
print("[OK] Basic tests completed")
print("=" * 60)
print("\n下一步：运行完整的MCTS流程测试一道题")
