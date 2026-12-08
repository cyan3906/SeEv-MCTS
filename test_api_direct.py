#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
直接测试 xop3qwen30b API 是否可用
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from omegaconf import OmegaConf
from mllms.base_models import Model

print("=" * 80)
print(">>> 测试 xop3qwen30b API 连接")
print("=" * 80)
print()

# 创建最小配置
cfg = OmegaConf.create({
    "llm": {
        "name": "qwen30b",
        "text_only": True,
        "call_method": "api",
        "api_model": "xop3qwen30b",
        "temperature": 0.7,
        "top_p": 0.95,
        "max_output_len": 100,
        "max_workers": 1,
        "timeout": 10,  # 短超时，快速测试
        "retries": 1,
        "max_concurrency": 1,
        "max_rps": 0
    },
    "mode": "generate",
    "output_dir": ".",
    "prompt_method": {"name": "test"},
    "embedding_model_path": "none",
    "reward_method": "self_consistency"
})

print("测试配置：")
print(f"  API: xop3qwen30b")
print(f"  Timeout: 10 秒")
print(f"  Retries: 1")
print()

try:
    print("正在初始化模型...")
    model = Model(cfg)
    print("[OK] 模型初始化成功")
    print()

    print("正在发送测试请求...")
    messages = [{"role": "user", "content": "1+1=?"}]

    import time
    start = time.time()
    response = model.get_response_batch([messages], n=1, continue_final_message=False)
    elapsed = time.time() - start

    print("[OK] API 响应成功！耗时: {:.2f} 秒".format(elapsed))
    print("响应内容: {}".format(response))
    print()
    print("=" * 80)
    print(">>> API 可用！v5.7 的问题可能在其他地方")
    print("=" * 80)

except Exception as e:
    import traceback
    print()
    print("=" * 80)
    print(">>> API 调用失败！")
    print("=" * 80)
    print(f"错误类型: {type(e).__name__}")
    print(f"错误信息: {e}")
    print()
    print("详细堆栈：")
    traceback.print_exc()
    print()
    print("=" * 80)
    print(">>> 结论：API 配置有问题，需要修复")
    print("=" * 80)
    sys.exit(1)
