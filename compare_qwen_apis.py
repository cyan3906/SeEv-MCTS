#!/usr/bin/env python3
"""
对比测试两个 Qwen API 是否是同一个模型
"""

import os
import sys
import requests
from pathlib import Path

def load_env():
    """加载 .env 文件"""
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        print(f"[ERROR] .env file not found: {env_path}")
        return False

    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ[key.strip()] = value.strip()
    return True

def call_api(api_name, api_key, api_url, model, test_question):
    """调用 API 并返回结果"""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    data = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": test_question
            }
        ],
        "temperature": 0.1,  # 低温度，让回答更确定性
        "max_tokens": 200
    }

    print(f"\n[INFO] Testing {api_name}...")
    print(f"       API URL: {api_url}")
    print(f"       Model: {model}")

    try:
        response = requests.post(
            api_url,
            headers=headers,
            json=data,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()

            if 'choices' in result and len(result['choices']) > 0:
                reply = result['choices'][0]['message']['content']

                # 获取模型信息（如果有）
                model_info = result.get('model', 'N/A')

                # Token 使用
                usage = result.get('usage', {})
                tokens = usage.get('total_tokens', 'N/A')

                print(f"[OK]   Status: Success")
                print(f"       Model returned: {model_info}")
                print(f"       Total tokens: {tokens}")

                return {
                    'success': True,
                    'reply': reply,
                    'model_returned': model_info,
                    'tokens': tokens,
                    'full_response': result
                }
            else:
                print(f"[ERROR] Invalid response format")
                return {'success': False, 'error': 'Invalid response format'}

        else:
            print(f"[ERROR] Status code: {response.status_code}")
            return {'success': False, 'error': f'HTTP {response.status_code}'}

    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")
        return {'success': False, 'error': str(e)}

def compare_models():
    """对比两个 API"""

    # 获取配置
    qwen30b_key = os.getenv("QWEN30B_API_KEY")
    qwen30b_url = os.getenv("QWEN30B_API_URL")
    qwen30b_model = os.getenv("QWEN30B_MODEL")

    qwen30b_a3b_key = os.getenv("QWEN30B_A3B_API_KEY")
    qwen30b_a3b_url = os.getenv("QWEN30B_A3B_API_URL")
    qwen30b_a3b_model = os.getenv("QWEN30B_A3B_MODEL")

    if not all([qwen30b_key, qwen30b_url, qwen30b_model,
                qwen30b_a3b_key, qwen30b_a3b_url, qwen30b_a3b_model]):
        print("[ERROR] Missing environment variables")
        return

    print("=" * 70)
    print("Comparing Two Qwen APIs")
    print("=" * 70)

    # 测试问题集
    test_questions = [
        # 问题 1：让模型自我介绍（包含版本信息）
        "请准确回答：你是什么模型？请说出你的完整模型名称和版本号。",

        # 问题 2：数学推理能力测试
        "计算：如果一个数的平方是 169，这个数是多少？请给出完整推理过程。",

        # 问题 3：知识截止日期测试
        "你的知识截止日期是什么时候？",
    ]

    for i, question in enumerate(test_questions, 1):
        print("\n" + "=" * 70)
        print(f"Test Question {i}: {question[:50]}...")
        print("=" * 70)

        # 调用 API 1
        result1 = call_api(
            "QWEN30B (MaaS)",
            qwen30b_key,
            qwen30b_url,
            qwen30b_model,
            question
        )

        # 调用 API 2
        result2 = call_api(
            "QWEN30B_A3B (New API)",
            qwen30b_a3b_key,
            qwen30b_a3b_url,
            qwen30b_a3b_model,
            question
        )

        # 对比结果
        print("\n" + "-" * 70)
        print("COMPARISON RESULTS:")
        print("-" * 70)

        if result1['success'] and result2['success']:
            print(f"\n[API 1 - QWEN30B] Reply:")
            print(result1['reply'][:200] + "..." if len(result1['reply']) > 200 else result1['reply'])

            print(f"\n[API 2 - QWEN30B_A3B] Reply:")
            print(result2['reply'][:200] + "..." if len(result2['reply']) > 200 else result2['reply'])

            # 检查回答是否相似
            reply1_lower = result1['reply'].lower()
            reply2_lower = result2['reply'].lower()

            # 简单的相似度检查
            if reply1_lower == reply2_lower:
                print("\n[ANALYSIS] Responses are IDENTICAL")
            elif len(set(reply1_lower.split()) & set(reply2_lower.split())) > 5:
                print("\n[ANALYSIS] Responses are SIMILAR (likely same model)")
            else:
                print("\n[ANALYSIS] Responses are DIFFERENT")

            # 检查返回的模型信息
            if result1.get('model_returned') and result2.get('model_returned'):
                print(f"\n[MODEL INFO]")
                print(f"  API 1 reports: {result1['model_returned']}")
                print(f"  API 2 reports: {result2['model_returned']}")

                if result1['model_returned'] == result2['model_returned']:
                    print("  -> SAME MODEL IDENTIFIER")
                else:
                    print("  -> DIFFERENT MODEL IDENTIFIERS")
        else:
            print("[ERROR] One or both APIs failed")
            if not result1['success']:
                print(f"  API 1 error: {result1.get('error')}")
            if not result2['success']:
                print(f"  API 2 error: {result2.get('error')}")

    print("\n" + "=" * 70)
    print("FINAL ANALYSIS:")
    print("=" * 70)
    print("Check the responses above to determine if they are the same model.")
    print("Key indicators:")
    print("  1. Model self-identification (name and version)")
    print("  2. Knowledge cutoff date")
    print("  3. Response style and content similarity")
    print("  4. Model identifier returned in API response")
    print("=" * 70)

def main():
    if not load_env():
        return

    compare_models()

if __name__ == "__main__":
    main()
