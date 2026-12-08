#!/usr/bin/env python3
"""
测试 Qwen3-30B-A3B API 连接
"""

import os
import sys
import requests
from pathlib import Path

# 加载 .env 文件
def load_env():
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

def test_qwen30b_a3b_api():
    """测试 Qwen3-30B-A3B API"""

    # 获取配置
    api_key = os.getenv("QWEN30B_A3B_API_KEY")
    api_url = os.getenv("QWEN30B_A3B_API_URL")
    model = os.getenv("QWEN30B_A3B_MODEL")

    if not all([api_key, api_url, model]):
        print("[ERROR] Missing required environment variables")
        print(f"   API_KEY: {'OK' if api_key else 'MISSING'}")
        print(f"   API_URL: {'OK' if api_url else 'MISSING'}")
        print(f"   MODEL: {'OK' if model else 'MISSING'}")
        return False

    print("=" * 60)
    print("[TEST] Qwen3-30B-A3B API Connection Test")
    print("=" * 60)
    print(f"[INFO] API URL: {api_url}")
    print(f"[INFO] Model: {model}")
    print(f"[INFO] API Key: {api_key[:20]}...")
    print("-" * 60)

    # 准备请求
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    data = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "你好，请用一句话介绍你自己。"
            }
        ],
        "temperature": 0.7,
        "max_tokens": 100
    }

    print("[INFO] Sending request...")

    try:
        response = requests.post(
            api_url,
            headers=headers,
            json=data,
            timeout=30
        )

        print(f"[INFO] Status code: {response.status_code}")

        if response.status_code == 200:
            result = response.json()

            if 'choices' in result and len(result['choices']) > 0:
                reply = result['choices'][0]['message']['content']
                print("=" * 60)
                print("[SUCCESS] API Connection Successful!")
                print("=" * 60)
                print(f"[REPLY] Model response:\n{reply}")
                print("=" * 60)

                # 显示使用信息
                if 'usage' in result:
                    usage = result['usage']
                    print(f"\n[USAGE] Token usage:")
                    print(f"   Input: {usage.get('prompt_tokens', 'N/A')}")
                    print(f"   Output: {usage.get('completion_tokens', 'N/A')}")
                    print(f"   Total: {usage.get('total_tokens', 'N/A')}")

                return True
            else:
                print("[ERROR] Invalid response format")
                print(f"Response: {result}")
                return False

        elif response.status_code == 401:
            print("[ERROR] Authentication failed (401)")
            print("   Check if API Key is correct")
            return False

        elif response.status_code == 403:
            print("[ERROR] Access denied (403)")
            print("   May need IP whitelist configuration")
            return False

        elif response.status_code == 502:
            print("[ERROR] Server error (502)")
            print("   Service temporarily unavailable")
            return False

        elif response.status_code == 503:
            print("[ERROR] Service unavailable (503)")
            print("   May be IP whitelist restriction")
            return False

        else:
            print(f"[ERROR] Request failed: {response.status_code}")
            try:
                error_info = response.json()
                print(f"Error details: {error_info}")
            except:
                print(f"Error message: {response.text}")
            return False

    except requests.exceptions.Timeout:
        print("[ERROR] Request timeout")
        print("   Check network connection")
        return False

    except requests.exceptions.ConnectionError:
        print("[ERROR] Connection error")
        print("   Cannot connect to server")
        return False

    except Exception as e:
        print(f"[ERROR] Unknown error: {type(e).__name__}")
        print(f"   {e}")
        return False

def main():
    print("\n" + "=" * 60)
    print("Qwen3-30B-A3B API Test Tool")
    print("=" * 60 + "\n")

    # 加载环境变量
    if not load_env():
        return

    # 测试 API
    success = test_qwen30b_a3b_api()

    print("\n" + "=" * 60)
    if success:
        print("[SUCCESS] Test completed: API is working")
    else:
        print("[FAILED] Test failed: API is not accessible")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
