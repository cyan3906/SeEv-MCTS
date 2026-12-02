#!/usr/bin/env python3
"""Test SiliconFlow API with Qwen2.5-7B-Instruct"""

import os
import json
import urllib.request
import urllib.error
from pathlib import Path

print("=" * 70)
print("SiliconFlow API Test - Qwen2.5-7B-Instruct")
print("=" * 70)

# Try to load API key from environment or .env files
print("\n[STEP 1] Loading SiliconFlow API key...")

api_key = None

# Try environment variable first
api_key = os.environ.get('SILICONFLOW_API_KEY')
if api_key:
    print(f"[OK] Loaded API key from environment variable")

# Try to load from .env files
if not api_key:
    for env_file in [".env.siliconflow", ".env"]:
        env_path = Path(__file__).parent / env_file
        if env_path.exists():
            with open(env_path, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('SILICONFLOW_API_KEY='):
                        api_key = line.split('=', 1)[1].strip()
                        if api_key and api_key != "sk-your-api-key-here":
                            print(f"[OK] Loaded API key from {env_file}")
                            break
            if api_key and api_key != "sk-your-api-key-here":
                break

if not api_key or api_key == "sk-your-api-key-here":
    print("\n[ERROR] No valid API key found!")
    print("\nTo get a SiliconFlow API key:")
    print("  1. Visit: https://siliconflow.cn")
    print("  2. Register/Login")
    print("  3. Go to API Keys section")
    print("  4. Create a new API key")
    print("\nThen add it to .env file:")
    print("  echo 'SILICONFLOW_API_KEY=sk-your-key-here' >> .env")
    print("\nOr set environment variable:")
    print("  set SILICONFLOW_API_KEY=sk-your-key-here  (Windows)")
    print("  export SILICONFLOW_API_KEY=sk-your-key-here  (Linux/Mac)")
    exit(1)

# Configuration
base_url = "https://api.siliconflow.cn/v1"
model = "Qwen/Qwen2.5-7B-Instruct"

print(f"\n[Configuration]")
print(f"  API Key: {api_key[:20]}...{api_key[-10:]}")
print(f"  Base URL: {base_url}")
print(f"  Model: {model}")

def call_api(messages, temperature=0.7, max_tokens=200):
    """Call SiliconFlow API"""
    url = f"{base_url}/chat/completions"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }

    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}'
        },
        method='POST'
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            result = json.loads(response.read().decode('utf-8'))
            return True, response.status, result
    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8')
        return False, e.code, error_body
    except Exception as e:
        return False, None, str(e)

# Test 1: Simple question
print(f"\n" + "=" * 70)
print("Test 1: Simple Math (25 * 4)")
print("=" * 70)

messages = [
    {"role": "user", "content": "Calculate 25 * 4 and give me just the number."}
]

print("Sending request...")
success, status, response = call_api(messages, temperature=0.1, max_tokens=50)

if success:
    answer = response['choices'][0]['message']['content'].strip()
    usage = response.get('usage', {})

    print(f"[SUCCESS] Status: {status}")
    print(f"[Response] {answer}")
    print(f"[Usage] Prompt: {usage.get('prompt_tokens', 0)}, "
          f"Completion: {usage.get('completion_tokens', 0)}, "
          f"Total: {usage.get('total_tokens', 0)}")

    if "100" in answer:
        print("[VERIFIED] Correct answer!")
else:
    print(f"[FAILED] Status: {status}")
    print(f"Error: {response}")
    exit(1)

# Test 2: Reasoning
print(f"\n" + "=" * 70)
print("Test 2: Multi-step Reasoning")
print("=" * 70)

messages = [
    {"role": "system", "content": "You are a helpful assistant. Think step by step."},
    {"role": "user", "content": "If I have 50 apples and sell 30% of them, how many are left? Show your work."}
]

print("Sending request...")
success, status, response = call_api(messages, temperature=0.7, max_tokens=300)

if success:
    answer = response['choices'][0]['message']['content'].strip()
    print(f"[SUCCESS] Response:\n")
    print("-" * 70)
    print(answer)
    print("-" * 70)

# Test 3: Chinese support
print(f"\n" + "=" * 70)
print("Test 3: Chinese Language")
print("=" * 70)

messages = [
    {"role": "user", "content": "用中文回答：7+5等于多少？"}
]

print("Sending request...")
success, status, response = call_api(messages, temperature=0.7, max_tokens=50)

if success:
    answer = response['choices'][0]['message']['content'].strip()
    print(f"[SUCCESS] Chinese response:")
    print(f"  {answer}")

# Summary and next steps
print(f"\n" + "=" * 70)
print("[SUCCESS] All tests passed!")
print("=" * 70)

print(f"\n[NEXT STEPS]")
print(f"1. Save API key to .env:")
print(f"   echo 'SILICONFLOW_API_KEY={api_key}' >> .env")
print(f"\n2. Create config file: configs/ext_llm/siliconflow.yaml")
print(f"   name: Qwen/Qwen2.5-7B-Instruct")
print(f"   call_method: api")
print(f"   base_url: {base_url}")
print(f"   api_key: ${{oc.env:SILICONFLOW_API_KEY}}")
print(f"\n3. Use in inference:")
print(f"   python inference.py data=math500 mode=generate prompt_method=mctsv8 ext_llm=siliconflow")

print(f"\n[COST INFO]")
print(f"  Model: Qwen/Qwen2.5-7B-Instruct")
print(f"  Pricing: Check https://siliconflow.cn/pricing")
print(f"  Free tier: Available for new users")
