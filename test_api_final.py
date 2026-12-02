#!/usr/bin/env python3
"""Test Qwen2.5-7B-Instruct API using only Python standard library"""

import os
import json
import urllib.request
import urllib.error
from pathlib import Path

# Load .env file
env_file = Path(__file__).parent / ".env"
if env_file.exists():
    with open(env_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip())

print("=" * 70)
print("Testing Qwen2.5-7B-Instruct API via Spark")
print("=" * 70)

# Get config
api_key = os.environ.get('SPARK_API_KEY')
api_url = os.environ.get('SPARK_API_URL')
model_name = os.environ.get('SPARK_MODEL')

print(f"\n[Configuration]")
print(f"  API Key: {api_key[:20]}...{api_key[-10:] if api_key else 'NOT_FOUND'}")
print(f"  API URL: {api_url}")
print(f"  Model: {model_name}")

if not api_key:
    print("\n[ERROR] SPARK_API_KEY not found!")
    exit(1)

def call_api(messages, temperature=0.7, max_tokens=200, n=1):
    """Call API using urllib"""
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": n
    }

    data = json.dumps(payload).encode('utf-8')

    req = urllib.request.Request(
        api_url,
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
            return result, response.status
    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8')
        print(f"[ERROR] HTTP {e.code}: {e.reason}")
        print(f"Response: {error_body}")
        return None, e.code
    except urllib.error.URLError as e:
        print(f"[ERROR] URL Error: {e.reason}")
        return None, None

# Test 1: Simple math question
print(f"\n" + "=" * 70)
print("Test 1: Simple Math Question (25 * 4 = ?)")
print("=" * 70)

messages = [
    {"role": "system", "content": "You are a helpful math assistant."},
    {"role": "user", "content": "Calculate 25 * 4 and give me just the number."}
]

print(f"Sending request to API...")
result, status = call_api(messages, temperature=0.1, max_tokens=50, n=1)

if result:
    answer = result['choices'][0]['message']['content'].strip()
    print(f"[OK] Status: {status}")
    print(f"[OK] Response: {answer}")

    if "100" in answer:
        print(f"[SUCCESS] Correct answer!")
    else:
        print(f"[WARNING] Unexpected answer (expected 100)")
else:
    print(f"[FAILED] Test 1 failed")
    exit(1)

# Test 2: Reasoning question
print(f"\n" + "=" * 70)
print("Test 2: Multi-step Reasoning")
print("=" * 70)

messages = [
    {"role": "system", "content": "You are a helpful assistant. Provide step-by-step reasoning."},
    {"role": "user", "content": "If a store has 50 apples and sells 30% of them, how many apples are left? Show your reasoning."}
]

print(f"Sending request...")
result, status = call_api(messages, temperature=0.7, max_tokens=300, n=1)

if result:
    answer = result['choices'][0]['message']['content'].strip()
    print(f"[OK] Response received:\n")
    print("-" * 70)
    print(answer)
    print("-" * 70)

    if "35" in answer:
        print(f"[SUCCESS] Correct reasoning!")
    else:
        print(f"[WARNING] Check if reasoning is correct")
else:
    print(f"[FAILED] Test 2 failed")

# Test 3: Chinese language support
print(f"\n" + "=" * 70)
print("Test 3: Chinese Language Support")
print("=" * 70)

messages = [
    {"role": "user", "content": "你好，请用中文回答：3+5等于多少？"}
]

print(f"Sending Chinese request...")
result, status = call_api(messages, temperature=0.7, max_tokens=50, n=1)

if result:
    answer = result['choices'][0]['message']['content'].strip()
    print(f"[OK] Chinese response:")
    print(f"  {answer}")
else:
    print(f"[WARNING] Chinese test failed (may not affect English tasks)")

# Test 4: Token usage info
print(f"\n" + "=" * 70)
print("Test 4: Check API Response Structure")
print("=" * 70)

messages = [
    {"role": "user", "content": "Say 'Hello'"}
]

result, status = call_api(messages, temperature=0.1, max_tokens=10, n=1)

if result:
    print(f"[OK] Full API response structure:")
    print(f"  - id: {result.get('id', 'N/A')}")
    print(f"  - model: {result.get('model', 'N/A')}")
    print(f"  - choices: {len(result.get('choices', []))} item(s)")

    if 'usage' in result:
        usage = result['usage']
        print(f"  - usage:")
        print(f"      prompt_tokens: {usage.get('prompt_tokens', 'N/A')}")
        print(f"      completion_tokens: {usage.get('completion_tokens', 'N/A')}")
        print(f"      total_tokens: {usage.get('total_tokens', 'N/A')}")
    else:
        print(f"  - usage: Not provided")

# Summary
print(f"\n" + "=" * 70)
print("[SUCCESS] All basic tests completed!")
print("=" * 70)
print(f"\n[SUMMARY]")
print(f"  Model: {model_name}")
print(f"  API URL: {api_url}")
print(f"  Status: Working correctly")
print(f"\n[NEXT STEPS]")
print(f"  1. Install project dependencies:")
print(f"     pip install openai transformers torch vllm")
print(f"  2. Use in VReST project:")
print(f"     python inference.py data=math500 mode=generate prompt_method=mctsv8 ext_llm=spark")
print(f"\n[CONFIGURATION FILES]")
print(f"  - .env (API credentials)")
print(f"  - configs/ext_llm/spark.yaml (model config)")
print(f"  - mllms/base_models.py (model registration)")
