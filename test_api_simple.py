#!/usr/bin/env python3
"""Test Qwen2.5-7B-Instruct API using requests library (no openai package needed)"""

import os
import json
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
print("Testing Qwen2.5-7B-Instruct API via Spark (using requests)")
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

try:
    import requests

    # Test 1: Simple math question
    print(f"\n" + "=" * 70)
    print("Test 1: Simple Math Question")
    print("=" * 70)

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a helpful math assistant."},
            {"role": "user", "content": "Calculate 25 * 4 and give me just the number."}
        ],
        "temperature": 0.1,
        "max_tokens": 50
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    print(f"Sending POST request to {api_url}...")
    response = requests.post(api_url, json=payload, headers=headers, timeout=30)

    print(f"[OK] Status code: {response.status_code}")

    if response.status_code == 200:
        result = response.json()
        answer = result['choices'][0]['message']['content'].strip()
        print(f"[OK] Response received: {answer}")

        if "100" in answer:
            print(f"[SUCCESS] Correct answer!")
        else:
            print(f"[WARNING] Unexpected answer")
    else:
        print(f"[ERROR] API returned error:")
        print(f"  Status: {response.status_code}")
        print(f"  Response: {response.text}")
        exit(1)

    # Test 2: Reasoning question
    print(f"\n" + "=" * 70)
    print("Test 2: Reasoning Question")
    print("=" * 70)

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Provide step-by-step reasoning."},
            {"role": "user", "content": "If a store has 50 apples and sells 30% of them, how many apples are left? Show your reasoning step by step."}
        ],
        "temperature": 0.7,
        "max_tokens": 200
    }

    print(f"Sending request...")
    response = requests.post(api_url, json=payload, headers=headers, timeout=30)

    if response.status_code == 200:
        result = response.json()
        answer = result['choices'][0]['message']['content'].strip()
        print(f"[OK] Response received:\n")
        print("-" * 70)
        print(answer)
        print("-" * 70)
    else:
        print(f"[ERROR] API returned error: {response.status_code}")
        print(response.text)

    # Test 3: Multiple responses (n > 1)
    print(f"\n" + "=" * 70)
    print("Test 3: Multiple Samples (n=3)")
    print("=" * 70)

    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": "What is 7 + 5? Reply with just the number."}
        ],
        "temperature": 0.7,
        "max_tokens": 20,
        "n": 3
    }

    print(f"Sending request for 3 samples...")
    response = requests.post(api_url, json=payload, headers=headers, timeout=30)

    if response.status_code == 200:
        result = response.json()
        print(f"[OK] Received {len(result['choices'])} responses:")
        for i, choice in enumerate(result['choices'], 1):
            print(f"  {i}. {choice['message']['content'].strip()}")
    else:
        print(f"[WARNING] Multiple samples test failed: {response.status_code}")
        print(f"  (Some APIs don't support n>1 parameter)")

    # Summary
    print(f"\n" + "=" * 70)
    print("[SUCCESS] API tests completed!")
    print("=" * 70)
    print(f"\n[OK] API is working with {model_name}")
    print(f"[OK] You can now use: ext_llm=spark in inference.py")
    print(f"\nNext steps:")
    print(f"  1. Install openai package: pip install openai")
    print(f"  2. Run inference: python inference.py data=math500 mode=generate prompt_method=mctsv8 ext_llm=spark")

except ImportError:
    print(f"\n[ERROR] requests package not installed")
    print(f"   Install with: pip install requests")
    exit(1)

except requests.exceptions.Timeout:
    print(f"\n[ERROR] Request timeout")
    print(f"  The API server took too long to respond")
    exit(1)

except requests.exceptions.ConnectionError as e:
    print(f"\n[ERROR] Connection failed")
    print(f"  Could not connect to {api_url}")
    print(f"  Error: {str(e)}")
    exit(1)

except Exception as e:
    print(f"\n[ERROR] Unexpected error occurred")
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {str(e)}")
    print(f"\nPossible issues:")
    print(f"  1. API key might be invalid or expired")
    print(f"  2. Model name might be incorrect")
    print(f"  3. API URL might be wrong")
    print(f"  4. Network connection issue")
    print(f"  5. Rate limit exceeded")
    exit(1)
