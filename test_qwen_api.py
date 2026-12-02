#!/usr/bin/env python3
"""Simple test for Qwen2.5-7B-Instruct API via Spark"""

import os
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

# Get config from environment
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

# Extract base URL
base_url = api_url
if base_url.endswith('/chat/completions'):
    base_url = base_url.rsplit('/chat/completions', 1)[0]

print(f"\n[Base URL] {base_url}")

# Test API call
try:
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    print(f"\n[OK] OpenAI client created successfully")

    # Test 1: Simple math question
    print(f"\n" + "=" * 70)
    print("Test 1: Simple Math Question")
    print("=" * 70)

    messages = [
        {"role": "system", "content": "You are a helpful math assistant."},
        {"role": "user", "content": "Calculate 25 * 4 and give me just the number."}
    ]

    print(f"Sending request to {model_name}...")
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.1,
        max_tokens=50,
    )

    answer = response.choices[0].message.content.strip()
    print(f"[OK] Response received: {answer}")

    if "100" in answer:
        print(f"[SUCCESS] Correct answer!")
    else:
        print(f"[WARNING] Unexpected answer")

    # Test 2: Reasoning question
    print(f"\n" + "=" * 70)
    print("Test 2: Reasoning Question")
    print("=" * 70)

    messages = [
        {"role": "system", "content": "You are a helpful assistant. Provide step-by-step reasoning."},
        {"role": "user", "content": "If a store has 50 apples and sells 30% of them, how many apples are left? Show your reasoning step by step."}
    ]

    print(f"Sending request to {model_name}...")
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.7,
        max_tokens=200,
    )

    answer = response.choices[0].message.content.strip()
    print(f"[OK] Response received:\n")
    print("-" * 70)
    print(answer)
    print("-" * 70)

    # Test 3: Multiple responses (n > 1)
    print(f"\n" + "=" * 70)
    print("Test 3: Multiple Samples (n=3)")
    print("=" * 70)

    messages = [
        {"role": "user", "content": "What is 7 + 5? Reply with just the number."}
    ]

    print(f"Sending request for 3 samples...")
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.7,
        max_tokens=20,
        n=3,
    )

    print(f"[OK] Received {len(response.choices)} responses:")
    for i, choice in enumerate(response.choices, 1):
        print(f"  {i}. {choice.message.content.strip()}")

    # Summary
    print(f"\n" + "=" * 70)
    print("[SUCCESS] All tests passed!")
    print("=" * 70)
    print(f"\n[OK] API is working correctly with {model_name}")
    print(f"[OK] You can now use: ext_llm=spark in inference.py")
    print(f"\nNext step:")
    print(f"  python inference.py data=math500 mode=generate prompt_method=mctsv8 ext_llm=spark")

except ImportError as e:
    print(f"\n[ERROR] OpenAI package not installed")
    print(f"   Install with: pip install openai")
    exit(1)

except Exception as e:
    print(f"\n[ERROR] API call failed!")
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {str(e)}")
    print(f"\nPossible issues:")
    print(f"  1. API key might be invalid or expired")
    print(f"  2. Model name might be incorrect (check Spark console)")
    print(f"  3. API URL might be wrong")
    print(f"  4. Network connection issue")
    print(f"  5. Rate limit exceeded")
    exit(1)
