#!/usr/bin/env python3
"""Diagnose Spark API configuration issues"""

import os
import json
import urllib.request
import urllib.error
from pathlib import Path

# Load .env
env_file = Path(__file__).parent / ".env"
if env_file.exists():
    with open(env_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip())

api_key = os.environ.get('SPARK_API_KEY')
base_url = "https://maas-api.cn-huabei-1.xf-yun.com"

print("=" * 70)
print("Spark API Configuration Diagnosis")
print("=" * 70)
print(f"\nAPI Key: {api_key[:20]}..." if api_key else "NOT_FOUND")
print(f"Base URL: {base_url}")

# Test different URL patterns and model names
test_configs = [
    # (endpoint, model_name, description)
    ("/v1/chat/completions", "Qwen2.5-7B-Instruct", "v1 endpoint + full model name"),
    ("/v2/chat/completions", "Qwen2.5-7B-Instruct", "v2 endpoint + full model name"),
    ("/chat/completions", "Qwen2.5-7B-Instruct", "no version + full model name"),
    ("/v1/chat/completions", "qwen2.5-7b-instruct", "v1 endpoint + lowercase"),
    ("/v2/chat/completions", "qwen2.5-7b-instruct", "v2 endpoint + lowercase"),
    ("/v1/chat/completions", "Qwen2.5-7B", "v1 endpoint + short name"),
    ("/v2/chat/completions", "Qwen2.5-7B", "v2 endpoint + short name"),
]

def test_api(endpoint, model_name):
    """Test API with given endpoint and model name"""
    url = base_url + endpoint

    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": "Hi"}
        ],
        "max_tokens": 10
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
        with urllib.request.urlopen(req, timeout=15) as response:
            result = json.loads(response.read().decode('utf-8'))
            return True, response.status, result
    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8')
        try:
            error_json = json.loads(error_body)
            return False, e.code, error_json
        except:
            return False, e.code, error_body
    except Exception as e:
        return False, None, str(e)

print(f"\n[Testing {len(test_configs)} configurations...]\n")

success_configs = []
for i, (endpoint, model_name, desc) in enumerate(test_configs, 1):
    print(f"{i}. {desc}")
    print(f"   URL: {base_url}{endpoint}")
    print(f"   Model: {model_name}")

    success, status, response = test_api(endpoint, model_name)

    if success:
        print(f"   [SUCCESS] Status: {status}")
        print(f"   Response preview: {str(response)[:100]}...")
        success_configs.append((endpoint, model_name, desc))
    else:
        if isinstance(response, dict) and 'error' in response:
            error_msg = response['error'].get('message', 'Unknown error')
            error_code = response['error'].get('code', 'N/A')
            print(f"   [FAILED] Status: {status}, Error: {error_code} - {error_msg}")
        else:
            print(f"   [FAILED] {response}")
    print()

# Summary
print("=" * 70)
if success_configs:
    print(f"[SUCCESS] Found {len(success_configs)} working configuration(s)!")
    print("=" * 70)
    for endpoint, model_name, desc in success_configs:
        print(f"\nWorking config:")
        print(f"  Endpoint: {base_url}{endpoint}")
        print(f"  Model: {model_name}")
        print(f"  Description: {desc}")

        # Update .env recommendation
        print(f"\nUpdate .env file:")
        print(f"  SPARK_API_URL={base_url}{endpoint}")
        print(f"  SPARK_MODEL={model_name}")

        # Update spark.yaml recommendation
        print(f"\nUpdate configs/ext_llm/spark.yaml:")
        base_for_openai = base_url + endpoint.rsplit('/chat/completions', 1)[0]
        print(f"  name: {model_name}")
        print(f"  base_url: {base_for_openai}")
else:
    print("[FAILED] No working configuration found")
    print("=" * 70)
    print("\nPossible issues:")
    print("  1. API key is invalid or expired")
    print("  2. Model name format is different")
    print("  3. API endpoint requires additional parameters")
    print("  4. Need to check Spark MaaS console for correct endpoint")
    print("\nPlease check:")
    print("  - Spark MaaS platform documentation")
    print("  - Model list in your Spark console")
    print("  - API endpoint format in Spark console")
