#!/usr/bin/env python3
"""Test Qwen30B API connectivity"""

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

api_key = os.environ.get('QWEN30B_API_KEY')
api_url = os.environ.get('QWEN30B_API_URL')
model = os.environ.get('QWEN30B_MODEL')

print("=" * 70)
print("Qwen30B API Test")
print("=" * 70)
print(f"\nAPI Key: {api_key[:20]}..." if api_key else "NOT_FOUND")
print(f"API URL: {api_url}")
print(f"Model: {model}")

def test_api():
    """Test API connection"""
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Hello, please respond with just the number 42."}
        ],
        "max_tokens": 20,
        "temperature": 0.1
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
        print("\n[Testing API...]")
        with urllib.request.urlopen(req, timeout=30) as response:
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

success, status, response = test_api()

print("=" * 70)
if success:
    print("[SUCCESS] API is working!")
    print("=" * 70)
    print(f"\nStatus Code: {status}")
    print(f"\nResponse:")
    print(json.dumps(response, indent=2, ensure_ascii=False))

    # Extract the actual message
    if 'choices' in response and len(response['choices']) > 0:
        message = response['choices'][0].get('message', {}).get('content', '')
        print(f"\nModel Response: {message}")
else:
    print("[FAILED] API is not working")
    print("=" * 70)
    if isinstance(response, dict) and 'error' in response:
        error_msg = response['error'].get('message', 'Unknown error')
        error_code = response['error'].get('code', 'N/A')
        print(f"\nStatus: {status}")
        print(f"Error Code: {error_code}")
        print(f"Error Message: {error_msg}")
    else:
        print(f"\nError: {response}")

    print("\n\nPossible issues:")
    print("  1. API key is invalid or expired")
    print("  2. API quota exceeded")
    print("  3. Network connectivity issues")
    print("  4. Model name or endpoint incorrect")
    print("\nPlease check the .env file and iFlytek MaaS console.")

print("=" * 70)
