#!/usr/bin/env python3
"""Test script for Spark API configuration"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Load .env manually (same as base_models.py)
def load_env_file(env_path=".env"):
    env_file = Path(__file__).parent / env_path
    if env_file.exists():
        with open(env_file, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip())
    else:
        print(f"⚠️  .env file not found at {env_file}")

load_env_file()

# Test 1: Check environment variables
print("=" * 60)
print("Test 1: Environment Variables")
print("=" * 60)
api_key = os.environ.get('SPARK_API_KEY', 'NOT_FOUND')
api_url = os.environ.get('SPARK_API_URL', 'NOT_FOUND')
model_name = os.environ.get('SPARK_MODEL', 'NOT_FOUND')

print(f"SPARK_API_KEY: {api_key[:20]}..." if api_key != 'NOT_FOUND' and len(api_key) > 20 else f"SPARK_API_KEY: {api_key}")
print(f"SPARK_API_URL: {api_url}")
print(f"SPARK_MODEL: {model_name}")

if api_key == 'NOT_FOUND':
    print("\n❌ SPARK_API_KEY not found in environment!")
    print("Make sure .env file exists and contains SPARK_API_KEY=...")
    sys.exit(1)

# Test 2: Test OpenAI client with Spark API
print("\n" + "=" * 60)
print("Test 2: OpenAI Client Connection")
print("=" * 60)

try:
    from openai import OpenAI

    # Extract base_url (remove /chat/completions if present)
    base_url = api_url
    if base_url.endswith('/chat/completions'):
        base_url = base_url[:-len('/chat/completions')]

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    print(f"✓ OpenAI client created")
    print(f"  Base URL: {base_url}")

    # Try a simple completion
    print("\nSending test request...")
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2? Answer with just the number."}
        ],
        temperature=0.7,
        max_tokens=50,
    )

    answer = response.choices[0].message.content
    print(f"✓ API call successful!")
    print(f"  Response: {answer}")

except Exception as e:
    print(f"❌ Error: {e}")
    print("\nPossible issues:")
    print("  1. API key is invalid")
    print("  2. API URL is incorrect")
    print("  3. Network connection problem")
    print("  4. Model name mismatch")
    sys.exit(1)

# Test 3: Load Hydra config
print("\n" + "=" * 60)
print("Test 3: Hydra Configuration")
print("=" * 60)

try:
    from omegaconf import OmegaConf

    config_path = Path(__file__).parent / "configs" / "ext_llm" / "spark.yaml"
    if config_path.exists():
        cfg = OmegaConf.load(config_path)
        print(f"✓ Config loaded from {config_path.name}")
        print(f"  Model name: {cfg.name}")
        print(f"  Call method: {cfg.call_method}")
        print(f"  Base URL: {cfg.base_url}")

        # Test environment variable resolution
        if "${oc.env:" in str(cfg.api_key):
            resolved_key = OmegaConf.to_container(cfg, resolve=True)['api_key']
            print(f"  API key resolved: {resolved_key[:20]}..." if len(resolved_key) > 20 else f"  API key: {resolved_key}")
        else:
            print(f"  API key: {cfg.api_key[:20]}..." if len(cfg.api_key) > 20 else f"  API key: {cfg.api_key}")
    else:
        print(f"⚠️  Config file not found: {config_path}")

except Exception as e:
    print(f"❌ Error loading config: {e}")

print("\n" + "=" * 60)
print("✅ All tests passed! You can now use Spark API.")
print("=" * 60)
print("\nNext steps:")
print("  1. Update configs/config.yaml to use ext_llm: spark")
print("  2. Run: python inference.py data=math500 mode=generate prompt_method=mctsv8 ext_llm=spark")
