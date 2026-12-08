#!/usr/bin/env python3
"""
测试 Qwen API 的实际并发上限
通过逐步增加并发请求数，找出 API 的真实限制
"""

import os
import sys
import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

def load_env():
    """加载 .env 文件"""
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return False
    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ[key.strip()] = value.strip()
    return True

def make_request(request_id, api_key, api_url, model):
    """发送单个请求"""
    start_time = time.time()

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    data = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": f"Hello, this is test request #{request_id}. Please respond with a simple greeting."
            }
        ],
        "temperature": 0.7,
        "max_tokens": 50
    }

    try:
        response = requests.post(
            api_url,
            headers=headers,
            json=data,
            timeout=30
        )

        elapsed = time.time() - start_time

        return {
            'request_id': request_id,
            'success': response.status_code == 200,
            'status_code': response.status_code,
            'elapsed': elapsed,
            'error': None if response.status_code == 200 else response.text[:100]
        }

    except Exception as e:
        elapsed = time.time() - start_time
        return {
            'request_id': request_id,
            'success': False,
            'status_code': None,
            'elapsed': elapsed,
            'error': str(e)[:100]
        }

def test_concurrency(api_name, api_key, api_url, model, num_concurrent):
    """测试指定并发数"""

    print(f"\n{'='*70}")
    print(f"Testing {api_name} with {num_concurrent} concurrent requests")
    print(f"{'='*70}")

    start_time = time.time()
    results = []

    # 使用线程池发送并发请求
    with ThreadPoolExecutor(max_workers=num_concurrent) as executor:
        futures = []

        # 提交所有请求
        for i in range(num_concurrent):
            future = executor.submit(
                make_request,
                i + 1,
                api_key,
                api_url,
                model
            )
            futures.append(future)

        # 收集结果
        for future in as_completed(futures):
            result = future.result()
            results.append(result)

            status = "OK" if result['success'] else "FAIL"
            print(f"  [{status}] Request #{result['request_id']}: "
                  f"status={result['status_code']}, "
                  f"time={result['elapsed']:.2f}s")

    total_time = time.time() - start_time

    # 统计结果
    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful

    # 检查错误类型
    rate_limit_errors = sum(1 for r in results
                           if not r['success'] and r['status_code'] == 429)
    server_errors = sum(1 for r in results
                       if not r['success'] and r['status_code'] in [500, 502, 503])
    timeout_errors = sum(1 for r in results
                        if not r['success'] and 'timeout' in str(r.get('error', '')).lower())

    print(f"\n{'='*70}")
    print(f"RESULTS for {num_concurrent} concurrent requests:")
    print(f"{'='*70}")
    print(f"  Total requests:    {len(results)}")
    print(f"  Successful:        {successful} ({successful/len(results)*100:.1f}%)")
    print(f"  Failed:            {failed} ({failed/len(results)*100:.1f}%)")
    if rate_limit_errors > 0:
        print(f"  Rate limit (429):  {rate_limit_errors}")
    if server_errors > 0:
        print(f"  Server errors:     {server_errors}")
    if timeout_errors > 0:
        print(f"  Timeouts:          {timeout_errors}")
    print(f"  Total time:        {total_time:.2f}s")
    print(f"  Avg time/request:  {total_time/len(results):.2f}s")

    return {
        'concurrency': num_concurrent,
        'total': len(results),
        'successful': successful,
        'failed': failed,
        'rate_limited': rate_limit_errors,
        'server_errors': server_errors,
        'timeout_errors': timeout_errors,
        'total_time': total_time,
        'success_rate': successful / len(results)
    }

def find_max_concurrency(api_name, api_key, api_url, model):
    """逐步增加并发数，找出最大支持的并发"""

    print(f"\n{'#'*70}")
    print(f"# Finding maximum concurrency for {api_name}")
    print(f"{'#'*70}")

    test_levels = [1, 5, 10, 15, 20, 30]
    all_results = []

    for concurrency in test_levels:
        result = test_concurrency(api_name, api_key, api_url, model, concurrency)
        all_results.append(result)

        # 如果成功率低于 80% 或出现大量限流，停止测试
        if result['success_rate'] < 0.8 or result['rate_limited'] > 0:
            print(f"\n[WARNING] Detected issues at concurrency={concurrency}")
            if result['rate_limited'] > 0:
                print(f"          Rate limiting detected! This is likely the API limit.")
            break

        # 等待一下，避免连续测试影响
        if concurrency < test_levels[-1]:
            print(f"\n[INFO] Waiting 3 seconds before next test...")
            time.sleep(3)

    # 总结
    print(f"\n{'#'*70}")
    print(f"# SUMMARY - Maximum Concurrency Analysis")
    print(f"{'#'*70}\n")

    print(f"{'Concurrency':<15} {'Success Rate':<15} {'Rate Limited':<15} {'Avg Time':<15}")
    print(f"{'-'*70}")

    for r in all_results:
        print(f"{r['concurrency']:<15} "
              f"{r['success_rate']*100:.1f}%{'':<10} "
              f"{r['rate_limited']:<15} "
              f"{r['total_time']/r['total']:.2f}s{'':<10}")

    # 推荐的最大并发数
    safe_results = [r for r in all_results if r['success_rate'] >= 0.95 and r['rate_limited'] == 0]
    if safe_results:
        max_safe = max(r['concurrency'] for r in safe_results)
        print(f"\n[RECOMMENDATION]")
        print(f"  Maximum safe concurrency: {max_safe}")
        print(f"  (100% success rate, no rate limiting)")
    else:
        print(f"\n[RECOMMENDATION]")
        print(f"  Suggested concurrency: 1-5")
        print(f"  (API appears to have strict limits)")

def main():
    if not load_env():
        print("[ERROR] Failed to load .env file")
        return

    print("\n" + "="*70)
    print("Qwen API Concurrency Test")
    print("="*70)

    # 选择要测试的 API
    print("\nWhich API do you want to test?")
    print("1. QWEN30B (MaaS Gateway)")
    print("2. QWEN30B_A3B (New API)")
    print("3. Both")

    choice = input("\nEnter choice (1/2/3): ").strip()

    apis_to_test = []

    if choice in ['1', '3']:
        apis_to_test.append({
            'name': 'QWEN30B',
            'key': os.getenv("QWEN30B_API_KEY"),
            'url': os.getenv("QWEN30B_API_URL"),
            'model': os.getenv("QWEN30B_MODEL")
        })

    if choice in ['2', '3']:
        apis_to_test.append({
            'name': 'QWEN30B_A3B',
            'key': os.getenv("QWEN30B_A3B_API_KEY"),
            'url': os.getenv("QWEN30B_A3B_API_URL"),
            'model': os.getenv("QWEN30B_A3B_MODEL")
        })

    for api in apis_to_test:
        if not all([api['key'], api['url'], api['model']]):
            print(f"\n[ERROR] Missing configuration for {api['name']}")
            continue

        find_max_concurrency(
            api['name'],
            api['key'],
            api['url'],
            api['model']
        )

        if len(apis_to_test) > 1 and api != apis_to_test[-1]:
            print(f"\n[INFO] Waiting 10 seconds before testing next API...\n")
            time.sleep(10)

    print("\n" + "="*70)
    print("Test completed!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
