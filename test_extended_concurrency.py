#!/usr/bin/env python3
"""
扩展并发测试 - 测试更高的并发数
"""

import os
import sys
import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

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
                "content": f"Test #{request_id}: Say 'OK'"
            }
        ],
        "temperature": 0.7,
        "max_tokens": 20
    }

    try:
        response = requests.post(
            api_url,
            headers=headers,
            json=data,
            timeout=60  # 增加超时时间
        )

        elapsed = time.time() - start_time

        return {
            'request_id': request_id,
            'success': response.status_code == 200,
            'status_code': response.status_code,
            'elapsed': elapsed,
            'error': None if response.status_code == 200 else response.text[:200]
        }

    except Exception as e:
        elapsed = time.time() - start_time
        return {
            'request_id': request_id,
            'success': False,
            'status_code': None,
            'elapsed': elapsed,
            'error': str(e)[:200]
        }

def test_concurrency(api_name, api_key, api_url, model, num_concurrent):
    """测试指定并发数"""

    print(f"\n{'='*70}")
    print(f"Testing {api_name} with {num_concurrent} concurrent requests")
    print(f"{'='*70}")

    start_time = time.time()
    results = []

    with ThreadPoolExecutor(max_workers=num_concurrent) as executor:
        futures = [
            executor.submit(make_request, i + 1, api_key, api_url, model)
            for i in range(num_concurrent)
        ]

        completed = 0
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1

            status = "OK" if result['success'] else "FAIL"
            if completed <= 5 or not result['success']:  # 只显示前5个或失败的
                print(f"  [{status}] Request #{result['request_id']}: "
                      f"status={result['status_code']}, time={result['elapsed']:.2f}s")
            elif completed == 6:
                print(f"  ... (showing only first 5 and failures)")

    total_time = time.time() - start_time

    # 统计
    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful
    rate_limit_errors = sum(1 for r in results
                           if not r['success'] and r['status_code'] == 429)
    server_errors = sum(1 for r in results
                       if not r['success'] and r['status_code'] in [500, 502, 503])
    timeout_errors = sum(1 for r in results
                        if not r['success'] and 'timeout' in str(r.get('error', '')).lower())

    # 响应时间统计
    if successful > 0:
        success_times = [r['elapsed'] for r in results if r['success']]
        min_time = min(success_times)
        max_time = max(success_times)
        avg_time = sum(success_times) / len(success_times)
    else:
        min_time = max_time = avg_time = 0

    print(f"\n{'='*70}")
    print(f"RESULTS for {num_concurrent} concurrent requests:")
    print(f"{'='*70}")
    print(f"  Total requests:     {len(results)}")
    print(f"  Successful:         {successful} ({successful/len(results)*100:.1f}%)")
    print(f"  Failed:             {failed}")
    if rate_limit_errors > 0:
        print(f"  Rate limit (429):   {rate_limit_errors} [!!! API LIMIT REACHED !!!]")
    if server_errors > 0:
        print(f"  Server errors:      {server_errors}")
    if timeout_errors > 0:
        print(f"  Timeouts:           {timeout_errors}")
    print(f"  Total time:         {total_time:.2f}s")
    print(f"  Avg time/request:   {total_time/len(results):.2f}s")
    if successful > 0:
        print(f"  Response times:     min={min_time:.2f}s, max={max_time:.2f}s, avg={avg_time:.2f}s")

    # 显示失败请求的详细错误
    if failed > 0:
        print(f"\n  Failed request details:")
        for r in results:
            if not r['success']:
                print(f"    Request #{r['request_id']}: status={r['status_code']}, error={r['error']}")

    return {
        'concurrency': num_concurrent,
        'successful': successful,
        'failed': failed,
        'rate_limited': rate_limit_errors,
        'success_rate': successful / len(results),
        'total_time': total_time
    }

def main():
    if not load_env():
        print("[ERROR] Failed to load .env file")
        return

    api_key = os.getenv("QWEN30B_API_KEY")
    api_url = os.getenv("QWEN30B_API_URL")
    model = os.getenv("QWEN30B_MODEL")

    if not all([api_key, api_url, model]):
        print("[ERROR] Missing configuration")
        return

    print("="*70)
    print("Extended Concurrency Test for QWEN30B")
    print("Testing higher concurrency levels: 40, 50, 60, 80, 100")
    print("="*70)

    test_levels = [40, 50, 60, 80, 100]
    all_results = []

    for concurrency in test_levels:
        result = test_concurrency("QWEN30B", api_key, api_url, model, concurrency)
        all_results.append(result)

        # 如果遇到严重问题，停止测试
        if result['success_rate'] < 0.5 or result['rate_limited'] > concurrency * 0.3:
            print(f"\n[WARNING] Severe issues detected at concurrency={concurrency}")
            if result['rate_limited'] > 0:
                print(f"[INFO] API rate limit reached!")
            break

        # 如果成功率还不错但有一些失败，继续测试
        if result['success_rate'] < 0.95:
            print(f"\n[WARNING] Some failures at concurrency={concurrency}")
            print(f"[INFO] Continuing to next level...")

        if concurrency < test_levels[-1]:
            print(f"\n[INFO] Waiting 5 seconds before next test...")
            time.sleep(5)

    # 总结
    print(f"\n{'#'*70}")
    print(f"# SUMMARY - Extended Concurrency Test Results")
    print(f"{'#'*70}\n")

    print(f"{'Concurrency':<15} {'Success':<15} {'Failed':<15} {'Rate Limited':<15} {'Success Rate':<15}")
    print(f"{'-'*70}")

    for r in all_results:
        print(f"{r['concurrency']:<15} "
              f"{r['successful']:<15} "
              f"{r['failed']:<15} "
              f"{r['rate_limited']:<15} "
              f"{r['success_rate']*100:.1f}%")

    # 找出最大安全并发
    safe_results = [r for r in all_results if r['success_rate'] >= 0.95]
    if safe_results:
        max_safe = max(r['concurrency'] for r in safe_results)
        print(f"\n[FINAL RECOMMENDATION]")
        print(f"  Maximum safe concurrency: {max_safe}")
        print(f"  (95%+ success rate)")

    # 找出出现限流的并发级别
    limited_results = [r for r in all_results if r['rate_limited'] > 0]
    if limited_results:
        first_limited = min(r['concurrency'] for r in limited_results)
        print(f"\n[RATE LIMIT INFO]")
        print(f"  First rate limit error at: {first_limited} concurrent requests")
        print(f"  Recommendation: Stay below {first_limited} for guaranteed success")

    print(f"\n{'='*70}")
    print("Extended test completed!")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
