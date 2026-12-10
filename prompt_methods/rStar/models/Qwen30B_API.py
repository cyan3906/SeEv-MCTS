# Licensed under the MIT license.

import json
import os
import threading
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from typing import List

_ENV_LOADED = False
_ENV_LOCK = threading.Lock()
_SEM = None

# Process-wide API usage counters (used to build summary.json)
STATS = {'requests': 0, 'failed_requests': 0, 'prompt_tokens': 0, 'completion_tokens': 0}
_STATS_LOCK = threading.Lock()


def get_stats():
    with _STATS_LOCK:
        return dict(STATS)


def _add_stats(**kw):
    with _STATS_LOCK:
        for k, v in kw.items():
            STATS[k] = STATS.get(k, 0) + v


def load_dotenv(path=None):
    '''Minimal .env loader. Searches: given path, cwd, script's parent dirs up to 5 levels.'''
    global _ENV_LOADED
    from pathlib import Path

    use_cache = path is None
    if use_cache and _ENV_LOADED:
        return

    if path:
        path = Path(path)
    else:
        path = Path.cwd() / '.env'
        if not path.exists():
            script_dir = Path(__file__).resolve().parent
            for _ in range(5):
                candidate = script_dir / '.env'
                if candidate.exists():
                    path = candidate
                    break
                script_dir = script_dir.parent

    if not path.exists():
        return

    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip())
    if use_cache:
        _ENV_LOADED = True


def _get_sem():
    '''Global cap on in-flight HTTP requests (env QWEN30B_MAX_CONCURRENCY, default 6).'''
    global _SEM
    if _SEM is None:
        with _ENV_LOCK:
            if _SEM is None:
                load_dotenv()
                _SEM = threading.BoundedSemaphore(int(os.environ.get('QWEN30B_MAX_CONCURRENCY', '6')))
    return _SEM


def load_Qwen30B_model(model):
    '''Load Qwen30B API config from environment.'''
    load_dotenv()
    return None, model


def generate_with_Qwen30B_model(
    prompt,
    model_ckpt='xop3qwen30b',
    max_tokens=256,
    temperature=0.8,
    top_k=40,
    top_p=0.95,
    stop=None,
):
    '''Single completion request to Qwen30B chat API.'''
    load_dotenv()
    api_key = os.environ.get('QWEN30B_API_KEY')
    api_url = os.environ.get('QWEN30B_API_URL')

    if not api_key or not api_url:
        raise RuntimeError('QWEN30B_API_KEY or QWEN30B_API_URL not set in environment')

    messages = [{'role': 'user', 'content': prompt}]
    body = {
        'model': model_ckpt,
        'messages': messages,
        'temperature': temperature,
        'max_tokens': max_tokens,
        'top_p': top_p,
    }

    # Gateway limits the number of stop sequences: keep the first 4
    if stop:
        if isinstance(stop, str):
            body['stop'] = [stop]
        elif isinstance(stop, list) and len(stop) > 0:
            body['stop'] = stop[:4]

    data = json.dumps(body).encode()
    headers = {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + api_key,
    }

    max_retries = int(os.environ.get('QWEN30B_RETRIES', '10'))
    timeout = int(os.environ.get('QWEN30B_TIMEOUT', '90'))
    sem = _get_sem()
    for attempt in range(max_retries):
        try:
            request = urllib.request.Request(api_url, data=data, headers=headers)
            with sem:
                _add_stats(requests=1)
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    result = json.loads(response.read())
            usage = result.get('usage') or {}
            _add_stats(
                prompt_tokens=int(usage.get('prompt_tokens') or 0),
                completion_tokens=int(usage.get('completion_tokens') or 0),
            )
            return result['choices'][0]['message'].get('content') or ''
        except urllib.error.HTTPError as e:
            _add_stats(failed_requests=1)
            error_body = e.read().decode('utf-8', 'replace')
            print('HTTP %s: %s' % (e.code, error_body[:200]))
            if e.code in (400, 401, 403, 404):
                raise  # Don't retry on client errors
            time.sleep(min(2 ** attempt, 30))
        except Exception as e:
            _add_stats(failed_requests=1)
            print('Request error: %s: %s' % (type(e).__name__, e))
            if attempt == max_retries - 1:
                raise
            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError('Failed after %d attempts' % max_retries)


def generate_n_with_Qwen30B_model(
    prompt,
    n=1,
    model_ckpt='xop3qwen30b',
    max_tokens=256,
    temperature=0.8,
    top_k=40,
    top_p=0.95,
    stop=None,
    max_threads=8,
    disable_tqdm=True,
):
    '''Generate n completions in parallel (gateway rejects n>1, so we send n requests).'''
    if n == 1:
        return [generate_with_Qwen30B_model(prompt, model_ckpt, max_tokens, temperature, top_k, top_p, stop)]

    preds = []
    with ThreadPoolExecutor(max_workers=min(n, max_threads)) as executor:
        futures = [
            executor.submit(
                generate_with_Qwen30B_model, prompt, model_ckpt, max_tokens, temperature, top_k, top_p, stop
            )
            for _ in range(n)
        ]
        for future in futures:
            preds.append(future.result())
    return preds
