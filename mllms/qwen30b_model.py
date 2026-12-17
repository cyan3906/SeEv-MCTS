"""Qwen30B adapter for the VPW (mctsv8_vpw) pipeline: one model for generation AND reward.

Talks to the OpenAI-compatible chat endpoint configured in `.env`
(QWEN30B_API_KEY / QWEN30B_API_URL / QWEN30B_MODEL). Standard library only, so it
imports without vllm / torch / transformers.

Exposes the same surface that prompt_methods/mctsv8* use on Qwen25_Model:
    get_response(...)        -> {"response": [str, ...]}            (always a list of n strings)
    get_response_batch(...)  -> [[str, ...], ...]
    get_reward_batch(...)    -> [{"yes_prob": float, "no_prob": float}, ...]
    get_reward(...)          -> {"yes_prob": float, "no_prob": float}

Gateway behaviour measured on 2026-11-19 (see tests / smoke script):
    * `n > 1` is rejected (HTTP 400)      -> n samples are sent as n parallel requests.
    * `stop` works.                        * a trailing assistant message is accepted (prefill-like);
                                             the gateway may repeat the prefix, which VPW's rfind-based
                                             parser tolerates.
    * `"stop": null` gives HTTP 500       -> the key is omitted when there is no stop sequence.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_YES_NO = re.compile(r"\b(yes|no)\b", re.IGNORECASE)  # Match first yes/no word anywhere in response
_NON_RETRYABLE = (400, 401, 403, 404, 422)

# Qwen30B often uses LaTeX \boxed{} format, convert to standard format
_BOXED_PATTERN = re.compile(r'\$*\\boxed\{(\d+)\}\$*')

def _convert_boxed_to_standard(text):
    """Convert LaTeX \boxed{N} format to 'The final answer is N.' format."""
    if not text:
        return text
    # Find \boxed{number} and convert it
    match = _BOXED_PATTERN.search(text)
    if match:
        number = match.group(1)
        # Add standard format at the end if not already there
        if "The final answer is" not in text:
            text = text + f"\n\nThe final answer is {number}."
    return text

# Counters tracked per call kind ("generation" = sub-question/answer text, "reward" = Yes/No judge).
USAGE_KINDS = ("generation", "reward")
_USAGE_FIELDS = ("requests", "failed", "retries", "prompt_tokens", "completion_tokens")


def _empty_usage():
    return {field: 0 for field in _USAGE_FIELDS}


def load_dotenv(path=None):
    """Minimal .env loader. Never overrides variables that are already set."""
    path = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def _opt(cfg, name, default):
    value = getattr(cfg, name, None)
    return default if value is None else value


class RateLimiter:
    """Process-wide request gate shared by every thread that uses one model.

    * max_concurrency: hard cap on in-flight HTTP requests (blocking semaphore).
    * max_rps:         optional cap on request starts per second (0 disables it).
    * penalize(s):     global cooldown. When one thread is told to slow down (HTTP 429),
                       every thread waits, not only the one that was rejected.
    """

    def __init__(self, max_concurrency=8, max_rps=0.0):
        self.max_concurrency = max(1, int(max_concurrency))
        self._sem = threading.BoundedSemaphore(self.max_concurrency)
        self._lock = threading.Lock()
        self._min_interval = 1.0 / float(max_rps) if max_rps and float(max_rps) > 0 else 0.0
        self._next_slot = 0.0
        self._cooldown_until = 0.0
        self.in_flight = 0
        self.peak_in_flight = 0
        self.throttle_events = 0

    def acquire(self):
        self._sem.acquire()
        try:
            while True:
                with self._lock:
                    now = time.monotonic()
                    cooldown = self._cooldown_until - now
                    if cooldown <= 0:
                        slot = max(self._next_slot, now)
                        self._next_slot = slot + self._min_interval
                        pause = slot - now
                        if pause <= 0:
                            self.in_flight += 1
                            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
                            return
                    else:
                        pause = cooldown
                time.sleep(pause)
                if cooldown <= 0:  # waited for our reserved start slot
                    with self._lock:
                        self.in_flight += 1
                        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
                    return
        except BaseException:
            self._sem.release()
            raise

    def release(self):
        with self._lock:
            self.in_flight -= 1
        self._sem.release()

    def penalize(self, seconds):
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + float(seconds))
            self.throttle_events += 1

    def snapshot(self):
        with self._lock:
            return {
                "max_concurrency": self.max_concurrency,
                "peak_in_flight": self.peak_in_flight,
                "throttle_events": self.throttle_events,
            }


class Qwen30B_Model:
    def __init__(self, llm_cfg, cfg=None):
        load_dotenv()
        self.llm_cfg = llm_cfg
        self.cfg = cfg
        try:
            self.api_key = os.environ["QWEN30B_API_KEY"]
            self.api_url = os.environ["QWEN30B_API_URL"]
        except KeyError as missing:
            raise RuntimeError(f"{missing.args[0]} is not set (expected in .env)") from None
        self.model_id = _opt(llm_cfg, "api_model", None) or os.environ["QWEN30B_MODEL"]
        self.temperature = float(_opt(llm_cfg, "temperature", 0.7))
        self.top_p = _opt(llm_cfg, "top_p", None)
        self.max_output_len = int(_opt(llm_cfg, "max_output_len", 1288))
        self.reward_max_tokens = int(_opt(llm_cfg, "reward_max_tokens", 16))
        self.max_workers = int(_opt(llm_cfg, "max_workers", 16))
        self.timeout = float(_opt(llm_cfg, "timeout", 90))
        self.retries = int(_opt(llm_cfg, "retries", 10))  # attempts per request before giving up
        self.max_concurrency = int(_opt(llm_cfg, "max_concurrency", 8))
        self.max_rps = float(_opt(llm_cfg, "max_rps", 0))
        self.rate_limit_retries = int(_opt(llm_cfg, "rate_limit_retries", 8))
        self._init_runtime_state()

    def _init_runtime_state(self):
        self.limiter = RateLimiter(self.max_concurrency, self.max_rps)
        self._lock = threading.Lock()
        self._tls = threading.local()  # which kind of call the current worker thread serves
        self.stats = {
            "requests": 0,
            "failed": 0,
            "retries": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "unparsed_rewards": 0,
            "last_error": None,
            "by_kind": {kind: _empty_usage() for kind in USAGE_KINDS},
        }

    def _kind_stats(self):
        kind = getattr(self._tls, "kind", "generation")
        return self.stats["by_kind"][kind]

    def usage_snapshot(self):
        """Copy of the cumulative counters. Subtract two snapshots to get one span's cost."""
        with self._lock:
            return {
                **{key: self.stats[key] for key in _USAGE_FIELDS},
                "by_kind": {kind: dict(values) for kind, values in self.stats["by_kind"].items()},
            }

    # The MCTS pickles trees that reference the model; locks cannot be pickled.
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_lock", None)
        state.pop("_tls", None)
        state.pop("stats", None)
        state.pop("limiter", None)
        state["api_key"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._init_runtime_state()

    # ------------------------------------------------------------------ HTTP
    def _build_body(self, messages, temperature, max_tokens, stop):
        body = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.top_p is not None:
            body["top_p"] = float(self.top_p)
        if stop:
            body["stop"] = [stop] if isinstance(stop, str) else list(stop)
        return body

    def _request(self, messages, temperature, max_tokens, stop=None):
        """One chat completion. Returns the text, or None after all retries failed."""
        data = json.dumps(self._build_body(messages, temperature, max_tokens, stop)).encode()
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.api_key,
        }
        error = None
        attempt = 0
        throttled = 0
        call_start = time.monotonic()
        self._tls.last_meta = None
        while True:
            self.limiter.acquire()
            try:
                request = urllib.request.Request(self.api_url, data=data, headers=headers)
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read())
                text = payload["choices"][0]["message"].get("content") or ""
                usage = payload.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                with self._lock:
                    for bucket in (self.stats, self._kind_stats()):
                        bucket["requests"] += 1
                        bucket["prompt_tokens"] += prompt_tokens
                        bucket["completion_tokens"] += completion_tokens
                # per-call meta, picked up by _sample() (the worker thread is the one that ran us)
                self._tls.last_meta = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "finish_reason": payload["choices"][0].get("finish_reason"),
                    "attempts": attempt + 1,
                    "latency_seconds": time.monotonic() - call_start,
                    "error": None,
                }
                return text
            except urllib.error.HTTPError as http_error:
                detail = http_error.read().decode("utf-8", "replace")[:200]
                error = f"HTTP {http_error.code}: {detail}"
                if http_error.code == 429 and throttled < self.rate_limit_retries:
                    throttled += 1
                    try:
                        wait = float(http_error.headers.get("Retry-After", ""))
                    except (TypeError, ValueError):
                        wait = min(2 ** throttled, 30)
                    self.limiter.penalize(wait)  # every thread backs off, not just this one
                    continue  # rate-limit waits do not consume the normal retry budget
                if http_error.code in _NON_RETRYABLE:
                    break
            except Exception as other:  # network error, timeout, bad JSON
                error = f"{type(other).__name__}: {other}"
            finally:
                self.limiter.release()
            attempt += 1
            if attempt >= self.retries:
                break
            with self._lock:
                self.stats["retries"] += 1
                self._kind_stats()["retries"] += 1
            time.sleep(min(2 ** attempt, 8))  # 2s, 4s, 8s, then 8s for every further retry
        with self._lock:
            for bucket in (self.stats, self._kind_stats()):
                bucket["requests"] += 1
                bucket["failed"] += 1
            self.stats["last_error"] = error
        self._tls.last_meta = {
            "prompt_tokens": 0, "completion_tokens": 0, "finish_reason": None,
            "attempts": attempt, "latency_seconds": time.monotonic() - call_start,
            "error": error,
        }
        return None

    def _sample(self, messages_batch, n, max_tokens, stop=None, kind="generation", temperature=None,
                meta_out=None):
        """n parallel samples per message. Returns [[str | None] * n for each message]."""
        n = max(1, int(n))
        jobs = [(i, messages) for i, messages in enumerate(messages_batch) for _ in range(n)]
        if not jobs:
            return []
        workers = max(1, min(self.max_workers, len(jobs)))

        request_temperature = self.temperature if temperature is None else float(temperature)

        def run(job):
            self._tls.kind = kind
            text = self._request(job[1], request_temperature, max_tokens, stop)
            return text, getattr(self._tls, "last_meta", None)

        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(run, jobs))
        grouped = [[] for _ in messages_batch]
        metas = [[] for _ in messages_batch]
        for (index, _), (text, meta) in zip(jobs, results):
            grouped[index].append(text)
            metas[index].append(meta)
        if meta_out is not None:  # optional: per-sample usage / finish_reason / error, aligned with grouped
            meta_out.extend(metas)
        return grouped

    # ------------------------------------------------------------ generation
    def get_response_batch(
        self, messages_batch, n=1, continue_final_message=False, stop_token=None, temperature=None,
        max_tokens=None, meta_out=None,
    ):
        if not messages_batch:
            return []
        for messages in messages_batch:
            if not messages:
                raise ValueError("empty messages passed to Qwen30B_Model")
        # max_tokens overrides max_output_len for this call only (default: unchanged behaviour)
        grouped = self._sample(
            messages_batch, n, int(max_tokens) if max_tokens else self.max_output_len,
            stop=stop_token, temperature=temperature, meta_out=meta_out,
        )
        # Convert Qwen30B's \boxed{} format to standard format for MCTS compatibility
        return [[_convert_boxed_to_standard(t.strip()) for t in texts if t is not None] for texts in grouped]

    def get_response(
        self,
        messages=None,
        json_format=None,
        is_evaluation=False,
        n=1,
        continue_final_message=False,
        top_logprobs=0,
        stop_token=None,
        temperature=None,
        max_tokens=None,
        **kwargs,
    ):
        if json_format is not None:
            raise ValueError("Qwen30B_Model does not support json_format / guided decoding")
        meta_out = []
        responses = self.get_response_batch(
            [messages], n=n, continue_final_message=continue_final_message, stop_token=stop_token,
            temperature=temperature, max_tokens=max_tokens, meta_out=meta_out,
        )[0]
        # "meta" has one entry per requested sample (failed requests included), so it can be longer
        # than "response", which only keeps the successful texts. Existing callers ignore this key.
        return {"response": responses, "meta": meta_out[0] if meta_out else []}

    # ---------------------------------------------------------------- reward
    def get_reward_batch(
        self, messages_batch, n=1, node_depth=8, is_p3pro=False, is_p3=False
    ):
        if not messages_batch:
            return []
        if is_p3 or is_p3pro:
            raise ValueError("Qwen30B_Model does not implement P3/P3Pro")
        grouped = self._sample(messages_batch, n, self.reward_max_tokens, kind="reward")
        rewards = []
        for texts in grouped:
            valid = [t for t in texts if t is not None]  # transport failures are excluded
            if not valid:
                raise RuntimeError(
                    f"all reward requests failed (last error: {self.stats['last_error']})"
                )
            yes = no = 0
            for text in valid:
                match = _YES_NO.search(text)  # search() finds first occurrence anywhere in text
                if match is None:
                    with self._lock:
                        self.stats["unparsed_rewards"] += 1
                elif match.group(1).lower() == "yes":
                    yes += 1
                else:
                    no += 1
            rewards.append({"yes_prob": yes / len(valid), "no_prob": no / len(valid)})
        return rewards

    def get_reward(
        self,
        messages=None,
        json_format=None,
        n=1,
        continue_final_message=False,
        top_logprobs=5,
        node_depth=8,
        is_p3=False,
        is_p3pro=False,
        **kwargs,
    ):
        return self.get_reward_batch(
            [messages], n=n, node_depth=node_depth, is_p3=is_p3, is_p3pro=is_p3pro
        )[0]
