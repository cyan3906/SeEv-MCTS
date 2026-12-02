import pickle
from types import SimpleNamespace

import pytest

from mllms.deepseek_model import DeepSeek_Model


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_URL", "http://127.0.0.1:9/v2/chat/completions")
    monkeypatch.setenv("DEEPSEEK_MODEL", "test-model")
    cfg = SimpleNamespace(name="deepseek", temperature=0.7, top_p=0.95, max_output_len=100,
                          reward_max_tokens=8, max_workers=4, retries=1)
    return DeepSeek_Model(cfg)


def scripted(model, monkeypatch, fn):
    calls = []

    def fake(messages, temperature, max_tokens, stop=None):
        calls.append({"messages": messages, "temperature": temperature,
                      "max_tokens": max_tokens, "stop": stop})
        return fn(messages, len(calls))

    monkeypatch.setattr(model, "_request", fake)
    return calls


def test_body_omits_stop_when_absent_and_wraps_string_stop(model):
    assert "stop" not in model._build_body([{"role": "user", "content": "x"}], 0.7, 8, None)
    assert "stop" not in model._build_body([{"role": "user", "content": "x"}], 0.7, 8, [])
    assert model._build_body([], 0.7, 8, "Sub-question 2:")["stop"] == ["Sub-question 2:"]
    body = model._build_body([], 0.7, 8, None)
    assert body["model"] == "test-model" and body["top_p"] == 0.95 and "n" not in body


def test_get_response_always_returns_a_list_of_n_texts_and_keeps_prefill(model, monkeypatch):
    calls = scripted(model, monkeypatch, lambda m, i: f"  answer {i}  ")
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Sub-question 1:"}]

    out = model.get_response(messages=messages, n=3, continue_final_message=True,
                             stop_token="Sub-question 2:")

    assert len(out["response"]) == 3 and all(isinstance(t, str) for t in out["response"])
    assert out["response"][0].startswith("answer")  # stripped
    assert len(calls) == 3
    assert all(c["messages"] is messages and c["stop"] == "Sub-question 2:" for c in calls)

    single = model.get_response(messages=messages, n=1)
    assert isinstance(single["response"], list) and len(single["response"]) == 1


def test_response_batch_preserves_message_order(model, monkeypatch):
    scripted(model, monkeypatch, lambda m, i: m[0]["content"])
    batch = [[{"role": "user", "content": f"msg{k}"}] for k in range(5)]

    out = model.get_response_batch(batch, n=2)

    assert out == [[f"msg{k}", f"msg{k}"] for k in range(5)]


def test_generation_drops_failed_samples_instead_of_misaligning(model, monkeypatch):
    scripted(model, monkeypatch, lambda m, i: None if m[0]["content"] == "bad" else "ok")
    batch = [[{"role": "user", "content": "good"}], [{"role": "user", "content": "bad"}]]

    assert model.get_response_batch(batch, n=2) == [["ok", "ok"], []]


@pytest.mark.parametrize(
    "text, expected",
    [("Yes", "yes"), ("Yes. We need it.", "yes"), ("**Yes**", "yes"), ("yes, because", "yes"),
     ("No", "no"), ("No. Too hard.", "no"), ("**No**", "no"), ("  no", "no"),
     ("Maybe", None), ("Note that", None), ("Yesterday", None), ("", None)],
)
def test_reward_parsing_uses_leading_yes_no_word_only(model, monkeypatch, text, expected):
    scripted(model, monkeypatch, lambda m, i: text)

    reward = model.get_reward_batch([[{"role": "user", "content": "q"}]], n=4)[0]

    assert reward["yes_prob"] == (1.0 if expected == "yes" else 0.0)
    assert reward["no_prob"] == (1.0 if expected == "no" else 0.0)
    assert model.stats["unparsed_rewards"] == (4 if expected is None else 0)


def test_reward_mixed_samples_and_transport_failures_are_excluded(model, monkeypatch):
    replies = iter(["Yes", "Yes", "No", None])  # 4 samples for one message, one transport failure
    scripted(model, monkeypatch, lambda m, i: next(replies))
    model.max_workers = 1  # deterministic order

    reward = model.get_reward_batch([[{"role": "user", "content": "q"}]], n=4)[0]

    assert reward == {"yes_prob": pytest.approx(2 / 3), "no_prob": pytest.approx(1 / 3)}


def test_reward_raises_when_every_request_failed(model, monkeypatch):
    scripted(model, monkeypatch, lambda m, i: None)

    with pytest.raises(RuntimeError, match="all reward requests failed"):
        model.get_reward_batch([[{"role": "user", "content": "q"}]], n=3)


def test_reward_uses_reward_max_tokens_and_rejects_p3(model, monkeypatch):
    calls = scripted(model, monkeypatch, lambda m, i: "Yes")
    model.get_reward_batch([[{"role": "user", "content": "q"}]], n=1)
    assert calls[0]["max_tokens"] == 8 and calls[0]["stop"] is None
    with pytest.raises(ValueError):
        model.get_reward_batch([[{"role": "user", "content": "q"}]], is_p3pro=True)


def test_json_format_is_rejected_explicitly(model):
    with pytest.raises(ValueError, match="json_format"):
        model.get_response(messages=[{"role": "user", "content": "q"}], json_format=object())


def test_model_is_picklable_without_leaking_the_api_key(model):
    restored = pickle.loads(pickle.dumps(model))

    assert restored.api_key is None
    assert restored.stats["requests"] == 0
    assert restored.model_id == "test-model"


# ---------------------------------------------------------------- rate limiting
import io
import threading
import time
import urllib.error

from mllms.deepseek_model import RateLimiter


def test_limiter_never_exceeds_max_concurrency():
    limiter = RateLimiter(max_concurrency=3)
    active, peak, guard = 0, 0, threading.Lock()

    def work():
        nonlocal active, peak
        limiter.acquire()
        try:
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.03)
            with guard:
                active -= 1
        finally:
            limiter.release()

    threads = [threading.Thread(target=work) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    assert peak <= 3
    assert limiter.snapshot()["peak_in_flight"] <= 3
    assert limiter.in_flight == 0


def test_limiter_caps_requests_per_second():
    limiter = RateLimiter(max_concurrency=8, max_rps=20)  # one start every 50 ms
    starts = []

    def work():
        limiter.acquire()
        starts.append(time.monotonic())
        limiter.release()

    begin = time.monotonic()
    threads = [threading.Thread(target=work) for _ in range(10)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    assert time.monotonic() - begin >= 0.4  # 10 starts need >= 9 intervals of 50 ms
    starts.sort()
    # wake-up jitter can shave a few ms off one gap; the total span is the real guarantee
    assert starts[-1] - starts[0] >= 0.40
    assert all(b - a >= 0.02 for a, b in zip(starts, starts[1:]))


def test_penalize_delays_every_waiting_thread():
    limiter = RateLimiter(max_concurrency=4)
    limiter.penalize(0.3)
    begin = time.monotonic()
    limiter.acquire()
    limiter.release()

    assert time.monotonic() - begin >= 0.25
    assert limiter.snapshot()["throttle_events"] == 1


def _http_429(retry_after="0.05"):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("http://x", 429, "Too Many Requests", headers, io.BytesIO(b"slow down"))


class _Reply:
    def __init__(self, body):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


OK_BODY = b'{"choices":[{"message":{"content":"Yes"}}],"usage":{"prompt_tokens":5,"completion_tokens":1}}'


def test_429_is_retried_with_global_backoff_and_does_not_use_up_normal_retries(model, monkeypatch):
    model.retries = 1  # a single normal attempt
    seen = iter([_http_429(), _http_429(), None])

    def fake_urlopen(request, timeout=None):
        err = next(seen)
        if err is not None:
            raise err
        return _Reply(OK_BODY)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    assert model._request([{"role": "user", "content": "q"}], 0.7, 8) == "Yes"
    assert model.limiter.snapshot()["throttle_events"] == 2
    assert model.stats["failed"] == 0 and model.limiter.in_flight == 0


def test_persistent_429_gives_up_after_rate_limit_retries(model, monkeypatch):
    model.rate_limit_retries = 2

    def fake_urlopen(request, timeout=None):
        raise _http_429(retry_after="0.01")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    assert model._request([{"role": "user", "content": "q"}], 0.7, 8) is None
    assert model.stats["failed"] == 1 and "429" in model.stats["last_error"]
    assert model.limiter.in_flight == 0  # slot was released on every path


def test_end_to_end_concurrency_is_bounded_by_the_limiter(model, monkeypatch):
    model.limiter = RateLimiter(max_concurrency=2)
    model.max_workers = 8
    active, peak, guard = 0, 0, threading.Lock()

    def fake_urlopen(request, timeout=None):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with guard:
            active -= 1
        return _Reply(OK_BODY)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    rewards = model.get_reward_batch([[{"role": "user", "content": "q"}]] * 4, n=3)

    assert len(rewards) == 4 and all(r["yes_prob"] == 1.0 for r in rewards)
    assert peak <= 2


# ------------------------------------------------------------ retry back-off 2/4/8
def test_transport_failures_back_off_2_4_8_then_succeed(model, monkeypatch):
    model.retries = 10
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    replies = iter([ConnectionResetError("reset"), TimeoutError("slow"),
                    urllib.error.HTTPError("http://x", 502, "Bad Gateway", {}, io.BytesIO(b"x")),
                    ConnectionResetError("reset"), None])

    def fake_urlopen(request, timeout=None):
        item = next(replies)
        if item is not None:
            raise item
        return _Reply(OK_BODY)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    assert model._request([{"role": "user", "content": "q"}], 0.7, 8) == "Yes"
    assert sleeps == [2, 4, 8, 8]
    assert model.stats["retries"] == 4 and model.stats["failed"] == 0


def test_gives_up_after_configured_attempts_and_records_it(model, monkeypatch):
    model.retries = 4
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    def always_fail(request, timeout=None):
        raise ConnectionResetError("reset")

    monkeypatch.setattr("urllib.request.urlopen", always_fail)

    assert model._request([{"role": "user", "content": "q"}], 0.7, 8) is None
    assert sleeps == [2, 4, 8]  # 4 attempts -> 3 waits
    assert model.stats["failed"] == 1 and "ConnectionResetError" in model.stats["last_error"]


def test_bad_request_is_not_retried(model, monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    def bad(request, timeout=None):
        raise urllib.error.HTTPError("http://x", 400, "Bad Request", {}, io.BytesIO(b"nope"))

    monkeypatch.setattr("urllib.request.urlopen", bad)

    assert model._request([{"role": "user", "content": "q"}], 0.7, 8) is None
    assert sleeps == [] and model.stats["failed"] == 1
