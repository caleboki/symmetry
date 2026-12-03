import httpx
import pytest
from symworlds.agent.provider import ChatProvider, Quota, Limits, QuotaPause


def test_quota_survives_restart_and_resets(tmp_path):
    path = tmp_path / "quota"
    q = Quota(path, Limits(2, 10, 2))
    now = 1800000000
    assert q.reserve(6, now) == 0
    assert q.reserve(6, now + 1) == 59
    assert q.reserve(6, now + 60) == 0
    with pytest.raises(QuotaPause) as exc:
        Quota(path, q.limits).reserve(1, now + 61)
    assert q.reserve(1, exc.value.resume_at) == 0


def test_http_retry(monkeypatch):
    statuses = iter([429, 200])
    def handle(request):
        return httpx.Response(next(statuses), json={"choices": [{"message": {"role": "assistant"}}]})
    monkeypatch.setattr("time.sleep", lambda delay: None)
    provider = ChatProvider("http://local/v1", "fake", client=httpx.Client(transport=httpx.MockTransport(handle)))
    audits = []
    msg, _, _ = provider.complete([], [], {}, lambda kind, data: audits.append(kind))
    assert msg["role"] == "assistant"
    assert audits == ["request", "http_response", "retry_wait", "request", "http_response"]


def test_gemma_16k_minute_reconciles_each_attempt(tmp_path, monkeypatch):
    from symworlds.agent.provider import GEMINI_URL
    quota = Quota(tmp_path / "quota", Limits(30, 16000, 14400))
    waits, sent = [], []
    start = 1800000000
    monkeypatch.setattr("time.time", lambda: start + sum(waits))
    monkeypatch.setattr("time.sleep", waits.append)

    def handle(request):
        assert len(request.content) > 16000
        sent.append(sum(waits))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant"}}],
                                        "usage": dict(prompt_tokens=3500, completion_tokens=200, total_tokens=3700)})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        provider = ChatProvider(GEMINI_URL, "gemma-4-26b-a4b-it", quota=quota, client=client)
        for _ in range(5):
            provider.complete([{"role": "user", "content": "x" * 16500}], [], {}, lambda *args: None)
    assert sent == [0, 0, 0, 0, 60]
    with quota.connect() as db:
        assert db.execute("SELECT total_tokens FROM usage").fetchall() == [(3700,)] * 5


def test_retry_keeps_estimate_until_usage_is_known(tmp_path, monkeypatch):
    from symworlds.agent.provider import GEMINI_URL
    quota = Quota(tmp_path / "quota", Limits(30, 16000, 14400))
    waits = []
    monkeypatch.setattr("time.time", lambda: 1800000000 + sum(waits))
    monkeypatch.setattr("time.sleep", waits.append)
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}),
                      httpx.Response(200, json={"choices": [{"message": {"role": "assistant"}}],
                                                "usage": dict(prompt_tokens=200, completion_tokens=250,
                                                              total_tokens=450)})])
    with httpx.Client(transport=httpx.MockTransport(lambda _: next(responses))) as client:
        provider = ChatProvider(GEMINI_URL, "gemma-4-26b-a4b-it", quota=quota, client=client)
        provider.complete([], [], {}, lambda *args: None)
    assert waits == [3]
    with quota.connect() as db:
        rows = db.execute("SELECT tokens, total_tokens FROM attempts LEFT JOIN usage "
                          "ON attempts.rowid = attempt_id ORDER BY at").fetchall()
    (estimate, unknown), (retry_estimate, actual) = rows
    assert estimate == retry_estimate and unknown is None and actual == 450
    assert quota.reserve_attempt(16000 - estimate - 450 + 1, 1800000003, keep_estimate=False) == (57, None)


def test_flash_lite_retains_byte_estimate_floor(tmp_path):
    from symworlds.agent.provider import GEMINI_URL
    quota = Quota(tmp_path / "quota", Limits(30, 16000, 14400))
    response = httpx.Response(200, json={"choices": [{"message": {"role": "assistant"}}],
                                         "usage": dict(prompt_tokens=3000, completion_tokens=50, total_tokens=3050)})
    with httpx.Client(transport=httpx.MockTransport(lambda _: response)) as client:
        provider = ChatProvider(GEMINI_URL, "gemini-3.5-flash-lite", quota=quota, client=client)
        provider.complete([{"role": "user", "content": "x" * 12000}], [], {}, lambda *args: None)
    with quota.connect() as db:
        at, estimate = db.execute("SELECT at, tokens FROM attempts").fetchone()
    assert estimate > 12000
    assert quota.reserve(4000, at + 1) == 59


def test_context_guard_at_exact_limit_and_first_request(tmp_path):
    from symworlds.agent.provider import ContextLimit, PromptUsage, estimate_prompt_tokens
    prior = [{"role": "user", "content": "old" * 1000}]
    added = [{"role": "tool", "content": "measurement"}]
    old_tool, new_tool = {"name": "submit"}, {"name": "observe"}
    messages = prior + added
    tools = [old_tool, new_tool]
    previous = PromptUsage(800, len(prior), [old_tool])
    limit = 800 + estimate_prompt_tokens(added, [new_tool])
    quota = Quota(tmp_path / "quota", Limits(30, limit, 14400))
    assert estimate_prompt_tokens(messages, tools, previous) == limit
    response = httpx.Response(200, json={"choices": [{"message": {"role": "assistant"}}]})
    requests = []
    def handle(request):
        requests.append(request)
        return response
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        provider = ChatProvider("http://local", "gemma-test", quota=quota, client=client)
        with pytest.raises(ContextLimit):
            provider.complete(messages, tools, {}, lambda *args: None)
        provider.complete(messages, tools, {}, lambda *args: None, previous_prompt=previous)
    with quota.connect() as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone() == (1,)
    assert len(requests) == 1


@pytest.mark.parametrize("reported,expected", [({}, None), ({"reasoning_effort": "low"}, "low"),
    ({"extra_content": {"google": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}, "HIGH")])
def test_response_metadata_not_inferred_from_request(reported, expected):
    def handle(_):
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant"},
                                                      "finish_reason": "length"}], **reported})
    provider = ChatProvider("http://local/v1", "fake", client=httpx.Client(transport=httpx.MockTransport(handle)))
    reply = provider.complete([], [], {"reasoning_effort": "medium"}, lambda *args: None)
    assert reply.finish_reason == "length" and reply.reasoning_effort == expected


@pytest.mark.parametrize("recovers", [True, False])
def test_503_retry_schedule(recovers, monkeypatch, capsys):
    from symworlds.agent.provider import InfrastructureError
    sleeps, waits, requests = [], [], []
    now = 1800000000
    monkeypatch.setattr("time.time", lambda: now + sum(sleeps))
    monkeypatch.setattr("time.sleep", sleeps.append)

    def handle(request):
        requests.append(request.content)
        if recovers and len(requests) == 5:
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant"}}]})
        return httpx.Response(503)
    def audit(kind, data):
        if kind == "retry_wait":
            waits.append(data)
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        provider = ChatProvider("http://mock/v1", "fake", client=client)
        if recovers:
            assert provider.complete([], [], {}, audit).message["role"] == "assistant"
        else:
            with pytest.raises(InfrastructureError, match="503 retries exhausted"):
                provider.complete([], [], {}, audit)
    assert sleeps == [w["seconds"] for w in waits] == [30, 60, 120, 300]
    assert len(requests) == 5 and len(set(requests)) == 1
    output = capsys.readouterr().out
    assert output.count("] Wait ") == output.count("] Resume:") == 4
