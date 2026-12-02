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
