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
    assert audits == ["request", "http_response"] * 2


@pytest.mark.parametrize("reported,expected", [({}, None), ({"reasoning_effort": "low"}, "low"),
    ({"extra_content": {"google": {"thinkingConfig": {"thinkingLevel": "HIGH"}}}}, "HIGH")])
def test_response_metadata_not_inferred_from_request(reported, expected):
    def handle(_):
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant"},
                                                      "finish_reason": "length"}], **reported})
    provider = ChatProvider("http://local/v1", "fake", client=httpx.Client(transport=httpx.MockTransport(handle)))
    reply = provider.complete([], [], {"reasoning_effort": "medium"}, lambda *args: None)
    assert reply.finish_reason == "length" and reply.reasoning_effort == expected
