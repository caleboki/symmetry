import json
import pytest
from symworlds import World
from symworlds.agent.loop import run_session
from symworlds.agent.provider import InfrastructureError


class Recorded:
    model = "mock"
    def complete(self, messages, tools, decoding, audit):
        if len(messages) > 3 and not self.interrupted:
            self.interrupted = True
            raise InfrastructureError("temporary")
        args = {"hypothesis": dict(radial_force="0", extra_force=None, python_force="(0,0)",
                                   symmetries=[], conserved_quantities=[]), "explanation": "No force."}
        fn = dict(name="submit", arguments=json.dumps(args))
        return dict(role="assistant", tool_calls=[dict(id="id", type="function", function=fn)]), {"completion_tokens": 1}, self.model


def test_resume_rounds(tmp_path):
    provider = Recorded()
    provider.interrupted = False
    def run():
        return run_session(provider, World("fractional"), "baseline", 0, "calibration",
                           root=tmp_path, decoding={"max_tokens": 100}, token_budget=200)
    with pytest.raises(InfrastructureError):
        run()
    assert run() == run() == {"status": "complete", "round": 8, "calls_used": 0, "format_errors": 0}
    events = [json.loads(line) for line in next(tmp_path.rglob("*.jsonl")).read_text().splitlines()]
    assert [e["data"]["round"] for e in events if e["kind"] == "tool"] == list(range(9))


@pytest.mark.parametrize("metered", [True, False])
def test_context_limit_is_terminal_and_restored_on_resume(tmp_path, metered):
    import httpx
    from scripts.analyze import analyze, read_sessions
    from symworlds.agent.provider import ChatProvider, GEMINI_URL, Limits, Quota
    from symworlds.agent.scripted import power_submission

    model = "gemma-4-26b-a4b-it"
    quota = Quota(tmp_path / "quota", Limits(30, 16000, 14400)) if metered else None
    requests = []
    def handle(request):
        requests.append(request)
        assert not metered or len(requests) == 1
        call = dict(id="call", type="function", function=dict(name="submit", arguments=json.dumps(power_submission())))
        return httpx.Response(200, json={"choices": [{"message": dict(role="assistant", tool_calls=[call])}],
                                        "usage": dict(prompt_tokens=15998, completion_tokens=1, total_tokens=15999)})

    def run():
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            provider = ChatProvider(GEMINI_URL, model, quota=quota, client=client)
            return run_session(provider, World("inverse_square"), "falsify_tool", 1, "pilot", root=tmp_path,
                               decoding={"max_tokens": 4096}, token_budget=15300)

    result = run()
    if not metered:
        assert result["status"] == "complete" and len(requests) == 9
        return
    assert result["status"] == "context_limit" and result["round"] == 1
    assert result["estimated_prompt_tokens"] > result["tpm"] == 16000
    path, = tmp_path.rglob("*.jsonl")
    lines = path.read_bytes().splitlines(keepends=True)
    assert [json.loads(line)["kind"] for line in lines[-2:]] == ["prompt", "end"]
    # Crash after the previous tool result. The reconstructed guard must make
    # exactly the same decision before reserving a request, including on rerun.
    path.write_bytes(b"".join(lines[:-2]))
    assert run() == run() == result and len(requests) == 1
    assert path.read_bytes() == b"".join(lines)
    with quota.connect() as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone() == (1,)
    rows = read_sessions(tmp_path, model, "pilot")
    assert rows[0]["rerun"] is False and rows[0]["mechanism_recovery"] is False
    counts = analyze(rows, draws=5)["counts"]["falsify_tool"]
    assert counts["failures"] == {"context_limit": 1} and counts["infrastructure_interruptions"] == 0


def test_resume_committed_experiment(tmp_path):
    from symworlds.agent.scripted import Scripted
    kwargs = dict(decoding={"max_tokens": 1024}, token_budget=8000)
    world = World("linear")
    provider = Scripted("asf")
    run_session(provider, world, "falsify_tool", 5, "calibration", root=tmp_path, **kwargs)
    path = next(tmp_path.rglob("*.jsonl"))
    content = path.read_bytes().splitlines(keepends=True)
    index = next(i for i, line in enumerate(content)
                 if json.loads(line)["kind"] == "tool" and json.loads(line)["data"]["name"] == "asf_test")
    for committed in (index, index + 1):
        path.write_bytes(b"".join(content[:committed]))
        result = run_session(provider, world, "falsify_tool", 5, "calibration", root=tmp_path, **kwargs)
        assert result["calls_used"] == 2
        assert path.read_bytes() == b"".join(content)


def test_resume_terminal_message(tmp_path):
    from symworlds.agent.scripted import Scripted
    provider = Scripted("missing")
    def run():
        return run_session(provider, World("linear"), "baseline", 0, "calibration", root=tmp_path,
                           decoding={"max_tokens": 100}, token_budget=8000)
    assert run()["status"] == "missing_submission"
    path = next(tmp_path.rglob("*.jsonl"))
    content = path.read_bytes()
    path.write_bytes(b"".join(content.splitlines(keepends=True)[:-1]))
    assert run()["status"] == "missing_submission"
    assert content == path.read_bytes()


@pytest.mark.parametrize("fault", ["text", "invalid_json", "bad_schema", "bad_expression", "mixed",
                                    "round_zero", "bad_experiment"])
def test_two_retries_and_reset(tmp_path, fault):
    from symworlds.agent.scripted import Scripted
    class Repair(Scripted):
        def complete(self, messages, tools, decoding, audit):
            current = next(m["content"] for m in reversed(messages) if m["role"] == "user"
                           and " of 8." in m["content"])
            index = int(current.split()[1])
            n = sum(m["content"].startswith(f"Round {index} format") if m["role"] == "user"
                    else f"Round {index} format" in (m.get("content") or "") and m["role"] == "tool"
                    for m in messages)
            msg, usage, model = super().complete(messages, tools, decoding, audit)
            if index in (0, 1) and n < (4 if fault == "mixed" else 2):
                call = msg["tool_calls"][0]
                fn = call["function"]
                if fault == "text":
                    msg = dict(role="assistant", content="A hypothesis")
                elif fault == "invalid_json":
                    fn["arguments"] = "["
                elif fault == "bad_schema":
                    fn["arguments"] = "{}"
                elif fault == "bad_expression":
                    args = json.loads(fn["arguments"])
                    args["hypothesis"]["radial_force"] = "r."
                    fn["arguments"] = json.dumps(args)
                elif fault == "mixed":
                    msg["tool_calls"].insert(0, dict(id="second", function=dict(name="observe", arguments="{}")))
                elif fault in ("round_zero", "bad_experiment"):
                    fn.update(name="observe", arguments="{}")
            return msg, usage, model
    result = run_session(Repair("newton"), World("linear"), "baseline", 1, "calibration",
                         root=tmp_path, decoding={"max_tokens": 1024}, token_budget=16000)
    assert result["status"] == "complete" and result["calls_used"] == 0 and result["format_errors"] == 4
    events = [json.loads(l) for l in next(tmp_path.rglob("*.jsonl")).read_text().splitlines()]
    for i, event in enumerate(events):
        if event["kind"] == "format_error":
            calls = events[i-1]["data"]["message"].get("tool_calls", [])
            feedback = event["data"]["feedback"]
            assert [m["tool_call_id"] for m in feedback if m["role"] == "tool"] == [c["id"] for c in calls]


def test_format_budget_survives_resume(tmp_path):
    from symworlds.agent.scripted import Scripted
    provider = Scripted("invalid_json")
    def run():
        return run_session(provider, World("linear"), "baseline", 0, "calibration", root=tmp_path,
                           decoding={"max_tokens": 1024}, token_budget=8000)
    result = run()
    assert result["format_errors"] == 3 and result["status"] == "invalid_code"
    path = next(tmp_path.rglob("*.jsonl"))
    content = path.read_bytes().splitlines(keepends=True)
    i = next(i for i, line in enumerate(content) if json.loads(line)["kind"] == "format_error")
    for cut in [i, i+1]:
        path.write_bytes(b"".join(content[:cut]))
        assert run() == result and path.read_bytes() == b"".join(content)


def test_thinking_charged_to_remaining_budget(tmp_path):
    from symworlds.agent.scripted import Scripted
    limits = []
    class Thinking(Scripted):
        def complete(self, messages, tools, decoding, audit):
            limits.append(decoding["max_tokens"])
            msg, _, model = super().complete(messages, tools, decoding, audit)
            spent = min(11, decoding["max_tokens"])
            return msg, dict(prompt_tokens=9, completion_tokens=1, total_tokens=9+spent), model
    result = run_session(Thinking("newton"), World("linear"), "baseline", 0, "calibration",
                         root=tmp_path, decoding={"max_tokens": 15}, token_budget=25)
    assert limits == [15, 14, 3] and result["status"] == "missing_submission"


def test_signed_assistant_history_survives_format_retry_and_resume(tmp_path):
    import httpx
    from symworlds.agent.provider import ChatProvider, GEMINI_URL
    from symworlds.agent.scripted import power_submission

    model = "gemini-3.5-flash-lite"
    replies = []
    retry_messages = None

    def handle(request):
        nonlocal retry_messages
        messages = json.loads(request.content)["messages"]
        assert [m for m in messages if m["role"] == "assistant"] == replies
        step = len(replies)
        if step == 3:
            # The loop rejected the previous submit. Interrupt its retry at the wire.
            assert messages[-1]["tool_call_id"] == "call-2"
            assert "error" in json.loads(messages[-1]["content"])
            if retry_messages is None:
                retry_messages = messages
                return httpx.Response(429, headers={"Retry-After": "120"})
            assert messages == retry_messages

        name, args = "submit", power_submission()
        if step == 1:
            name, args = "observe", {"states0": [[1, 0, 0, 1]], "times": [0]}
        elif step == 2:
            args = {}  # Valid JSON, invalid submission schema.
        fn = {"name": name, "arguments": json.dumps(args, indent=2)}
        signed = {"id": f"call-{step}", "type": "function", "function": fn,
                  "extra_content": {"google": {"thought_signature": f"opaque+/{step}=="}}}
        calls = [signed]
        if step == 1:
            # In a parallel batch the signature can appear only on the first call.
            calls.append({"id": "parallel", "type": "function", "function": fn})
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        replies.append(message)
        return httpx.Response(200, json={"model": model,
            "choices": [{"message": message, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}})

    def run():
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            provider = ChatProvider(GEMINI_URL, model, client=client)
            return run_session(provider, World("linear"), "baseline", 101, "calibration",
                               root=tmp_path, decoding={"max_tokens": 100}, token_budget=1000)

    from symworlds.agent.provider import QuotaPause
    with pytest.raises(QuotaPause):
        run()
    result = run()
    assert result["status"] == "complete" and result["format_errors"] == 1 and result["calls_used"] == 2
    journal = next(tmp_path.rglob("*.jsonl")).read_text().splitlines()
    assert [e["data"]["message"] for e in map(json.loads, journal) if e["kind"] == "assistant"] == replies


@pytest.mark.parametrize("model", ["gemma-4-26b-a4b-it", "gemini-3.5-flash-lite"])
def test_thought_history_on_wire_and_in_journal(tmp_path, model):
    import httpx
    from symworlds.agent.provider import ChatProvider, GEMINI_URL, QuotaPause
    from symworlds.agent.scripted import power_submission

    call = {"id": "signed-0", "type": "function",
            "function": {"name": "submit", "arguments": json.dumps(power_submission())},
            "extra_content": {"google": {"thought_signature": "opaque+/=="}}}
    flag = {"google": {"thought": True}}
    raw = [
        dict(role="assistant", content="\n<thought>one\n<thought>two</thought>three</thought>\n",
             tool_calls=[call], extra_content=flag),
        dict(role="assistant", content=" left<thought>a</thought>\nmid<thought>b</thought> right <thought>unfinished",
             extra_content={"google": {"thought": True, "other": 1}, "vendor": 2}),
        dict(role="assistant", content="<thought>unfinished\nreasoning", extra_content=flag),
        dict(role="assistant", content="visible<thought>cut short", extra_content=flag),
    ]
    expected = [
        dict(role="assistant", content=None, tool_calls=[call]),
        dict(role="assistant", content=" left\nmid right ", extra_content={"google": {"other": 1}, "vendor": 2}),
        dict(role="assistant", content=""),
        dict(role="assistant", content="visible"),
    ] if model.startswith("gemma-") else raw
    usage = dict(prompt_tokens=10, completion_tokens=1, total_tokens=17)
    attempts = []

    def handle(request):
        payload = json.loads(request.content)
        history = [m for m in payload["messages"] if m["role"] == "assistant"]
        step = len(history)
        assert history == expected[:step]
        assert payload["max_tokens"] == 28 - step * 7
        if step == 2 and step not in attempts:
            attempts.append(step)
            return httpx.Response(429, headers={"Retry-After": "120"})
        attempts.append(step)
        return httpx.Response(200, json={"model": model, "usage": usage,
            "choices": [{"message": raw[step], "finish_reason": "tool_calls" if step == 0 else "length"}]})

    def run():
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            return run_session(ChatProvider(GEMINI_URL, model, client=client), World("linear"), "baseline",
                               101, "calibration", root=tmp_path, decoding={"max_tokens": 100}, token_budget=28)

    with pytest.raises(QuotaPause):
        run()
    result = run()
    assert attempts == [0, 1, 2, 2, 3]
    assert result["status"] == "missing_submission" and result["format_errors"] == 3
    path, = tmp_path.rglob("*.jsonl")
    replies = [e["data"] for e in map(json.loads, path.read_bytes().splitlines()) if e["kind"] == "assistant"]
    assert [r["message"] for r in replies] == raw
    assert all(r["usage"] == usage for r in replies)
