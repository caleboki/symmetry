import json
import pytest
from scripts.run_pilot import main, parser, run
from symworlds.agent.provider import QuotaPause, generated_tokens
from symworlds.agent.scripted import Scripted
from symworlds.pilot import grid


def test_grid_preview_no_key(tmp_path, monkeypatch):
    plan = list(grid(range(3)))
    assert len(set(plan)) == 72
    assert len({s for _, _, s, _ in plan[:5]}) == 4
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert main(["--tag", "calibration", "--dry-run", "--root", str(tmp_path), "--limit", "5"]) == 0
    assert not list(tmp_path.iterdir())


def test_resume_limit_usage_and_quota(tmp_path, capsys):
    args = parser().parse_args(["--tag", "pilot", "--model", "scripted_newton", "--root", str(tmp_path),
                                "--limit", "1"])
    class Paused(Scripted):
        def complete(self, *args):
            raise QuotaPause(2000000000)
    assert run(args, Paused("newton")) == 0
    assert "Quota pause" in capsys.readouterr().out
    assert run(args) == 0
    path, = tmp_path.rglob("*.jsonl")
    data = path.read_bytes()
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["responses"] == 9 and result["budget_tokens"] == result["completion_tokens"] > 0
    assert run(args) == 0 and path.read_bytes() == data


def test_thinking_accounting_conventions():
    assert generated_tokens(dict(prompt_tokens=9, completion_tokens=3, total_tokens=20)) == 11
    assert generated_tokens(dict(prompt_tokens=9, completion_tokens=11, total_tokens=20)) == 11


def test_tag_budgets_and_seeds(tmp_path, capsys):
    import pytest
    for tag, seed, budget in [("calibration", 101, 131072), ("pilot", 1, 2250)]:
        args = ["--tag", tag, "--root", str(tmp_path), "--model", "scripted_newton"]
        assert main(args + ["--limit", "1"]) == 0
        path, = tmp_path.glob(f"*/{tag}/*/*/seed*.jsonl")
        header = json.loads(path.read_bytes().splitlines()[0])["data"]
        assert (header["seed"], header["token_budget"]) == (seed, budget)
        with pytest.raises(SystemExit):
            main(args + ["--seeds", str(1 if tag == "calibration" else 101), "--dry-run"])
    capsys.readouterr()
    main(["--tag", "pilot", "--dry-run"])
    lines = capsys.readouterr().out.splitlines()[1:]
    assert len(lines) == 72 and {line.split("seed=")[1] for line in lines} == {"1","2","3"}


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "gemma-4-26b-a4b-it"])
def test_calibration_report_and_pending_proposal(model, tmp_path, monkeypatch, capsys):
    from scripts import run_pilot
    from symworlds.agent.provider import ChatReply
    class MockGemini(Scripted):
        def complete(self, messages, tools, decoding, audit):
            msg, _, _ = super().complete(messages, tools, decoding, audit)
            prior = len(messages) == 2
            if prior:
                msg = {"role": "assistant", "content": "Partial reply"}
            usage = dict(prompt_tokens=20 if prior else 10, completion_tokens=2,
                         total_tokens=26 if prior else 22)
            return ChatReply(msg, usage, self.model, "length" if prior else "tool_calls",
                             None if prior else "low")
    monkeypatch.setattr(run_pilot, "ROOT", tmp_path / "project")
    log = tmp_path / "AMENDMENTS.md"
    log.write_text("# Implementation clarifications\n")
    args = parser().parse_args(["--model", model, "--tag", "calibration", "--limit", "5",
                                "--root", str(tmp_path / "runs")])
    mock = MockGemini("newton")
    mock.model = args.model
    assert run(args, mock) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert len(rows) == 5
    for r in rows:
        assert (r["responses"], r["prompt_tokens"], r["generated_tokens"]) == (10, 110, 114)
        assert r["largest_request"] == dict(response=1, round=0, prompt_tokens=20, generated_tokens=6, total_tokens=26)
        assert r["truncated_replies"] == [dict(response=1, round=0, finish_reason="length")]
        assert r["reported_reasoning_effort"] == {"low": 9} and r["max_generated_tokens"] == 12
    journal = next((tmp_path / "runs").rglob("*.jsonl")).read_text().splitlines()
    replies = [e["data"] for e in map(json.loads, journal) if e["kind"] == "assistant"]
    assert [r["finish_reason"] for r in replies] == ["length"] + ["tool_calls"] * 9
    assert replies[0]["reasoning_effort"] is None
    original = log.read_text()
    assert "Pending Caleb's approval | 200 generated tokens" in original
    assert "1.5 × the calibration maximum of 114, rounded up to the next multiple of 50" in original
    assert f"five {model} calibration sessions with seed 101" in original
    assert run(args, mock) == 0 and log.read_text() == original


def test_keep_going_resumes_experiments_and_continues_grid(tmp_path, monkeypatch, capsys):
    from symworlds.agent.provider import InfrastructureError

    waits = []
    monkeypatch.setattr("time.time", lambda: 1800000000 + sum(waits))
    monkeypatch.setattr("time.sleep", waits.append)

    class Observer(Scripted):
        def complete(self, messages, tools, decoding, audit):
            reply = super().complete(messages, tools, decoding, audit)
            if messages[-1]["role"] == "user" and messages[-1]["content"].startswith("Round 1 of"):
                call = reply.message["tool_calls"][0]
                call["function"] = dict(name="observe", arguments='{"states0":[[1,0,0,1]],"times":[0,0.5]}')
            return reply

    class Unavailable(Observer):
        failures = 0
        def complete(self, messages, tools, decoding, audit):
            import time
            if messages[-1]["role"] == "tool" and "observations" in messages[-1]["content"] and self.failures < 4:
                self.failures += 1
                if self.failures == 3:
                    raise QuotaPause(time.time() + 90)
                raise InfrastructureError("scripted outage")
            return super().complete(messages, tools, decoding, audit)

    params = ["--tag", "calibration", "--model", "scripted_newton", "--limit", "2", "--keep-going"]
    for directory, provider in [("control", Observer("newton")), ("resumed", Unavailable("newton"))]:
        args = parser().parse_args(params + ["--root", str(tmp_path / directory)])
        assert run(args, provider) == 0
    assert waits == [600, 600, 90, 600]
    output = capsys.readouterr().out
    assert output.count("] Wait ") == output.count("] Resume:") == 4
    controls = list((tmp_path / "control").rglob("*.jsonl"))
    assert len(controls) == 2
    interruptions = 0
    for control in controls:
        resumed = tmp_path / "resumed" / control.relative_to(tmp_path / "control")
        science = []
        for line in resumed.read_bytes().splitlines(keepends=True):
            if json.loads(line)["kind"] == "interrupted":
                # Each failed scripted request contributes an attempted prompt and an interruption.
                assert json.loads(science.pop())["kind"] == "prompt"
                interruptions += 1
            else:
                science.append(line)
        assert b"".join(science) == control.read_bytes()
        assert json.loads(science[-1])["data"]["calls_used"] == 1
    assert interruptions == 4


def test_deadline_caps_outage_wait(tmp_path, monkeypatch, capsys):
    waits = []
    monkeypatch.setattr("time.time", lambda: 1800000000 + sum(waits))
    monkeypatch.setattr("time.sleep", waits.append)
    class Offline(Scripted):
        def complete(self, *args):
            raise QuotaPause(1800001000)
    args = parser().parse_args(["--tag", "calibration", "--model", "scripted_newton", "--limit", "2",
                                "--root", str(tmp_path), "--keep-going", "--deadline", "2027-01-15T08:01:00Z"])
    assert args.deadline == 1800000060
    assert run(args, Offline("newton")) == 124
    assert waits == [60] and "] Resume:" not in capsys.readouterr().out
    path, = tmp_path.rglob("*.jsonl")
    assert json.loads(path.read_bytes().splitlines()[-1])["kind"] == "interrupted"
    args.deadline = None
    assert run(args) == 0


def test_503_wait_stops_at_deadline(tmp_path, monkeypatch):
    import httpx
    from symworlds.agent.provider import ChatProvider
    waits, requests = [], []
    monkeypatch.setattr("time.time", lambda: 1800000000 + sum(waits))
    monkeypatch.setattr("time.sleep", waits.append)
    def handle(request):
        requests.append(request)
        return httpx.Response(503)
    args = parser().parse_args(["--tag", "pilot", "--limit", "1", "--root", str(tmp_path),
                                "--keep-going", "--deadline", "2027-01-15T08:00:10Z"])
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert run(args, ChatProvider("http://local", args.model, client=client)) == 124
    assert waits == [10] and len(requests) == 1


def test_resume_across_transport_update(tmp_path, monkeypatch):
    from pathlib import Path

    import pytest
    from symworlds import World
    from symworlds.agent import loop
    from symworlds.agent.provider import InfrastructureError

    # Simulate journals from the specific versions declared compatible with one another.
    manifest = json.loads(Path(loop.__file__).with_name("replay_versions.json").read_text())
    updated, original = next(iter(manifest.items()))
    provider = Scripted("infrastructure")

    def session(token_budget=20000):
        return loop.run_session(provider, World("linear"), "baseline", 101, "calibration", root=tmp_path,
                                decoding={"max_tokens": 4096}, token_budget=token_budget)

    monkeypatch.setattr(loop, "code_version", lambda: original)
    with pytest.raises(InfrastructureError):
        session()
    monkeypatch.setattr(loop, "code_version", lambda: "unverified version")
    with pytest.raises(ValueError, match="differs"):
        session()
    monkeypatch.setattr(loop, "code_version", lambda: updated)
    with pytest.raises(ValueError, match="differs"):
        session(token_budget=8192)
    assert session()["status"] == "complete"
    assert session()["status"] == "complete"
    path, = tmp_path.rglob("*.jsonl")
    events = list(map(json.loads, path.read_bytes().splitlines()))
    assert events[0]["data"]["software"] == original
    assert [e["data"] for e in events if e["kind"] == "resume_software"] == [
        {"original": original, "software": updated}]
    assert events[-1]["kind"] == "end"


def test_pilot_grid_groups_all_combinations_before_next_seed():
    from itertools import groupby
    from symworlds.agent.protocol import SETUPS
    from symworlds.pilot import WORLDS
    expected = {(world, strength, setup) for world, strength in WORLDS for setup in SETUPS}
    groups = [(seed, [row[:3] for row in block])
              for seed, block in groupby(grid([3, 1, 2]), key=lambda row: row[3])]
    assert [seed for seed, _ in groups] == [1, 2, 3]
    assert all(len(rows) == 24 and set(rows) == expected for _, rows in groups)


@pytest.mark.parametrize("model,tag,budget,effort", [
    ("gemini-3.5-flash-lite", "pilot", 2250, {}),
    ("gemini-3.8-flash", "calibration", 131072, {}),
    ("gemma-4-26b-a4b-it", "calibration", 131072, {"reasoning_effort": "minimal"}),
    ("gemma-4-26b-a4b-it", "pilot", 15300, {"reasoning_effort": "minimal"}),
    ("gemma-other", "calibration", 131072, {}),
])
def test_model_decoding_reaches_transport_header_and_journal(model, tag, budget, effort, tmp_path, monkeypatch, capsys):
    import httpx
    from scripts import run_pilot
    from symworlds.agent.provider import GEMINI_URL
    from symworlds.agent.scripted import power_submission

    monkeypatch.setattr(run_pilot, "ROOT", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test")
    decoding = {"temperature": 1.0, "max_tokens": 4096, **effort}
    seen = []
    def handle(request):
        assert str(request.url) == GEMINI_URL + "chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == model
        settings = {k: v for k, v in payload.items() if k not in ("model", "messages", "tools")}
        assert settings == dict(decoding, max_tokens=min(4096, budget - 5 * len(seen)))
        seen.append(settings)
        call = dict(id=f"call-{len(seen)}", type="function",
                    function=dict(name="submit", arguments=json.dumps(power_submission())))
        return httpx.Response(200, json=dict(model=model, choices=[dict(
            message=dict(role="assistant", tool_calls=[call]), finish_reason="tool_calls")],
            usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15)))

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
        assert main(["--tag", tag, "--limit", "1", "--rpm", "30", "--tpm", "250000",
                     "--rpd", "500", "--model", model]) == 0
    assert len(seen) == 9
    assert capsys.readouterr().out.splitlines()[0] == f"{model} {tag}, 1 sessions, {decoding}, session budget {budget}"
    path, = (tmp_path / "runs" / model).rglob("*.jsonl")
    header = json.loads(path.read_bytes().splitlines()[0])["data"]
    assert (header["model"], header["token_budget"], header["decoding"]) == (model, budget, decoding)
    assert (tmp_path / f"quota.sqlite.{model}").is_file()


@pytest.mark.parametrize("model", ["gemma-other", "other-model"])
def test_unapproved_pilot_stops_before_provider_or_journal(model, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--model", model, "--tag", "pilot", "--root", str(tmp_path)])
    assert f"No approved pilot budget for {model}" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_gemma_hosted_requires_limits_and_key(monkeypatch, tmp_path, capsys):
    for var in ("GEMINI_API_KEY", "GEMINI_RPM", "GEMINI_TPM", "GEMINI_RPD"):
        monkeypatch.delenv(var, raising=False)
    args = ["--tag", "calibration", "--model", "gemma-4-26b-a4b-it", "--root", str(tmp_path)]
    with pytest.raises(SystemExit):
        main(args)
    assert "Supply --rpm, --tpm and --rpd" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(args + ["--rpm", "30", "--tpm", "16000", "--rpd", "14400"])
    assert "Set GEMINI_API_KEY" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_flash_calibration_replay_preserves_approved_row(tmp_path):
    from scripts.run_pilot import ROOT, propose_pilot_budget
    approved = (ROOT.parent / "AMENDMENTS.md").read_bytes()
    path = tmp_path / "AMENDMENTS.md"
    path.write_bytes(approved)
    sessions = [dict(generated_tokens=n, status="complete", truncated_replies=[])
                for n in (1000, 1468, 1200, 1100, 900)]
    propose_pilot_budget(path, sessions, "gemini-3.5-flash-lite")
    assert path.read_bytes() == approved
