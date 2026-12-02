import json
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
    for tag, seed, budget in [("calibration", 101, 131072), ("pilot", 1, 32768)]:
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


def test_calibration_report_and_pending_proposal(tmp_path, monkeypatch, capsys):
    from scripts import run_pilot
    from symworlds.agent.provider import GEMINI_MODEL, ChatReply
    class MockGemini(Scripted):
        def complete(self, messages, tools, decoding, audit):
            msg, _, _ = super().complete(messages, tools, decoding, audit)
            prior = len(messages) == 2
            if prior:
                msg = {"role": "assistant", "content": "Partial reply"}
            usage = dict(prompt_tokens=20 if prior else 10, completion_tokens=2,
                         total_tokens=26 if prior else 22)
            return ChatReply(msg, usage, GEMINI_MODEL, "length" if prior else "tool_calls",
                             None if prior else "low")
    monkeypatch.setattr(run_pilot, "ROOT", tmp_path / "project")
    log = tmp_path / "AMENDMENTS.md"
    log.write_text("# Implementation clarifications\n")
    args = parser().parse_args(["--tag", "calibration", "--limit", "5", "--root", str(tmp_path / "runs")])
    mock = MockGemini("newton")
    mock.model = GEMINI_MODEL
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
    assert "Pending Caleb's approval | 114 generated tokens" in original
    assert run(args, mock) == 0 and log.read_text() == original
