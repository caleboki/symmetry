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
