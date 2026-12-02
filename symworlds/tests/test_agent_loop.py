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
    assert run() == run() == {"status": "complete", "round": 8, "calls_used": 0}
    events = [json.loads(line) for line in next(tmp_path.rglob("*.jsonl")).read_text().splitlines()]
    assert [e["data"]["round"] for e in events if e["kind"] == "tool"] == list(range(9))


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
