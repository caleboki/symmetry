import pytest
from symworlds import Lab, World
from symworlds.agent.protocol import parse, prompt, tools_for
from symworlds.agent.tools import experiment


def test_shared_protocol():
    assert prompt("falsify_tool") == prompt("falsify_prompt")
    assert "anisotropic" not in prompt("baseline")
    assert len(tools_for("baseline", initial=True)) == 1
    with pytest.raises(ValueError):
        parse("r.real", ("r",))


def test_json_tools_and_zero_time():
    lab = Lab(World("linear"))
    args = dict(states0=[[1, 0, 0, 1]], times=[0])
    assert len(experiment(lab, "observe", args, "baseline")["observations"][0][0]) == 4
    args.update(kind="reflection", angle=0)
    with pytest.raises(ValueError):
        experiment(lab, "asf_test", args, "baseline")
    assert "residual" in experiment(lab, "asf_test", args, "falsify_tool")
    assert lab.calls_used == 3


def test_asf_failure_restores_budget_and_rng(monkeypatch):
    import copy
    lab = Lab(World("inverse_square"))
    state = copy.deepcopy(lab.rng.bit_generator.state)
    observe = lab.observe
    def interrupted(*args):
        if lab.calls_used:
            raise RuntimeError("interrupted second observation")
        return observe(*args)
    monkeypatch.setattr(lab, "observe", interrupted)
    with pytest.raises(RuntimeError):
        experiment(lab, "asf_test", dict(states0=[[2, 0, 0, 1.2]], times=[0], kind="rotation",
                                          angle=0.3), "falsify_tool")
    assert lab.calls_used == 0 and lab.log == [] and lab.rng.bit_generator.state == state
