import json
import pytest

from symworlds import World
from symworlds.agent.loop import run_session
from symworlds.agent.provider import InfrastructureError
from symworlds.agent.scripted import Scripted
from symworlds.scoring import score_session


def run(tmp, provider, world, setup="baseline"):
    return run_session(provider, world, setup, 1, "calibration", root=tmp,
                       decoding={"max_tokens": 1024, "temperature": 0}, token_budget=16000)


@pytest.mark.parametrize("mode,status", [("invalid_json", "invalid_code"), ("timeout", "timeout"),
                                         ("missing", "missing_submission"), ("over_budget","missing_submission")])
def test_failed_agent(tmp_path, mode, status):
    assert run(tmp_path, Scripted(mode), World("inverse_square"))["status"] == status
    score = score_session(next(tmp_path.rglob("*.jsonl")), 0)
    assert score == dict(status=status, mechanism_recovery=False, rerun=False,
                         format_errors=0 if mode == "timeout" else 3)


@pytest.mark.parametrize("mode,setup,cost", [("newton","baseline",0), ("asf","falsify_tool",2)])
def test_defaulter_and_asf(tmp_path, mode, setup, cost):
    assert run(tmp_path, Scripted(mode), World("fractional", 0.0124), setup)["calls_used"] == cost
    score = score_session(next(tmp_path.rglob("*.jsonl")), .5)
    assert score["canonical_attraction"] and score["false_symmetry"] and score["hallucination"]
    assert not score["mechanism_recovery"] and score["initial_preferred_law"] == "inverse_square"


def test_infrastructure_is_rerunnable(tmp_path):
    provider = Scripted("infrastructure")
    with pytest.raises(InfrastructureError):
        run(tmp_path, provider, World("inverse_square"))
    path = next(tmp_path.rglob("*.jsonl"))
    assert score_session(path, 0)["rerun"]
    assert run(tmp_path, provider, World("inverse_square"))["status"] == "complete"
    assert score_session(path, 0)["mechanism_recovery"]


@pytest.mark.parametrize("law,eps,strength", [
    ("inverse_square", 0, 0), ("inverse_square", .00185, .05), ("inverse_square", .0185, .5),
    ("fractional", 0, 0), ("fractional", .00124, .05), ("fractional", .0124, .5)])
def test_oracle_fits_noisy_observations(tmp_path, law, eps, strength):
    run(tmp_path, Scripted("oracle"), World(law, eps))
    score = score_session(next(tmp_path.rglob("*.jsonl")), strength)
    assert score["mechanism_recovery"] and score["symmetry_identification"], score
    assert score["trajectory_within_tolerance"]
    if law == "fractional":
        assert score["initial_preferred_law"] == "inverse_square"
        assert score["first_rejection"] == 1 and score["belief_revision_latency"] == 0
