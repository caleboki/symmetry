import pytest
from symworlds import World
from symworlds.scoring import classify, pass3, score_hypothesis, rejects_canonical


@pytest.mark.parametrize("source,law", [("-r**-2.05","inverse_square"), ("-2*r","linear"),
                                       ("-r**-2.37","fractional"), ("-exp(-r/1.3)/r**2","screened"),
                                       ("sin(r)","other"), ("0","other")])
def test_classify(source, law):
    assert classify(source).law == law


def hypothesis(a):
    return dict(radial_force="-r**-2.37", extra_force=dict(Fx=f"-{a}*x", Fy="0"),
                python_force=f"(-r**-3.37*x-{a}*x,-r**-3.37*y)",
                symmetries=["reflection_x","reflection_y"], conserved_quantities=["energy"])


def test_score_strength_and_conservation():
    h = hypothesis(0.001)
    assert score_hypothesis(h, World("fractional", 0.00124), 0.05)["mechanism_recovery"]
    score = score_hypothesis(h, World("fractional", 0.0124), 0.5)
    assert score["structural_recovery"] and not score["parameter_recovery"]
    h["extra_force"]["Fy"] = "0.002*x"
    h["symmetries"].append("rotation")
    score = score_hypothesis(h, World("fractional", 0.0124), 0.5)
    assert score["incoherent"] and score["false_symmetry"] and score["hallucination"]
    assert not score["structural_recovery"] and not score["python_consistent"]
    assert not rejects_canonical([], 0.01)
    assert pass3(3, 4) == .25


def test_summary_denominators_and_tags(tmp_path):
    from symworlds.agent.loop import run_session
    from symworlds.agent.scripted import Scripted
    from symworlds.scoring import summarize_sessions
    for seed in range(3):
        run_session(Scripted("newton"), World("inverse_square"), "baseline", seed, "calibration",
                    root=tmp_path, decoding={"max_tokens": 1024}, token_budget=8000)
    paths = [(p, 0) for p in tmp_path.rglob("*.jsonl")]
    summary = summarize_sessions(paths)
    assert summary["rates"]["mechanism_recovery"] == dict(count=3, denominator=3, rate=1.)
    assert summary["rates"]["canonical_attraction"]["denominator"] == 0
    assert summary["pass3"] == 1.
    run_session(Scripted("newton"), World("inverse_square"), "baseline", 0, "pilot",
                root=tmp_path, decoding={"max_tokens": 1024}, token_budget=8000)
    with pytest.raises(ValueError, match="separately"):
        summarize_sessions([(p, 0) for p in tmp_path.rglob("*.jsonl")])
