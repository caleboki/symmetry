import json
from scripts.analyze import METRICS, analyze, main
from scripts.run_pilot import main as run


def test_paired_bootstrap_counts_and_consistency():
    rows = []
    for setup in ("baseline", "assume"):
        for seed in ([0, 1, 2, 3] if setup == "baseline" else [0, 1, 2, 4]):
            rows.append(dict(world={"law": "fractional"}, seed=seed, setup=setup, strength=.05,
                             status="complete" if setup == "assume" else "invalid_code",
                             mechanism_recovery=setup == "assume", format_errors=int(setup == "baseline")))
    report = analyze(rows, draws=100)
    assert report == analyze(rows, draws=100)
    assert report["counts"]["baseline"]["format_errors"] == 4
    assert report["counts"]["baseline"]["failures"] == {"invalid_code": 4}
    for metric, n in [("mechanism_recovery", 3), ("pass3", 1)]:
        value, = [p for p in report["paired_comparison_minus_reference"]
                  if p["strength"] == .05 and p["metric"] == metric]
        assert value["n"] == n and value["low"] == value["mean"] == value["high"] == 1
    assert all(p["n"] == 0 for p in report["estimates"] if p["strength"] == .5)


def test_cli_tag_isolation_and_plots(tmp_path):
    args = ["--model", "scripted_invalid_json", "--root", str(tmp_path)]
    for tag in ("pilot", "calibration"):
        assert run(args + ["--tag", tag, "--limit", "1"]) == 0
    out = tmp_path / "report"
    main(args + ["--tag", "pilot", "--draws", "25", "--out", str(out)])
    data = json.loads((out / "summary.json").read_text())
    assert len(data["sessions"]) == 1 and data["sessions"][0]["format_errors"] == 3
    assert data["counts"]["baseline"]["failures"] == {"invalid_code": 1}
    assert all((out / (m + ".png")).read_bytes().startswith(b"\x89PNG") for m in METRICS)
