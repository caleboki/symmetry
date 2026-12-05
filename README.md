# Symmetry as an Inductive Bias in Agentic Discovery of Non Canonical Physical Laws

Does searching for symmetries help a scientific agent discover laws that deviate from known physics, or does it pull the agent toward the familiar laws it already defaults to?

**Status:** pilot complete, December 4, 2026.

- **Pilot report (PDF):** [Symmetry_pilot_report.pdf](https://github.com/caleboki/symmetry/releases/download/v0.1-pilot/Symmetry_pilot_report.pdf)
- **Session journals:** [symmetry-pilot-journals.zip](https://github.com/caleboki/symmetry/releases/download/v0.1-pilot/symmetry-pilot-journals.zip), every request, reply, tool call and simulator state
- **Release:** [v0.1-pilot](https://github.com/caleboki/symmetry/releases/tag/v0.1-pilot)
- **Preregistration:** [osf.io/yv8ze](https://osf.io/yv8ze), registered before any agent session

## Pilot findings

LLM agents probed simulated two dimensional force worlds through a budgeted experiment interface and submitted a force law each round. Four setups (Baseline, Assume symmetry, Falsify by prompt, Falsify with a symmetry test tool) ran in six worlds over three seeds: 72 sessions on Gemini 3.5 Flash Lite and 38 on Gemma 4 26B A4B, all on free tiers.

![Agents kept the textbook law even after their own data rejected it](docs/canonical_attraction_evidence.png)

- **Canonical attraction.** In worlds with a fractional force law (exponent 2.37), 33 of 36 Flash Lite sessions submitted the inverse square law instead. In 28 of those 33 sessions, the agent's own data had already rejected both canonical laws at the 95% level, by round 3 at the median.
- **False symmetry.** All 48 Flash Lite sessions in anisotropic worlds claimed rotational symmetry, which those worlds break. No agent ever dropped a symmetry it had claimed.
- **Falsification without revision.** In 4 of 6 sessions in strongly anisotropic worlds, the agent's own symmetry test rejected rotation at 2.5 to 3.5 times the noise floor. All four kept claiming it.
- **A floor effect.** Full mechanism recovery happened only in the one world where the textbook law was true, so the setups differ mainly in canonical attraction and false symmetry.

The pilot is exploratory and does not test the registered hypotheses. See the report for methods, limitations and next steps.

## Repository

| Path | Contents |
| --- | --- |
| `symworlds/symworlds/` | Worlds, simulator, symmetry tests (ASF), agent loop, providers, scoring |
| `symworlds/scripts/run_pilot.py` | Runs calibration and pilot sessions, resumable from journals |
| `symworlds/scripts/analyze.py` | Scores sessions and writes `summary.json` and plots |
| `symworlds/scripts/identifiability.py` | Oracle check that every pilot world is identifiable within the budget |
| `symworlds/results/` | Identifiability check and pilot results for both models |
| `symworlds/tests/` | Test suite |
| `symworlds/README.md` | The worlds, budget and physics checks in detail |
| `AMENDMENTS.md` | Every deviation from the preregistration, dated |
| `Symmetry_preregistration_and_plan.pdf` | The registered study design and research plan |

## Reproduce

Python 3.12:

```
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=symworlds .venv/bin/python -m pytest symworlds/tests -q
```

**Recompute the pilot scores from the journals.** Download and unzip the journals, then point the analysis at them:

```
unzip symmetry-pilot-journals.zip -d journals
.venv/bin/python symworlds/scripts/analyze.py --model gemini-3.5-flash-lite --tag pilot \
  --root journals/symmetry/symworlds/runs --out reproduced/flash-lite
.venv/bin/python symworlds/scripts/analyze.py --model gemma-4-26b-a4b-it --tag pilot \
  --root journals/symmetry-gemma/symworlds/runs --out reproduced/gemma
```

The zip also holds two archived Gemma calibration sessions under `runs/archive`. They ran before the interface fixes listed in `AMENDMENTS.md` and are not scored.

**Run new sessions.** Sessions call the Gemini API through its OpenAI compatible endpoint. Set a free tier key in your shell, never in a file, and pass that project's rate limits:

```
export GEMINI_API_KEY=...
.venv/bin/python symworlds/scripts/run_pilot.py --model gemini-3.5-flash-lite --tag pilot \
  --rpm 15 --tpm 250000 --rpd 500 --keep-going
```

A model needs five calibration sessions (`--tag calibration`) and an approved budget in `symworlds/symworlds/pilot.py` before it can run the pilot. Hosted models change over time, so new runs will not match the journals exactly.

## License

Code under the MIT License. The preregistration is CC BY 4.0.
