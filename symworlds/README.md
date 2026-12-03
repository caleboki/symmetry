# symworlds

Counterfactual central force worlds for the study *Symmetry as an Inductive Bias in Agentic Discovery of Non Canonical Physical Laws*.

Test particles of unit mass move in the fixed field of one source at the origin. All quantities are dimensionless (lengths in r0, forces in F0, time in sqrt(m r0 / F0)):

```
F(r) = F0 f(rho) r_hat - eps F0 (n . r / r0) n,      rho = r / r0
```

| Law | f(rho) | Kind |
| --- | --- | --- |
| `inverse_square` | -rho^-2 | canonical |
| `linear` | -rho | canonical (Hooke) |
| `fractional` | -rho^-p, default p = 2.37 | non canonical |
| `screened` | -exp(-rho/lam) rho^-2 | non canonical |

`eps` sets the anisotropic term, and `phi` its direction (0 is the x axis).

## Layout

- `symworlds/worlds.py`: force laws, potentials, energy, angular momentum, torque, anisotropic share.
- `symworlds/simulator.py`: `integrate` (DOP853, rtol 1e-10), `Budget` (session caps) and `Lab` (the noisy, budgeted interface agents use).
- `symworlds/asf.py`: Active Symmetry Falsification: rotations and reflections, the residual R_g and the noise floor.
- `tests/test_physics.py`: 39 unit tests.
- `scripts/identifiability.py`: oracle identifiability check and effective strength.
- `results/IDENTIFIABILITY.md`: results at sigma = 0.01, with the raw JSON beside it.

## Default session budget

| Cap | Value |
| --- | --- |
| Simulator calls per session | 16 (an ASF test costs 2) |
| Particles per call | 5 |
| Observation times per call | 50 |
| Maximum run duration | 10 time units |
| Starting radius | 0.5 to 2 r0 |
| Starting speed | at most 1.2 |
| Detector radius | 3 r0; particles beyond it are not observed |
| Measurement noise | Gaussian, sigma = 0.01 on positions and velocities |

## Run

```
python3.12 -m venv ../.venv
source ../.venv/bin/activate
python -m pip install -r ../requirements.txt
python -m pytest -q
python scripts/identifiability.py --sigma 0.01
```

## What the tests check

- Force equals minus the gradient of the potential, for every law.
- Energy is conserved in every world, at eps = 0 and eps = 0.3.
- Angular momentum is conserved at eps = 0, and its rate of change matches eps F0 x y / r0 along real trajectories.
- Bertrand's theorem: inverse square orbits close after 2 pi, linear orbits after pi (centred ellipses), and the fractional and screened orbits precess.
- Rotation symmetry holds only at eps = 0; both reflections hold at every eps.
- The linear law's anisotropic share is constant; the power law share matches eps rho^(p+1) |cos theta|.
- Linear law particles pass through the origin, where that force is regular.
- The lab enforces the budget, the starting region, the speed cap and the detector radius, and adds noise of the stated size.
- ASF separates a symmetric world (residual near the noise floor) from a broken one.

## Agent sessions and offline scoring

The agent package also uses SymPy, jsonschema and httpx. From this directory, run
`python -m pytest -q` to exercise the simulator and the complete scripted pipeline.
The tests run locally and use temporary journals.

To run and score one offline session from this directory:

```python
from pathlib import Path
from symworlds import World
from symworlds.agent.loop import run_session
from symworlds.agent.scripted import Scripted
from symworlds.agent.session_log import session_path
from symworlds.scoring import score_session

provider = Scripted("oracle")
world = World("fractional", eps=0.0124)
root = Path("runs")
run_session(provider, world, "baseline", 1, "calibration", root=root,
            decoding={"temperature": 0, "max_tokens": 1024}, token_budget=16000)
path = session_path(root, provider.model, "calibration", world.label(), "baseline", 1)
print(score_session(path, strength=0.5))
```

The token settings above are for the scripted example. For Gemini, use
`ChatProvider.gemini_free(ledger, limits, model=model_id)` with a free project, its key in
`GEMINI_API_KEY` and its AI Studio request and token limits. Use one SQLite ledger for
that project and model across setups and run tags. For vLLM, use
`ChatProvider(base_url, model)`. Call `run_session` again with the same configuration
to continue an interrupted journal. Calibration and pilot journals have separate paths.

The primary parameter score uses force NMSE on a held out polar grid. The scorer
also returns prediction NMSE on held out trajectories and whether it is below 0.01.
The offline detection convention uses the oracle's minimum detectable coefficient
at the registered noise level. The latency calculation fits both canonical laws to
each experiment, allowing the central amplitude and the x correction to vary.
It compares their residual sums against a 95 percent chi squared cutoff with two
fitted parameters. A null latency can mean no rejection, an already revised prior,
or no subsequent revision. The journal retains every hypothesis and observation.

## Pilot and calibration commands

Run these commands inside `symworlds/` with the project virtual environment active.
Preview the first five calibration sessions with:

```sh
python scripts/run_pilot.py --tag calibration --seeds 101 --limit 5 --dry-run
```

The preview needs no key. Gemini 3.5 Flash Lite and Gemma 4 26B A4B both use
temperature 1.0, a limit of 4096 generated tokens per response, and 131072 per calibration
session. Each request uses at most the remaining allowance. Gemma 4 26B A4B uses
`reasoning_effort` set to `minimal`. Flash Lite uses the provider default for reasoning. Other decoding fields
use provider defaults. Gemini accounting preserves the raw usage and budgets the
larger of reported completion tokens and total tokens minus prompt tokens. This
covers adapters that report thinking separately and adapters that include it in
completion tokens.

After approval, the live runner uses the same arguments with the preview flag
removed. Supply the free project's limits with `--rpm`, `--tpm` and `--rpd`
or the environment variables `GEMINI_RPM`, `GEMINI_TPM` and `GEMINI_RPD`.
Calibration defaults to seed 101. The pilot completes all 24 world and setup combinations for seed 1, then repeats the grid for seeds 2 and 3. The limit selects a stable prefix of the grid,
including completed sessions. Repeating the command after a quota reset resumes
the same selection. Each progress record distinguishes raw prompt and completion
usage from generated tokens charged to the session allowance. It reports the
largest request by combined tokens, peak prompt and generated tokens, truncated
reply numbers, and any reasoning effort reported by the provider. After the fifth
seed 101 calibration session for each hosted model, the runner proposes 1.5 times
the maximum generated tokens in a session, rounded up to the next multiple of 50.
Caleb reviews the proposal in `AMENDMENTS.md`. The runner requires an approved
budget for that model before starting the pilot.

For unattended calibration on macOS, run this from the repository root with
`GEMINI_API_KEY` set and the free project limits shown below.

```sh
caffeinate -i .venv/bin/python symworlds/scripts/run_pilot.py \
  --model gemini-3.5-flash-lite --tag calibration --seeds 101 --limit 5 \
  --rpm 15 --tpm 250000 --rpd 500 --keep-going
```

An HTTP 503 triggers up to four retries after waits of 30, 60, 120 and 300 seconds.
The provider records these waits in the session journal. With `--keep-going`,
the runner waits ten minutes after an infrastructure interruption or until the
reset time after a quota pause, then resumes the same journal. Wait and resume
messages include UTC timestamps. Agent failures retain their recorded outcomes.

The optional `--deadline` accepts an ISO 8601 timestamp. A timestamp without an
offset uses local time. Waits end at the cutoff, and the runner checks the deadline
before starting another request or session. Deadline expiry exits with status 124.
Repeat the command with a later cutoff to resume.

Analyze a single model and tag with:

```sh
python scripts/analyze.py --model gemini-3.5-flash-lite --tag pilot
```

The JSON report contains per session results, setup totals, means, denominators,
paired differences and percentile intervals from 5000 bootstrap draws. Plots
show estimates by effective strength. For rates and means the bootstrap samples
seeds with replacement within each world. Paired differences use the same world
and seed on both sides. For consistency, each observation is a world with at
least three eligible seeds, and intervals resample world values. Interrupted
sessions contribute to the format error inventory. Counted agent failures enter
recovery denominators. Metrics requiring a declaration or a defined latency
report their own eligible counts. An empty group has a null estimate.
