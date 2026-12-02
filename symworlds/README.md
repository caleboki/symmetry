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
pip install numpy scipy pytest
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
`ChatProvider.gemini_free(ledger, limits)` with a free project, its key in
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
