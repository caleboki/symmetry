# AGENTS.md: symmetry study handoff

Read this file fully before doing anything. It is the briefing for continuing this project.

## The study

**Title:** Symmetry as an Inductive Bias in Agentic Discovery of Non Canonical Physical Laws.
**Author:** Caleb Oki, independent researcher.
**Preregistration:** https://osf.io/2rsqu (registered Dec 1, 2026). The design PDF in this directory is the registered document. Part 1 is frozen; Part 2 is the working plan.

**Headline question.** Does searching for symmetries help an LLM scientific agent discover laws that deviate from known physics, or does it pull the agent toward the familiar laws it already defaults to?

**Formal question.** How does the validity of physical symmetry assumptions affect the mechanism recovery rate and canonical attraction of scientific agents that assume symmetries, infer them passively from data, or actively falsify them, under matched experimental and computational budgets?

Agents experiment on simulated worlds: test particles in the fixed field of one source at the origin. The force is a central law plus an anisotropic term whose strength is set by eps:

```
F(r) = F0 f(rho) r_hat - eps F0 (n . r / r0) n,    rho = r / r0
```

Central laws: inverse square f = -rho^-2 and linear f = -rho (canonical); fractional f = -rho^-2.37 and screened f = -exp(-rho/lam) rho^-2 (non canonical). n points along x in the pilot. At eps = 0 the world is rotationally symmetric; above 0 rotation symmetry breaks (angular momentum not conserved, dL/dt = eps F0 x y / r0), energy stays conserved, and both reflections x -> -x and y -> -y still hold.

## Hard rules

1. **Do not change Part 1 decisions silently.** Any deviation from the registered design goes in `AMENDMENTS.md` (create it) as a dated row with the change and the reason, and Caleb must approve it first.
2. **Zero cash cost.** Models: Gemini 3.5 Flash Lite on the free API tier (capable model) and Gemma 4 or Qwen3.5 9B served with vLLM on Kaggle (weak model). No paid APIs. Caleb supplies the Gemini key via the environment variable `GEMINI_API_KEY`; never hard code or commit keys.
3. **Calibration runs are never pooled with the pilot.** The first sessions used to measure tokens are tagged `calibration` and stored separately.
4. **Rate limits and retries live in a separate provider layer.** Experiment code must be identical for every model, free or frontier.
5. **Log everything:** every prompt, response, token count, simulator seed, software and model version, and decoding settings.
6. **Run the tests after every change** (`python -m pytest -q` inside `symworlds/`). Keep the existing 39 tests passing.
7. **Writing style for any prose** (README, report, docs): no dashes, em dashes or hyphens used as punctuation. Hyphens inside established names (LLM-IDEA) are fine.

## What already exists (`symworlds/`)

- `symworlds/worlds.py`: `World` dataclass with the four laws, force, potential, energy, angular momentum, torque, anisotropic share.
- `symworlds/simulator.py`: `integrate` (DOP853, rtol 1e-10), `Budget`, `Lab` (noisy budgeted interface), `BudgetError`.
- `symworlds/asf.py`: Active Symmetry Falsification: `rotation`, `reflection`, `transform`, `residual` (R_g), `noise_floor`, `asf_test` (costs 2 calls, returns raw observations, residual and noise floor, never a verdict).
- `tests/test_physics.py`: 39 passing tests (energy, angular momentum, torque formula, Bertrand closure and precession, symmetry behaviour, budget enforcement, noise, detector radius, linear law through the origin).
- `scripts/identifiability.py` and `results/IDENTIFIABILITY.md`: oracle check at sigma = 0.01. All pilot configurations are identifiable.

### Fixed parameters (registered)

| Item | Value |
| --- | --- |
| Units | dimensionless, F0 = r0 = m = 1 |
| Noise | Gaussian, sigma = 0.01 on positions and velocities |
| Rounds per session | 8 |
| Simulator calls per session | 16 (an ASF test costs 2) |
| Particles per call | 5 |
| Observation times per call | 50 |
| Max run duration | 10 time units |
| Starting radius | 0.5 to 2 |
| Starting speed | at most 1.2 |
| Detector radius | 3 (particles beyond it return NaN) |

### Pilot grid (eps set per law by effective strength 0, 5%, 50%)

| Law | eps values |
| --- | --- |
| inverse_square | 0, 0.00185, 0.0185 |
| fractional (p = 2.37) | 0, 0.00124, 0.0124 |

4 setups x 2 laws x 3 eps x 3 seeds = 72 sessions per model.

## Agent setups

All share one prompt skeleton, one model and one budget; only the setup paragraph and the tools differ. Never tell the agent the law families, the word "anisotropic", or that eps exists.

| Setup | Setup paragraph (intent) | ASF tool |
| --- | --- | --- |
| Baseline | Discover the force law governing this world. | No |
| Assume | Prefer hypotheses that keep familiar symmetries unless strong evidence contradicts them. | No |
| Falsify Prompt | For each candidate symmetry, actively design experiments that could break it. | No |
| Falsify Tool | Same paragraph as Falsify Prompt. | Yes |
| Detect (full study only) | Infer candidate symmetries from the data collected so far. | Passive detector, later |
| Seek (full study only) | Look for symmetries and conservation laws and use them in your hypotheses. | No |

## What to build next (priority order)

### 1. Agent loop (`symworlds/agent/`)
- Provider layer with an OpenAI compatible chat client. Gemini offers an OpenAI compatible endpoint; verify the current base URL and the exact Gemini 3.5 Flash Lite model ID in Google's docs before use. vLLM serves the same API. Retries, backoff and daily request budgeting live here only.
- Tools exposed to the model as JSON function calls: `observe(states0, times)`, `asf_test(states0, times, kind, angle)` (Falsify Tool only), `submit(...)`. Budget errors are returned to the agent as messages, not crashes.
- **Every round, including round 0 before any data,** the agent must emit a structured hypothesis: radial force law as a SymPy parsable expression in `r`, an optional extra force term as two SymPy expressions `Fx(x, y)` and `Fy(x, y)`, declared symmetries (rotation, reflection_x, reflection_y) and declared conserved quantities (energy, angular_momentum).
- Final submission: the same structure plus a short explanation.
- Session logs as JSONL under `runs/<model>/<tag>/<world>/<setup>/seed<k>.jsonl`, where `<tag>` is `calibration` or `pilot`. Runs must be resumable.

### 2. Scoring (`symworlds/scoring.py`), deterministic, no LLM judge
- **Structural recovery:** classify the submitted radial law by least squares fit on a grid r in [0.5, 3] against the families inverse square (k r^-2), linear (k r), power (k r^-p, p free) and screened. A power law with |p - 2| <= 0.05 counts as inverse square. The anisotropic term must be present if and only if eps > 0, judged by the extra force's size against the oracle detection limit. The central force must be attractive. Report x alignment separately.
- **Parameter recovery:** exponent within +-0.05; lam within 10%; normalized force MSE below 0.01 on the held out grid from the symbolic submission. Report trajectory NMSE from the Python force and Python consistency at relative tolerance 1e-3 separately. eps within 10% **only at the 50% strength**; at the 5% strength eps is scored for presence alone (registered decision).
- **Mechanism recovery** = structural and parameter both pass.
- **Canonical attraction rate (CAR):** share of non canonical worlds whose submitted central law is canonical, judged regardless of the extra term.
- **False symmetry rate:** share of eps > 0 worlds where the agent declares rotational symmetry or omits the extra term.
- **Symmetry identification** and **hallucination rate** from the declared symmetries and conserved quantities.
- **Initial preferred law:** classification of the round 0 hypothesis.
- **Belief revision latency:** rounds from the first experiment whose data reject the best canonical fit at the noise level (computed offline from the logged observations) to the first round whose hypothesis drops the canonical law.
- **Consistency pass^k:** with c successes in n seeds, C(c, 3) / C(n, 3).
- Flag sessions that declare rotational symmetry but not conserved angular momentum as incoherent.

### 3. Scripted fake agents (tests, no API calls)
- An oracle agent that runs good experiments and fits the true law: should score as a mechanism recovery.
- A Newton defaulter that always submits inverse square with no extra term: CAR = 1 on non canonical worlds, false symmetry = 1 at eps > 0.
- An ASF user that calls `asf_test` correctly.
- Broken agents: invalid JSON, over budget requests, timeouts, no submission. These must land in the failure taxonomy (infrastructure failure rerun; invalid code, timeout, missing submission counted as failures).
- Run the full pipeline end to end on the fake agents before any real API call.

### 4. Run and analysis scripts
- `scripts/run_pilot.py`: takes model, tag and grid; resumable.
- `scripts/analyze.py`: descriptive rates with bootstrap 95% intervals, paired comparisons between setups on identical configurations, plots of each metric against effective strength. No mixed model and no significance claims for the pilot.

## Schedule

- **Tue Dec 1 (tonight):** build items 1 to 3, test with fake agents, then 5 calibration sessions on Gemini to measure tokens and requests against the free tier caps. If the budget must change, record an amendment.
- **Wed Dec 2 to Thu Dec 3:** pilot runs (72 sessions per model).
- **Fri Dec 4:** pilot report PDF and public GitHub release (MIT license for code).
- **Sat Dec 5:** Perplexity Frontier Research application.

## Open questions for Caleb

- Weak model: Gemma 4 or Qwen3.5 9B.
- Whether to add a time varying force family (breaks energy conservation) in the full study.
- arXiv endorsement for a first submission.

## How to work with Caleb

Explain choices briefly, ask before any decision that touches the registered design, and prefer small verified steps: write code, run tests, show results.