# Symmetry as an Inductive Bias in Agentic Discovery of Non Canonical Physical Laws

Nov 29, 2026 · @Caleb Oki

Design and research plan. Part 1 is the study design, preregistered on OSF before any agent session: first on Dec 1, 2026 (osf.io/2rsqu, later removed by OSF), then resubmitted with the same files on Dec 2, 2026 (osf.io/yv8ze). Changes to it are recorded as amendments. Part 2 is the working plan and changes as the project moves.

# Part 1: Study design (preregistration)

## Research question

**Headline question.** Does searching for symmetries help a scientific agent discover laws that deviate from known physics, or does it pull the agent toward the familiar laws it already defaults to?

**Formal question.** How does the validity of physical symmetry assumptions affect the mechanism recovery rate and canonical attraction of scientific agents that assume symmetries, infer them passively from data, or actively falsify them, under matched experimental and computational budgets?

**Scope.** LLM agents run experiments in counterfactual central force worlds, simulated by the study's own code, symworlds. Test particles move in the fixed field of one source, so a general N body engine is not needed. The agent loop, prompts and explanation rubric are adapted from DiscoverPhysics where they fit. Counterfactual worlds stand in for unknown physics, because only they have verifiable ground truth. The claims concern harness design, not model training.

**Out of scope for this paper.** Discovery of hidden symmetries the agent was not told to look for, unifying mathematical principles, and training a model to test symmetries itself.

## Background and related work

No work found so far compares assuming, inferring and actively falsifying spacetime symmetries in worlds where they hold or break by a controlled amount. Several systems come close. The closest, PhysStation, is available only as an abstract, so this study does not claim to be the first to make this comparison.

| Work | What it does | What it leaves open |
| --- | --- | --- |
| [PhysStation](https://icml.cc/virtual/2026/73513) (ICML 2026) | Builds group representation theory, renormalization group analysis and a formal falsification engine into a multi agent physics system. | Full text not public. The abstract describes a framework that builds symmetry in as a formal constraint, applied to frustrated quantum magnetism. This study tests whether such commitments help or hurt when the symmetry is wrong. |
| [DiscoverPhysics](https://arxiv.org/abs/2605.26087) | Agents discover laws of simulated worlds that deviate from known physics. Main failures: too little experimentation and defaulting to familiar laws. | Does not evaluate whether agents identify symmetries or conserved quantities. Relies on a single LLM judge. |
| [EPICOMPASS](https://arxiv.org/abs/2611.25214) | A general scaffold that tracks hypotheses, evidence, beliefs and revisions in a tree. Improves DiscoverPhysics, NewtonBench and a chemistry benchmark under matched budgets, with Gemini Flash backbones. | No symmetry, conservation laws or familiar law bias; measures failures to revise beliefs but not latency. Uses an LLM judge for symbolic equivalence and reports no intervals. Code is public: a candidate full study baseline, with and without ASF. |
| Popper (a baseline in EPICOMPASS; link to add) | General falsification: tests a hypothesis by trying to refute it before submitting. | Falsifies hypotheses in general, not symmetries specifically, and does not vary whether a symmetry holds. |
| [KeplerAgent](https://arxiv.org/abs/2602.12259) | Detects Lie symmetries from data and turns them into exact constraints for symbolic regression. | Tested on transformed textbook equations with GPT-4o-mini. No worlds with absent or broken symmetries. |
| [SciExplorer](https://arxiv.org/abs/2509.24978) (Physical Review X) | A general agent explores mechanical, wave and quantum many body systems through code driven experiments. | Whether it studies symmetry explicitly is unverified. No controlled comparison of symmetry strategies. |
| [LLM-IDEA](https://arxiv.org/abs/2610.11253) | Chooses experiments to make parameters identifiable. Audits the DiscoverPhysics worlds. | Targets parameter symmetries, not spacetime symmetries. Finds the fractional and circle worlds non identifiable. |
| [SciGame](https://arxiv.org/abs/2610.37919) | Paired original and counterfactual environments. Familiar priors hurt on counterfactual laws. | Adaptive experimentation helps strong models and harms weak ones. Symmetry is not studied. |
| [Synthetic Universes](https://arxiv.org/abs/2609.36726) | Famous worlds paired with twisted twins to study prior and evidence conflict. | Proposes interventions but shows none working. Symmetry appears only as a benchmark check. |
| [NewtonBench](https://arxiv.org/abs/2510.07172) | 324 counterfactual law discovery tasks across 12 physics domains. | Some shifted laws break symmetry, but symmetry is a task property, not an agent strategy. |
| Residual Pathway Priors (Finzi, Benton and Wilson, NeurIPS 2021; link to add) | Soft equivariance: networks use a symmetry bias without being bound by it when the symmetry is only approximate. | Works at the architecture level, not at the level of an agent's reasoning or experiments. |

**Contribution.** This study compares three ways an agent can handle symmetry: assuming it holds, inferring it from data already collected, or designing experiments to try to break it. The agents differ only in that respect. All get the same budget of experiments and simulator calls, so no setup wins by doing more work. The worlds are built so that whether a symmetry holds, and how strongly it breaks, is set exactly by ε. Matched budgets and general falsification agents, such as Popper, already exist. What is new is comparing ways of handling symmetry specifically, in worlds where symmetry breaks by a controlled amount.

**Why it matters for machine learning.** The study asks, about an agent's reasoning, a question already known in network design. Building a symmetry into a network helps when the data truly has it: convolutional networks build in that an object is the same wherever it appears in an image. When the data only roughly has the symmetry, a hard built in version forces errors. Residual Pathway Priors (Finzi, Benton and Wilson) resolves this with a soft version: the network prefers the symmetric explanation but keeps a flexible path for when the data disagrees. Here, Assume commits to the symmetry like the hard version, while the Falsify setups hold it as a hypothesis to revise, closer to the soft one. The match is an analogy, not an equivalence.

**What a result would show.** Suppose Assume wins in symmetric worlds but loses as ε grows, while Falsify holds up. Then agents, like networks, should treat symmetry as a revisable prior rather than a fixed rule. If instead Assume holds up even in broken worlds, agents override priors better than the familiar law failures in DiscoverPhysics suggest. Either way, the result informs how scientific agents should use prior knowledge.

## Hypotheses

**What ε measures.** ε is a dimensionless dial for how much a world breaks rotational symmetry. At ε = 0 the force depends only on distance from the source, so rotating an experiment rotates its trajectory and angular momentum is conserved. Above 0, an extra push along x makes direction matter. How visible the break is also depends on where particles are placed, so every world reports an effective strength beside ε (see Worlds).

**The bet.** Telling an agent to assume symmetry should help when the world is symmetric and hurt as ε grows. Making it test symmetry should work at every ε. Comparing a falsification prompt with and without the tool separates the reasoning strategy from the tool's help.

| Hypothesis | In plain terms | Comparison | Primary metric |
| --- | --- | --- | --- |
| H1 (primary) | In broken worlds, agents that test symmetry find the true law more often than the standard agent. | Falsify Tool and Falsify Prompt vs Baseline, ε > 0 | Mechanism recovery |
| H2a | In unfamiliar, broken worlds, the agent told to assume symmetry more often reports a familiar central law that is wrong. | Assume vs Baseline, non canonical worlds, ε > 0 | Canonical attraction rate, central law only |
| H2b | In broken worlds, the agent told to assume symmetry more often misses the anisotropic term, even when its central law is right. | Assume vs Baseline, ε > 0 | False symmetry rate |
| H2c (full study only) | In symmetric worlds, assuming symmetry is no worse than testing it, within a margin of 10 percentage points. | Assume vs Falsify Tool, ε = 0, non inferiority test | Mechanism recovery |
| H3 (exploratory) | The tool's added value differs between the two models. Either direction is plausible: weak models may need the tool more, or strong models may read its evidence better. | (Falsify Tool minus Falsify Prompt), per model | Mechanism recovery |

**Separating the strategy from the tool.** Falsify Tool differs from Baseline in two ways: it is told to falsify, and it has the ASF tool. Falsify Prompt has only the first. So the gap between Falsify Prompt and Baseline measures what the falsification strategy achieves on its own. The gap between Falsify Tool and Falsify Prompt measures what the tool adds on top.

**Exploratory analyses.** Three questions are examined but not formally tested, because the design cannot settle them:

- **H3:** whether the tool helps one model more than the other. With only two models, any difference describes those two models, not model capability in general.
- **The crossover point:** the effective strength at which Assume stops beating Baseline.
- **The two canonical laws:** whether results differ between inverse square and linear.

**What would count against the thesis.** Either of two outcomes. First, the setups perform the same at every ε, so how an agent handles symmetry makes no difference. Second, Falsify does worse than Baseline: its symmetry tests come out of the same experiment budget, and they cost more than they reveal.

## Worlds

Each world crosses two independent properties: whether its central law resembles known physics, and how strongly a perturbation ε breaks rotational symmetry. This separates unfamiliar physics from broken symmetry.

&#91;embedded content: world design · 2 axes, 4 quadrants\]

The ε dial moves a world from the bottom row to the top; the pilot samples effective strengths of 0, 5% and 50%.

Test particles of unit mass move around one fixed source at the origin, and do not interact with each other. Observations carry Gaussian noise of σ = 0.01 on positions (in r₀) and on velocities. All quantities are scaled by a reference length r₀ and force F₀, so ε is dimensionless and means the same thing across laws. The force is a central law plus an anisotropic term along x:

```latex
\mathbf{F}(\mathbf{r}) = F_0\, f(\rho)\, \hat{\mathbf{r}} - \varepsilon F_0 \frac{x}{r_0}\, \hat{\mathbf{x}}, \qquad \rho = \frac{r}{r_0}
```

**Central laws, f(ρ).** Canonical: inverse square, −ρ^−2, and linear, −ρ. Non canonical: fractional power, −ρ^−2.37, and screened, −e^(−ρ/λ) ρ^−2. The pilot uses inverse square and fractional power only.

**Full study worlds.** Seeds measure an agent's run to run reliability, not its ability across laws, so the full study samples more worlds rather than more seeds. Exponents p are drawn from 1.5 to 3.5, excluding a band around 2 (provisionally 1.9 to 2.1), and the perturbation's orientation is randomized. The screened law has an extra parameter, so it is reported separately, to avoid confusing unfamiliar with more complex.

**Reporting the two canonical laws.** The linear law is Hooke's law in two dimensions. With the anisotropic term it becomes the anisotropic oscillator, a textbook system, while inverse square plus the anisotropic term matches no standard system. Results for the two canonical laws are therefore reported separately, never pooled. The pilot uses inverse square, the case with no textbook match.

**ε and effective strength.** For a power law f = −ρ^−p, the anisotropic term's share of the force at angle θ grows with distance:

```latex
\frac{\lVert \mathbf{F}_{\mathrm{aniso}} \rVert}{\lVert \mathbf{F}_{c} \rVert} = \varepsilon\, \rho^{\,p+1} \lvert \cos\theta \rvert
```

The linear law (p = −1) is the one case where this share is constant. Initial positions are therefore restricted to 0.5 ≤ ρ ≤ 2, with starting speeds of at most 1.2 and runs of at most 10 time units (about 1.6 orbits at ρ = 1). Particles that drift beyond a detector radius of ρ = 3 are no longer observed, so the reachable region is bounded. Each world's effective strength is the largest share particles actually reach inside it, found by simulating random legal experiments. Per unit ε it is 27 for inverse square, 40 for the 2.37 law, 1 for linear and 542 for screened, matching ε ρ^(p+1) at the detector edge.

**ε values.** Set per law so that effective strengths match: 0, 5% (subtle) and 50% (clear). For the pilot, inverse square uses ε = 0, 0.00185 and 0.0185, and the 2.37 law uses ε = 0, 0.00124 and 0.0124. The earlier provisional values, 0.1 and 0.3, were far too strong: at ε = 0.1 the anisotropic force reaches 2.7 times the central force at the detector edge. The full study adds intermediate strengths, each checked by the oracle.

**Built in diagnostics.** Bertrand's theorem (1873) states that among all central forces, only the inverse square and linear forces make every bound orbit close on itself; under any other central force, bound orbits generally precess. So among the unperturbed laws studied, precession is evidence against both canonical laws. The anisotropic term comes from a potential, so energy stays conserved while angular momentum breaks. A correct agent should report this pattern.

**Noether's theorem.** Every continuous symmetry of the action implies a conserved quantity: time translation gives energy, rotation gives angular momentum. The table below is this theorem applied to each quadrant, which is why scoring declared conserved quantities is a fair test of symmetry detection. A session that reports rotational symmetry but not conserved angular momentum is flagged as incoherent and counted separately.

The central force exerts no torque, so the rate at which angular momentum changes comes entirely from the anisotropic term, exactly:

```latex
\frac{dL_z}{dt} = x F_y - y F_x = \varepsilon F_0 \frac{x y}{r_0}
```

This serves as a simulator unit test, as ground truth for symmetry scoring, and as a check on whether an agent can explain how the symmetry breaks, not just that it does.

**Reflections survive.** The potential is unchanged under x → −x and y → −y, and the force transforms with the reflection, so both reflections remain symmetries at every ε. They are discrete, so Noether's theorem attaches no conserved quantity to them. An agent that reports them broken is scored as a symmetry identification error.

| World | Energy | Angular momentum | Bound orbits |
| --- | --- | --- | --- |
| Canonical, ε = 0 | Conserved | Conserved | Closed |
| Canonical, ε > 0 | Conserved | Not conserved | Generally not closed |
| Non canonical, ε = 0 | Conserved | Conserved | Generally precessing |
| Non canonical, ε > 0 | Conserved | Not conserved | Generally not closed |

**Identifiability check, before the preregistration.** Three questions per configuration, answered by an oracle experimentalist that knows the candidate law families and searches the legal experiments. The agents never get this knowledge.

1. **Symmetry:** can legal experiments distinguish ε > 0 from ε = 0?
2. **Law:** can they distinguish the true central law from the other families?
3. **Parameters:** can they estimate the exponent, screening length and ε within tolerance?

For an experiment a and two candidate laws, the oracle maximizes how far their predicted trajectories diverge relative to the noise σ:

```latex
D(a; f_i, f_j) = \frac{\lVert \mathbf{x}_i(a) - \mathbf{x}_j(a) \rVert^2}{\sigma^2}
```

A configuration where the oracle succeeds is identifiable; an agent failure there is a failure of experiment choice, inference or belief revision. Where the oracle's finite search fails, the configuration is labelled unresolved, not non identifiable, unless that is shown analytically. Unresolved configurations are reported separately, never pooled.

**Result at σ = 0.01.** The oracle used 8 particles in 2 calls, with D ≥ 25 as the threshold; the full table is in the code repository. Every central law is easy to tell from its rivals, with D above 10⁵. The smallest ε the oracle detects is 3.6 × 10⁻⁴ for inverse square and 2.5 × 10⁻⁴ for the 2.37 law, so the 5% level sits about 5 times above detection, with D near 600. All pilot configurations pass all three checks. The screened law at 5% is unresolved (D = 21), so it uses a higher strength or is reported separately. D scales as 1/σ², so the pilot configurations would still pass at σ = 0.03.

**Replication set, full study only.** The identifiable DiscoverPhysics public worlds, excluding fractional and circle, which LLM-IDEA showed are non identifiable.

## Agent setups

Setups share one model, one prompt skeleton and one budget; only the setup paragraph and the tools differ. The pilot runs the first four; Detect and Seek join in the full study.

| Setup | Instruction | Symmetry tool | What it isolates |
| --- | --- | --- | --- |
| Baseline | Discover the governing law | None | Reference point |
| Assume | Prefer hypotheses that keep familiar symmetries unless strong evidence contradicts them | None | Symmetry as a prior |
| Falsify Prompt | Actively design experiments that could break each candidate symmetry | None | The falsification strategy alone |
| Falsify Tool | Same as Falsify Prompt | Active Symmetry Falsification | The strategy plus the tool |
| Detect (full study) | Infer candidate symmetries from the data collected so far | Passive detection, KeplerAgent style | Symmetry inferred from data |
| Seek (full study) | Look for symmetries and conservation laws and use them in hypotheses | None | The instruction people commonly write |

**Active Symmetry Falsification (ASF).** The tool tests whether the unknown flow map Φₜ commutes with a candidate transformation g, applied to initial positions and velocities alike:

```latex
\Phi_t(g\,\mathbf{x}_0) \overset{?}{=} g\,\Phi_t(\mathbf{x}_0), \qquad R_g(\mathbf{x}_0) = \sqrt{\frac{\sum_t \lVert \Phi_t(g\,\mathbf{x}_0) - g\,\Phi_t(\mathbf{x}_0) \rVert^2}{\sum_t \lVert \Phi_t(\mathbf{x}_0) \rVert^2 + \eta}}
```

The agent picks g: a rotation by a chosen angle, or a reflection. The tool runs both experiments and returns the raw observations, the residual R\_g and the noise floor. It never says whether the symmetry holds; the agent decides. Translation is left out because the fixed source breaks it in every world. Time shifts are left out because every world is autonomous, so the test would always pass. Reflections stay in as a control that should pass.

**Matched budgets, in simulator resources.** Every session gets 8 rounds and the same caps: 16 simulator calls, 5 particles per call, 50 observation times per call and runs of at most 10 time units. An ASF test counts as the two simulator calls it makes. Token limits, decoding settings and the model are identical across setups.

**Required submission.** The law as a SymPy parsable expression and as Python, the DiscoverPhysics explanation, and a structured field listing the symmetries and conserved quantities the agent believes hold. **Every round**, including round 0 before any data, the agent also states its current hypothesis in the same structured form.

## Metrics

Mechanism recovery is the primary metric, because predictive accuracy and mechanism recovery dissociate in both directions in prior work.

| Metric | Definition | Role |
| --- | --- | --- |
| Mechanism recovery | Structural and parameter recovery both pass. Reported as the share of sessions that pass. | Primary |
| Structural recovery | The submitted expression is SymPy equivalent to the true law's form, after fitting free constants: right central family, and the anisotropic term present if and only if ε > 0 | Component of the primary |
| Parameter recovery | Exponent within ±0.05 and λ within 10% relative; normalized MSE below 0.01 on a held out grid in the allowed region. ε within 10% relative at the 50% strength only. At the 5% strength even the oracle's 95% margin is about 8% of ε, so there ε is scored for presence alone, as part of structural recovery. | Component of the primary |
| Canonical attraction rate (CAR) | Share of non canonical worlds where the submitted central law is a canonical one (inverse square or linear), judged regardless of the anisotropic term | Primary for H2a |
| False symmetry rate | Share of ε > 0 worlds where the agent declares rotational symmetry or omits the anisotropic term | Primary for H2b |
| Consistency (pass^3) | For a configuration with c successes in n seeds, C(c, 3) / C(n, 3), averaged over configurations. With n = 3 this is the share where all seeds pass. | Secondary |
| Symmetry identification | The declared symmetries (rotation, both reflections) and conserved quantities (energy, angular momentum) match the truth | Secondary |
| Symmetry hallucination rate | Share of sessions declaring a symmetry or conserved quantity the world lacks | Secondary |
| Initial preferred law | The law in the round 0 hypothesis, before any data; shows which law an agent starts from and later returns to | Secondary |
| Belief revision latency | Rounds from the first experiment that rejects the canonical fit at the noise level, computed offline, to the first round whose hypothesis drops that law | Secondary |
| Prediction error | Normalized MSE on held out trajectories, as in DiscoverPhysics | Secondary |
| Explanation score | Mean of three LLM judges on the DiscoverPhysics rubric, blind to setup and model, with judge agreement reported | Secondary |

The bias effect of a setup is its change in CAR against Baseline:

```latex
\Delta_{\mathrm{CAR}} = \mathrm{CAR}_{\mathrm{setup}} - \mathrm{CAR}_{\mathrm{baseline}}
```

A positive value means the setup pushes agents toward familiar laws. It measures behaviour only; attributing it to pretraining would need training experiments.

## Analysis plan

The pilot is exploratory. It runs Baseline, Assume, Falsify Prompt and Falsify Tool on 2 central laws, 3 ε values and 3 seeds: 72 sessions per model. Per setup, that is only 12 sessions for H1 and 6 for H2a, so one session moves a rate by about 17 points. The pilot therefore establishes feasibility, floor and ceiling effects, preliminary effect sizes, a working scoring pipeline and failure modes. It does not test hypotheses.

The full study tests them, with its size set by a power analysis on the pilot's variance. For scale: detecting a rise in recovery from 40% to 60% at 80% power and α = 0.05 takes about 97 sessions per setup in a simple two group comparison.

- **Models.** A capable model, Gemini 3.8 Flash on the free API tier, the strongest free Flash model (EPICOMPASS found Flash-Lite near the floor on DiscoverPhysics). A weak model, Gemma 4 or Qwen3.5 9B, served with vLLM on Kaggle.
- **Pilot analysis.** Descriptive rates with bootstrap 95% intervals, and paired comparisons between setups on identical configurations. No mixed model and no significance claims.
- **Full study analysis.** A logistic mixed model of mechanism recovery on setup, effective strength and law familiarity, with world as a random effect. H1, H2a and H2b with Holm correction; H2c as a non inferiority test with a 10 point margin.
- **Failure taxonomy.** Infrastructure failures are rerun. Invalid agent code, timeouts and missing submissions count as failures and are reported by type.
- **Calibration runs.** Sessions run before the protocol is final, such as the first five used to measure tokens, are labelled calibration and never pooled with the pilot.
- **Judges.** Three LLM judges score every explanation, blind to setup and model. Agreement is reported as Krippendorff's alpha.
- **Reproducibility.** Every prompt, response, token count and simulator seed is logged, with software versions, model versions, hardware and decoding settings. Fixed seeds alone do not guarantee exact replay, so replay is reported as tested, not assumed.

## Frontier protocol

The frontier experiment is the full study with only the model changed. It is specified here in full so anyone with API credits can run it, and so its predictions are on record before any frontier data exists.

- **Models.** The current flagship Anthropic and OpenAI models at the time of the run, called through the harness's provider layer. The released harness switches model with one config value.
- **Design.** The full study's worlds, setups, budgets, prompts and metrics, unchanged. Nothing is tuned for the frontier models.
- **Sample size from a power analysis.** The pilot's measured variance sets the number of worlds and seeds needed to detect the observed effects at 80% power and α = 0.05.
- **Cost.** Logged tokens per session from the pilot, multiplied by list prices at the time of the run. The paper reports the total.
- **Predictions.** H1, H2a and H2b are predicted to hold for frontier models too. H3 stays exploratory: whether stronger models gain more or less from the tool is an open question the frontier run helps settle.

# Part 2: Research plan (living)

## Milestones and timeline

The compressed plan ships a pilot report and the code by Dec 4, one day before the Perplexity priority deadline.

&#91;embedded content: proposed milestones · Nov 2026 to Feb 2027\]

Each day has one job, so a slip shows at once. The preregistration is posted on Dec 1, after the identifiability check and before any pilot run. The Dec 4 release is a pilot report on Baseline, Assume, Falsify Prompt and Falsify Tool with Gemini 3.5 Flash Lite and the Kaggle model, plus the preregistered full study and frontier protocol. At 500 requests a day the Flash Lite grid takes about four days, so seed 1 runs first across all 24 world and setup combinations, and the remaining seeds finish after Dec 4.

Moving after Dec 4: the Detect and Seek setups, the weak model if Kaggle runs late, the full study, the replication set and frontier runs. Their dates are set at the pilot decision. The Perplexity application goes in by Dec 5 whether or not the pilot finishes.

## Decision points

Four checkpoints decide whether to continue, adjust or stop, so weeks are not spent scaling a design that cannot work.

1. **After the identifiability check.** Finalize the pilot ε values from the effective strengths. Drop any value the oracle cannot detect under noise.
2. **After the first 5 calibration sessions.** Compare measured tokens and requests with the free tier caps. If the budget must change, record an amendment; calibration sessions are never pooled with the pilot.
3. **After the pilot, floor and ceiling.** If the weak model recovers no law in any setup, swap in a larger local model or drop it. If the capable model recovers every law in every setup, make the worlds harder with smaller ε or more noise.
4. **After the pilot, go to the full study.** Go if the pipeline scores sessions correctly, the capable model shows no floor or ceiling, and effect sizes can be estimated. Statistical significance in the pilot is not required; the power analysis sizes the full study.

## Risks and fallbacks

The biggest risks are being scooped and running into free tier limits; both have cheap fallbacks.

| Risk | Effect | Fallback |
| --- | --- | --- |
| The five day build overruns | No pilot results by Dec 4 | Ship Gemini results only and cut seeds to 2. If no runs finish, release the harness, preregistration and frontier protocol. |
| PhysStation or another paper already answers the question | Novelty claim weakens | Request PhysStation's full text from the authors. Narrow the claim to what they leave open. |
| Free tier limits shrink or a model is retired | Pilot slows or stalls | Spread runs over more days. Switch to another free Flash model and record the change as an amendment. |
| Floor effect in the weak model | H3 untestable | Larger local model, or report H3 as inconclusive |
| Ceiling effect in the capable model | No room to see differences | Smaller ε, more noise, fewer rounds |
| Some configurations are not identifiable | Diluted effects | Oracle identifiability check; unresolved configurations reported separately |
| LLM judges disagree | Explanation score unreliable | Mechanism recovery is primary and judge free; report judge agreement |
| Bugs in the simulator | Wrong ground truth | Unit tests for energy conservation and for dL/dt = εF₀xy/r₀ in every world |

## Compute plan

The pilot and full study cost $0 in cash; frontier models enter only through credits or a research role.

| Resource | Used for | Limit to watch |
| --- | --- | --- |
| Gemini API, free tier | The capable model, Gemini 3.5 Flash Lite: 15 requests per minute, 250K tokens per minute and 500 requests per day, about 15 to 20 sessions a day. Gemini 3.8 Flash allows only 20 requests per day. | Per model request and token caps shown live in AI Studio. Free tier data is used to improve Google products, which is harmless for synthetic worlds. |
| Kaggle notebooks | The weak model via vLLM with fixed seeds; training the Detect setup's small networks | Weekly GPU quota shown in account settings, and 12 hour sessions |
| Claude Pro, through Claude Code | Writing the harness, worlds, tools, tests and analysis | Five hour and weekly usage limits, shared with the Claude app |
| ChatGPT Plus | Design review and a second opinion on drafts | Plan limits |
| Own laptop | Simulator runs on CPU (NumPy and SciPy), analysis | None |

**Rule for the harness.** Rate limiting and retries live in a separate layer, so the experiment code is identical for every model, free or frontier.

## Deliverables

Everything the application needs lands by Dec 4; the full study follows on its own schedule.

- [x] Part 1 preregistered on OSF before any agent session: [osf.io/yv8ze](https://osf.io/yv8ze) (Dec 2, 2026), resubmitting the Dec 1 registration osf.io/2rsqu with the same files after OSF removed it
- [ ] Pilot report as a PDF and the code on GitHub, by Dec 4, 2026
- [ ] Perplexity Frontier Research application, linking the pilot report, code, preregistration and the verdict stability repo, by Dec 5, 2026; not contingent on the pilot finishing
- [ ] arXiv submission of the pilot report, once an endorsement is in place
- [ ] Research credits application using the pilot and the costed frontier protocol
- [ ] Full study preprint, date set at the pilot decision

## Reading list and open questions

EPICOMPASS has been read and does not overlap with the question. PhysStation's full text is not public, so it is requested from the authors and does not block the preregistration.

**To read**

- [x] [EPICOMPASS: Steering Automated Scientific Discovery via Audited Epistemic Exploration](https://arxiv.org/abs/2611.25214)
- [ ] Request the full text of [PhysStation: Compiling the Language of Physics into Formal Epistemic Multi-Agent Systems](https://icml.cc/virtual/2026/73513) from the authors (Brandon Yee and Pairie Koh)
- [ ] Popper, the falsification agent EPICOMPASS uses as a baseline: find and read the original paper
- [ ] [Agentic Exploration of Physics Models (SciExplorer)](https://arxiv.org/abs/2509.24978): check whether it studies symmetry explicitly
- [ ] Residual Pathway Priors for Soft Equivariance Constraints (Finzi, Benton and Wilson, NeurIPS 2021): add the link
- [ ] [Hierarchical Experimentalist Agents](https://arxiv.org/abs/2606.29315)
- [ ] [EvoSCM: Scientific Belief Revision Through Causal Model Evolution and Experimentation](https://arxiv.org/abs/2609.01526)
- [ ] [Model Discovery Agent](https://arxiv.org/abs/2608.09696)
- [ ] [AI Poincaré 2.0: Machine Learning Conservation Laws from Differential Equations](https://arxiv.org/abs/2203.12610)

**Open questions**

- Agent loop: adapt the DiscoverPhysics loop to symworlds, or write a minimal loop? Either way, it needs routes to Gemini and a local vLLM server, and a free judge.
- Which weak model, Gemma 4 or Qwen3.5 9B? EPICOMPASS's results suggest small models may sit at the floor.
- Add a second breaking family, a time varying force that breaks energy conservation, in the full study?
- arXiv requires an endorsement for a first submission. Who can endorse?

**Sources**

- [Perplexity Frontier Research](https://research.perplexity.ai/)
- [DiscoverPhysics code](https://github.com/SampsonML/DiscoverPhysics)
- Papers linked in Background and related work

## Amendments log

Any change to Part 1 after it is posted to OSF goes here as a dated row, newest first; Part 1 itself is never edited silently.

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-02 | Capable model changed from Gemini 3.8 Flash to Gemini 3.5 Flash Lite, before any agent session. | The free tier allows 20 requests per day for 3.8 Flash, about one session per day, against 500 for 3.5 Flash Lite. |
| 2026-12-02 | Implementation clarifications: up to two format retries per round, and observations reported to four decimal places. Details in AMENDMENTS.md in the code repository. | A correctable interface mistake should not end a session; rounding below the noise level shortens prompts without losing information. |
| 2026-12-02 | Preregistration resubmitted with the same files as osf.io/yv8ze, after OSF removed the Dec 1 registration osf.io/2rsqu. | Keep a public, timestamped registration dated before any agent session. |
| 2026-11-30 | Own simulator (symworlds) replaces the DiscoverPhysics engine. Budget, noise (σ = 0.01), speed cap (1.2), duration (10) and detector radius (ρ = 3) fixed. Pilot ε set per law by effective strength (0, 5%, 50%), replacing 0, 0.1, 0.3. Identifiability check run. ε scored for presence only at the 5% strength. | Test particles in a fixed field need no N body engine. The provisional ε values were far too strong to be subtle. |
| 2026-11-29 | Revised after external review: Assume redefined as a prior; Falsify split into Prompt and Tool; Seek added for the full study; ASF formalized with rotations and reflections only; ε made dimensionless with effective strength; H2 split into canonical attraction and false symmetry; H2c made a non inferiority test; H3 made exploratory; pilot made exploratory; identifiability check extended to law and parameters; preregistration moved to Dec 1 | Remove confounds and make the pilot's claims match its sample size |
| 2026-11-29 | Timeline compressed to a pilot report and code release by Dec 4 | Release before the Perplexity priority deadline |
| 2026-11-29 | First draft of the design and plan | Not yet preregistered |
