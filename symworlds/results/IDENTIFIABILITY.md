# Identifiability check, sigma = 0.01

Oracle design: 8 particles in 2 calls (radii 0.75 and 1.5 r0; angles 0, 45, 90 and 135 degrees; tangential speed 0.85 of circular, capped at 1.2), 50 observations over 10 time units. Rivals are fitted by least squares over their free parameters. D is the separation between the true world and the best rival, in units of sigma squared; D >= 25 counts as identifiable. A failed check means unresolved, not non identifiable.

Effective strength is the largest share of the anisotropic force in the central force that random legal experiments reach inside the detector radius (rho <= 3). Per unit eps: inverse square 27, fractional (p = 2.37) 40.3, linear 1, screened (lam = 1) 542.

## Smallest eps the oracle can detect

| Law | Min detectable eps |
| --- | --- |
| Inverse square | 3.6e-4 |
| Linear | 1.6e-3 |
| Fractional, p = 2.37 | 2.5e-4 |
| Screened, lam = 1 | 1.0e-4 |

## Configurations, eps set per law by target effective strength

| World | Target strength | eps | D symmetry | D law | Parameters within tolerance |
| --- | --- | --- | --- | --- | --- |
| Inverse square | 0 | 0 | n/a | 2.6e5 | yes |
| Inverse square | 5% | 0.00185 | 561 | 2.5e5 | yes |
| Inverse square | 50% | 0.0185 | 5.0e4 | 2.3e5 | yes |
| Linear | 0 | 0 | n/a | 3.7e8 | yes |
| Linear | 5% | 0.05 | 2.3e4 | 3.8e8 | yes |
| Linear | 50% | 0.5 | 1.8e6 | 1.4e8 | yes |
| Fractional | 0 | 0 | n/a | 2.4e6 | yes |
| Fractional | 5% | 0.00124 | 617 | 2.4e6 | yes |
| Fractional | 50% | 0.0124 | 5.7e4 | 2.4e6 | yes |
| Screened | 0 | 0 | n/a | 4.4e6 | yes |
| Screened | 5% | 9.2e-5 | 21 | 4.4e6 | no (unresolved) |
| Screened | 50% | 0.00092 | 2.0e3 | 4.4e6 | yes |

## Reading

- Every central law is easy for the oracle to tell from its rivals (D in the hundreds of thousands or more), including inverse square against exponents outside 1.9 to 2.1.
- The original provisional eps values (0.1 and 0.3) are far too strong: for inverse square, eps = 0.1 means an anisotropic force 2.7 times the central force at the detector edge.
- At 5% effective strength the break is about 5 times above the oracle's detection limit for the pilot laws: detectable by a careful experimenter, not obvious.
- Recovering eps within 10% at the 5% level is near the limit even for the oracle (two standard errors are about 8% of eps). The exponent's standard error is about 1e-4, far inside the 0.05 tolerance.
- The screened law at 5% is unresolved; use a higher strength for it or report it separately.
- D scales as 1 / sigma^2, so at sigma = 0.03 every D above is 9 times smaller; the pilot configurations stay above 25.

Raw output: `identifiability_sigma0.01.json`.
