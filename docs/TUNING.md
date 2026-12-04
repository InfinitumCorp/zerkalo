# Zerkalo tuning

Zerkalo has no trained weights; its prediction model is the simulation. "Tuning" means fitting the
opinion-model parameters in `zerkalo/tuning.py` (`Tuning`) so forecasts are better calibrated.

**All reference targets are SYNTHETIC.** Each backtest scenario is generated from a seed
(`calibrate.make_scenario`); its target outcome is the mean of the same engine run under a hidden
reference parameter set (`calibrate.TRUTH`) with other seeds. This is a parameter-recovery backtest
with known dynamics. It is not real-world polling and the numbers are not real-world accuracy.

## Method (deterministic, no spend, `--mock` LLM)

- Metrics scored per scenario: final support, final oppose, exposure, final polarization, tipping round,
  and **premise lift** (support with the premise minus the same-seed no-premise baseline).
  Errors are normalised (tipping round by the horizon, lift by 0.25) and averaged.
- Candidate seeds `[11, 12, 13]`; target seeds `[1001, 1002, 1003, 1004]` (disjoint).
- Fit scenarios (generator seeds) `0-9`; early-stopping validation scenarios `200-203`; **held-out** scenarios
  `100-103` are never used for fitting or stopping.
- Search: coordinate descent over 16 parameters, 5-point grid per parameter shrinking by half each sweep,
  3 sweeps, objective = mean normalised error + 0.05 x max(0, 0.8 - p10-p90 coverage). The sweep that scores best
  on the validation scenarios is kept. Fully deterministic: `zerkalo calibrate --fit --sweeps 3`.
- Raw logs: `docs/calibration-before.json`, `docs/calibration-after.json`, `docs/fit.log`.

## Results (mean normalised error, lower is better)

| Set | Before | After | p10-p90 coverage before to after |
|---|---|---|---|
| Fit (10 scenarios) | 0.0837 | 0.0464 | 62% to 80% |
| **Held-out (4 scenarios)** | 0.0844 | 0.0794 | 54% to 50% |

Held-out per metric:

| Metric | Before | After |
|---|---|---|
| final_support | 0.037 | 0.029 |
| final_oppose | 0.029 | 0.030 |
| exposure | 0.107 | 0.123 |
| final_polarization | 0.022 | 0.014 |
| tipping_round | 0.193 | 0.214 |
| premise_lift | 0.117 | 0.068 |

Honest reading: the fit-set error drops sharply (0.084 to 0.046) but the held-out error improves only modestly
(0.084 to 0.079), and held-out p10-p90 coverage of the 3-seed score stays near 50%. That is a small-sample effect (see Interval coverage below), not a model
failure: use 5+ seeds and treat intervals as a lower bound on uncertainty. Tests pin both the held-out win and a bounded fit/held-out gap.

## Parameters (original defaults to tuned defaults)

| Parameter | Before | After |
|---|---|---|
| `confidence_base` | 0.45 | 0.2688 **←** |
| `confidence_uncertainty` | 0.9 | 0.9 |
| `learn_rate` | 0.3 | 0.3 |
| `certainty_damping` | 0.5 | 0.3438 **←** |
| `susceptibility_scale` | 1.0 | 0.625 **←** |
| `backfire` | 0.04 | 0.04 |
| `noise` | 0.01 | 0.01 |
| `premise_weight` | 2.0 | 3.25 **←** |
| `engagement_weight` | 0.1 | 0.0375 **←** |
| `activity_scale` | 1.0 | 1.3625 **←** |
| `strength_floor` | 0.25 | 0.375 **←** |
| `strength_span` | 0.6 | 0.6625 **←** |
| `homophily` | 0.75 | 0.75 |
| `follows` | 8 | 8 |
| `llm_blend` | 0.0 | 0.0 |
| `mock_pull` | 0.35 | 0.35 |
| `mock_premise_pull` | 0.25 | 0.125 **←** |

`follows` is a discrete graph knob and was not searched. `noise` has a floor of 0.005 so the mock agent stays stochastic.

## Failure found and fixed during tuning

A first fit that scored only the five outcome metrics collapsed premise effects (A/B lift roughly halved on the
example scenario) while looking better on the fit set. Adding **premise lift** as a scored metric and the coverage
penalty fixed it. `tests/test_directional.py` pins that a pro premise does not lower support on the example scenario.

## Forecast intervals

`zerkalo run --seeds N` repeats the run under N seeds and writes mean and p10-p90 for each headline metric to
`summary.json`, the report and the analyst prompt (the analyst is told to quote the spread, not a point estimate).
Default: 10 seeds with `--mock`, 1 otherwise.

## Decision log

`zerkalo run --log-decisions` writes `decisions.jsonl` (agent, round, feed, decision) for a later LLM fine-tune dataset.
Nothing is trained or downloaded here.

## Negative result: fit v3 (20 fit scenarios) not adopted

Enlarging the fit set to generator seeds `0-19` (validation `200-207`) and refitting from the original defaults
(`docs/fit-v3.log`) gave fit error 0.0626 on the larger set and held-out 0.0797, versus 0.0794 for the adopted v2 defaults.
That is no held-out gain, so v2 stays the shipped default and the fit/validation sets above are unchanged.
`zerkalo calibrate --original` scores the pre-tuning defaults and `--fit` now always starts from them, so results are reproducible.

## Interval coverage by number of seeds (measured, synthetic targets)

`zerkalo calibrate --intervals --out docs/interval-coverage.json` (pool of 16 seeds, 22 scenarios x 6 metrics).
The 3-seed p10-p90 band was far too narrow (raw coverage 64%), so reported bands from fewer than 5 seeds are widened
about the mean (x2.0 at 3 seeds, x1.5 at 4, x1.0 from 5). Reported coverage after widening:

| Seeds | Raw | Reported (widened) | Held-out only (reported) |
|---|---|---|---|
| 3 | 64% | 83% | 79% |
| 5 | 87% | 87% | 83% |
| 8 | 90% | 90% | 92% |
| 12 | 94% | 94% | 92% |
| 16 | 96% | 96% | 96% |

Nominal is 80%. This measures seed spread against a synthetic hidden-model reference; it does not cover real-world model error.
The report and analyst prompt quote the measured coverage for the seed count used (`uncertainty.BACKTEST_COVERAGE_BY_N`, pinned by test).

## k-fold cross-validation of the fitting procedure (4 folds, 36 fresh scenarios)

`zerkalo calibrate --cv 4 --out docs/cv.json` (log: `docs/cv.log`; ~27 min). Scenarios are generator seeds 400-435, none used in
fitting or validation. Per fold: refit on 27, score on the 9 held out, compared with the original and shipped defaults.

| | Original defaults | Shipped (v2) defaults | Refit per fold |
|---|---|---|---|
| Mean held-out error | 0.0742 | 0.0591 | 0.0742 |

Honest reading:
- The shipped defaults beat the original on 36 scenarios neither was fitted on (0.0591 vs 0.0742), so the v2 gain is not just
  fit-set memorisation. Caveat: targets still come from the same hidden synthetic reference family.
- The refit column equals the original in nearly every fold: started from the original defaults, the fit accepted (almost) no move on
  27 training scenarios because the validation early-stop rejected them. So this run does **not** show the fitting procedure itself
  reproduces the v2 gain from scratch on a different sample; it is sensitive to the scenario sample. Treat the shipped defaults as
  a good point estimate, not as evidence that the search procedure is robust.
