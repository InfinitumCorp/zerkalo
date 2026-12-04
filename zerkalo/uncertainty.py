"""Forecast uncertainty: re-run the same public under N random seeds and report intervals.

The seeds change the follow graph, who is online each round and the decision noise, so the
interval reflects dynamics uncertainty for this population and premise. It does not cover
model misspecification or how well the synthetic public matches a real one.
"""

from __future__ import annotations

import statistics

from .calibrate import percentile
from .llm import LLM
from .config import Premise
from .network import build_graph
from .simulation import RunResult, Simulation

# Measured on the synthetic backtest (docs/interval-coverage.json, docs/TUNING.md): how often the reported p10-p90
# band contained the reference outcome, by number of seeds, after the small-sample widening below.
# Nominal is 80%; the remainder is model/scenario uncertainty the seeds do not capture.
BACKTEST_COVERAGE_BY_N = {3: 0.83, 5: 0.87, 8: 0.90, 12: 0.94, 16: 0.96}
NOMINAL_COVERAGE = 0.80


def widen_factor(n: int) -> float:
    """Inflate the sample p10-p90 half-widths for few seeds (3 seeds covered only 64% raw; 5+ seeds cover >=87%)."""
    return 1.0 if n >= 5 else 1.0 + 0.5 * (5 - max(n, 2))


def backtest_coverage(n: int) -> float:
    """Measured coverage for the nearest measured seed count not above n (3 if fewer)."""
    ks = [k for k in sorted(BACKTEST_COVERAGE_BY_N) if k <= n]
    return BACKTEST_COVERAGE_BY_N[ks[-1] if ks else min(BACKTEST_COVERAGE_BY_N)]

INTERVAL_METRICS = ("final_support", "final_oppose", "exposure", "final_polarization", "support_delta")


def reseeded(sim: Simulation, seed: int, premise, tuning=None) -> Simulation:
    """Same world and population (reset to their starting stances), new random seed and graph."""
    sc = sim.sc.model_copy(update={"random_seed": seed, **({"tuning": tuning} if tuning is not None else {})})
    s = Simulation(sc, sim.llm, premise)
    s.world = sim.world
    s.agents = [type(a)(**{**a.__dict__, "stance": a.initial_stance, "memory": []}) for a in sim.agents]
    t = sc.tuning
    s.graph = build_graph(s.agents, seed, t.follows, t.homophily)
    return s


def _summ(xs: list[float], bounds: tuple[float, float] | None = (0.0, 1.0)) -> dict:
    mu, lo, hi = statistics.fmean(xs), percentile(xs, 0.1), percentile(xs, 0.9)
    k = widen_factor(len(xs))
    wlo, whi = mu - k * (mu - lo), mu + k * (hi - mu)
    if bounds:
        wlo, whi = max(bounds[0], wlo), min(bounds[1], whi)
    return {"mean": round(mu, 4), "p10": round(wlo, 4), "p90": round(whi, 4), "raw_p10": round(lo, 4),
            "raw_p90": round(hi, 4), "widen": k, "min": round(min(xs), 4), "max": round(max(xs), 4)}


def aggregate(summaries: list[dict], seeds: list[int]) -> dict:
    out: dict = {"n_seeds": len(summaries), "seeds": seeds, "metrics": {}}
    for m in INTERVAL_METRICS:
        out["metrics"][m] = _summ([float(s[m]) for s in summaries], (-1.0, 1.0) if m == "support_delta" else (0.0, 1.0))
    tips = [s["tipping_round"] for s in summaries if s["tipping_round"] is not None]
    out["tipping_round"] = {"share_tipped": round(len(tips) / len(summaries), 3),
                            **(_summ([float(t) for t in tips]) if tips else {})}
    return out


async def run_with_intervals(sim: Simulation, premise, n: int, progress=None) -> tuple[RunResult, dict | None]:
    """Primary run on the scenario seed (sim is consumed), plus n-1 reseeded runs; n<=1 gives no interval."""
    base = sim.sc.random_seed
    template = reseeded(sim, base, premise)   # pristine copy before the primary run mutates agents
    primary = await sim.run(progress=progress)
    if n <= 1:
        return primary, None
    sums, seeds = [primary.summary()], [base]
    for k in range(1, n):
        sd = base + 1000 * k
        res = await reseeded(template, sd, premise).run()
        sums.append(res.summary())
        seeds.append(sd)
    iv = aggregate(sums, seeds)
    primary.intervals = iv
    return primary, iv
