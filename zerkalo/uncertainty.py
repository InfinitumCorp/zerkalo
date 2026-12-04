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

# Measured on the held-out synthetic backtest (docs/TUNING.md): how often a seed-only p10-p90 band
# contained the reference outcome. Nominal is 80%; the shortfall is model/scenario uncertainty the seeds miss.
BACKTEST_COVERAGE = 0.50
NOMINAL_COVERAGE = 0.80

INTERVAL_METRICS = ("final_support", "final_oppose", "exposure", "final_polarization", "support_delta")


def reseeded(sim: Simulation, seed: int, premise) -> Simulation:
    """Same world and population (reset to their starting stances), new random seed and graph."""
    sc = sim.sc.model_copy(update={"random_seed": seed})
    s = Simulation(sc, sim.llm, premise)
    s.world = sim.world
    s.agents = [type(a)(**{**a.__dict__, "stance": a.initial_stance, "memory": []}) for a in sim.agents]
    t = sc.tuning
    s.graph = build_graph(s.agents, seed, t.follows, t.homophily)
    return s


def _summ(xs: list[float]) -> dict:
    return {"mean": round(statistics.fmean(xs), 4), "p10": round(percentile(xs, 0.1), 4),
            "p90": round(percentile(xs, 0.9), 4), "min": round(min(xs), 4), "max": round(max(xs), 4)}


def aggregate(summaries: list[dict], seeds: list[int]) -> dict:
    out: dict = {"n_seeds": len(summaries), "seeds": seeds, "metrics": {}}
    for m in INTERVAL_METRICS:
        out["metrics"][m] = _summ([float(s[m]) for s in summaries])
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
