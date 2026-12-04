"""Calibration / backtest harness for the Zerkalo opinion model.

Zerkalo has no trained weights, so "fine tuning" means fitting the simulation's parameters
(``zerkalo.tuning.Tuning``) so its forecasts match reference outcomes.

Reference scenarios here are SYNTHETIC. Each is generated from a seed and its target outcome is
produced by running the same engine under a fixed hidden "truth" parameter set with other random
seeds. This is a parameter-recovery backtest with known dynamics, not real-world polling data,
and its numbers must never be presented as real-world accuracy.
"""

from __future__ import annotations

import asyncio
import math
import random
import statistics
from dataclasses import dataclass, field

from .config import Premise, Scenario, SegmentSpec
from .llm import MockLLM
from .simulation import Simulation
from .tuning import Tuning

# Hidden dynamics the synthetic targets are generated from (differs from the shipped defaults).
TRUTH = Tuning(confidence_base=0.38, confidence_uncertainty=0.7, learn_rate=0.2, certainty_damping=0.6,
               susceptibility_scale=1.15, backfire=0.06, noise=0.015, premise_weight=3.0, engagement_weight=0.05,
               activity_scale=1.2, strength_floor=0.3, strength_span=0.5, homophily=0.8, follows=8,
               llm_blend=0.3, mock_pull=0.3, mock_premise_pull=0.3)

# The shipped defaults before tuning (starting point of the fit, and the "before" row of docs/TUNING.md).
ORIGINAL = Tuning(confidence_base=0.45, confidence_uncertainty=0.9, learn_rate=0.3, certainty_damping=0.5,
                  susceptibility_scale=1.0, backfire=0.04, noise=0.01, premise_weight=2.0, engagement_weight=0.1,
                  activity_scale=1.0, strength_floor=0.25, strength_span=0.6, homophily=0.75, follows=8,
                  llm_blend=0.0, mock_pull=0.35, mock_premise_pull=0.25)

METRICS = ("final_support", "final_oppose", "exposure", "final_polarization", "tipping_round", "premise_lift")
# premise_lift = final support with the premise minus final support of the no-premise baseline, same seed:
# the quantity the A/B workflow actually reports, and a guard against a tuning that makes premises inert.
LIFT_SCALE = 0.25
TARGET_SEEDS = (1001, 1002, 1003, 1004)   # seeds used to build the synthetic targets
EVAL_SEEDS = (11, 12, 13)                 # different seeds used when scoring a candidate
FIT_SCENARIOS = tuple(range(0, 10))       # scenario generator seeds used for fitting
VAL_SCENARIOS = tuple(range(200, 204))    # early stopping: keep the sweep that validates best
HELDOUT_SCENARIOS = tuple(range(100, 104))  # never used for fitting
EXT_HELDOUT_SCENARIOS = tuple(range(300, 312))  # larger never-fitted set: the 4 above are too few to trust alone


def make_scenario(gen_seed: int, rounds: int = 8, n_agents: int = 100) -> Scenario:
    """A synthetic scenario: random segments, one premise. Deterministic in gen_seed."""
    r = random.Random(gen_seed * 977 + 13)
    k = r.randint(3, 5)
    raw = [r.uniform(0.5, 1.5) for _ in range(k)]
    segs = [SegmentSpec(name=f"seg{i}", share=raw[i] / sum(raw), baseline_stance=round(r.uniform(-0.6, 0.5), 2),
                        susceptibility=round(r.uniform(0.2, 0.8), 2)) for i in range(k)]
    prem = Premise(label="S", source="synthetic", text=f"synthetic premise {gen_seed}",
                   stance=round(r.choice([-1, 1]) * r.uniform(0.5, 0.95), 2), reach=round(r.uniform(0.08, 0.3), 2),
                   inject_round=r.randint(1, 3))
    return Scenario(name=f"synthetic-{gen_seed}", proposition="synthetic proposition", segments=segs, premise=prem,
                    n_agents=n_agents, n_llm_agents=max(6, n_agents // 10), rounds=rounds, random_seed=gen_seed)


def run_once(sc: Scenario, tuning: Tuning, seed: int, baseline: bool = False) -> dict:
    s = sc.model_copy(deep=True)
    s.tuning, s.random_seed = tuning, seed
    sim = Simulation(s, MockLLM(seed=seed), None) if baseline else Simulation(s, MockLLM(seed=seed))
    return asyncio.run(sim.run()).summary()


def _metric(summary: dict, name: str, rounds: int) -> float:
    v = summary[name]
    return float(rounds + 1 if (name == "tipping_round" and v is None) else v)  # "never tipped" = beyond the horizon


def ensemble(sc: Scenario, tuning: Tuning, seeds) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {m: [] for m in METRICS}
    for sd in seeds:
        s = run_once(sc, tuning, sd)
        b = run_once(sc, tuning, sd, baseline=True)
        for m in METRICS:
            out[m].append(s["final_support"] - b["final_support"] if m == "premise_lift" else _metric(s, m, sc.rounds))
    return out


_target_cache: dict[tuple, dict[str, float]] = {}


def target(gen_seed: int, rounds: int = 8) -> dict[str, float]:
    """Synthetic ground truth for a generated scenario (mean over TARGET_SEEDS under TRUTH)."""
    key = (gen_seed, rounds)
    if key not in _target_cache:
        sc = make_scenario(gen_seed, rounds)
        e = ensemble(sc, TRUTH, TARGET_SEEDS)
        _target_cache[key] = {m: statistics.fmean(v) for m, v in e.items()}
    return _target_cache[key]


def _err(metric: str, pred: float, tgt: float, rounds: int) -> float:
    scale = rounds if metric == "tipping_round" else LIFT_SCALE if metric == "premise_lift" else 1.0
    return abs(pred - tgt) / scale


@dataclass
class Score:
    mae: dict[str, float]
    total: float
    coverage: float            # share of targets inside the p10-p90 of the candidate's seed ensemble
    points: list[tuple[float, float]] = field(default_factory=list)  # (predicted, target) final_support


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def score(tuning: Tuning, gen_seeds=FIT_SCENARIOS, seeds=EVAL_SEEDS, rounds: int = 8) -> Score:
    errs: dict[str, list[float]] = {m: [] for m in METRICS}
    hits = n = 0
    pts: list[tuple[float, float]] = []
    for g in gen_seeds:
        sc = make_scenario(g, rounds)
        tgt = target(g, rounds)
        e = ensemble(sc, tuning, seeds)
        for m in METRICS:
            errs[m].append(_err(m, statistics.fmean(e[m]), tgt[m], rounds))
            n += 1
            hits += percentile(e[m], 0.1) <= tgt[m] <= percentile(e[m], 0.9)
        pts.append((statistics.fmean(e["final_support"]), tgt["final_support"]))
    mae = {m: statistics.fmean(v) for m, v in errs.items()}
    return Score(mae=mae, total=statistics.fmean(mae.values()), coverage=hits / n, points=pts)


def calibration_curve(points: list[tuple[float, float]], bins: int = 4) -> list[dict]:
    """Reliability table: mean predicted vs mean target support per predicted-support bin."""
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(p, t) for p, t in points if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if sel:
            out.append({"bin": f"{lo:.2f}-{hi:.2f}", "n": len(sel), "predicted": round(statistics.fmean(p for p, _ in sel), 4),
                        "target": round(statistics.fmean(t for _, t in sel), 4)})
    return out


# ---------------------------------------------------------------------------- fitting

FIT_PARAMS = ("confidence_base", "confidence_uncertainty", "learn_rate", "certainty_damping", "susceptibility_scale",
              "backfire", "noise", "premise_weight", "engagement_weight", "activity_scale", "strength_floor",
              "strength_span", "homophily", "llm_blend", "mock_pull", "mock_premise_pull")


def _grid(name: str, cur: float, step: float) -> list[float]:
    f = Tuning.model_fields[name]
    lo = next((m.ge for m in f.metadata if hasattr(m, "ge")), 0.0)
    hi = next((m.le for m in f.metadata if hasattr(m, "le")), 1.0)
    vals = {round(min(hi, max(lo, cur + k * step)), 4) for k in (-2, -1, 0, 1, 2)}
    return sorted(vals)


COVERAGE_TARGET = 0.8


def objective(s: Score) -> float:
    """Mean normalised error plus a penalty when the p10-p90 band under-covers (anti over-confidence)."""
    return s.total + 0.05 * max(0.0, COVERAGE_TARGET - s.coverage)


def _drift(t: Tuning, ref: Tuning, params) -> float:
    """Mean normalised distance of the searched parameters from a reference (ridge regulariser)."""
    d = []
    for n in params:
        f = Tuning.model_fields[n]
        lo = next((m.ge for m in f.metadata if hasattr(m, "ge")), 0.0)
        hi = next((m.le for m in f.metadata if hasattr(m, "le")), 1.0)
        d.append(abs(getattr(t, n) - getattr(ref, n)) / (hi - lo))
    return statistics.fmean(d)


def fit(start: Tuning | None = None, sweeps: int = 3, params=FIT_PARAMS, gen_seeds=FIT_SCENARIOS,
        log=None, val_seeds=VAL_SCENARIOS, ridge: float = 0.0) -> tuple[Tuning, list[dict]]:
    """Deterministic coordinate descent with a shrinking grid. No randomness beyond the fixed seeds.

    ridge > 0 adds ridge * mean normalised drift from ``start`` to the objective (shrinks toward the start).
    """
    best = start or Tuning()
    ref = best
    obj = lambda t, gs: objective(score(t, gs)) + ridge * _drift(t, ref, params)
    best_s = obj(best, gen_seeds)
    val = lambda t: objective(score(t, val_seeds)) if val_seeds else 0.0  # unregularised, honest
    keep, keep_v = best, val(best)
    history = [{"sweep": 0, "total": round(best_s, 5), "val": round(keep_v, 5)}]
    for sw in range(sweeps):
        shrink = 0.5 ** sw
        for name in params:
            cur = getattr(best, name)
            f = Tuning.model_fields[name]
            lo = next((m.ge for m in f.metadata if hasattr(m, "ge")), 0.0)
            hi = next((m.le for m in f.metadata if hasattr(m, "le")), 1.0)
            for v in _grid(name, cur, 0.25 * (hi - lo) * shrink * 0.5):
                if v == cur:
                    continue
                cand = best.model_copy(update={name: v})
                s = obj(cand, gen_seeds)
                if s < best_s - 1e-9:
                    best, best_s = cand, s
        v = val(best)
        history.append({"sweep": sw + 1, "total": round(best_s, 5), "val": round(v, 5)})
        if v < keep_v:
            keep, keep_v = best, v
        if log:
            log(f"sweep {sw + 1}: fit error {best_s:.5f}, validation {v:.5f} (best {keep_v:.5f})")
    return keep, history


def evaluate(tuning: Tuning) -> dict:
    """Fit-set and held-out scores plus the calibration curve."""
    fit_s, held = score(tuning, FIT_SCENARIOS), score(tuning, HELDOUT_SCENARIOS)
    ext = score(tuning, EXT_HELDOUT_SCENARIOS)
    return {
        "heldout_ext": {"total": round(ext.total, 5), "coverage_p10_p90": round(ext.coverage, 3), "mae": {k: round(v, 5) for k, v in ext.mae.items()}},
        "fit": {"total": round(fit_s.total, 5), "coverage_p10_p90": round(fit_s.coverage, 3), "mae": {k: round(v, 5) for k, v in fit_s.mae.items()}},
        "heldout": {"total": round(held.total, 5), "coverage_p10_p90": round(held.coverage, 3), "mae": {k: round(v, 5) for k, v in held.mae.items()}},
        "calibration_curve": calibration_curve(fit_s.points + held.points),
        "note": "synthetic parameter-recovery backtest; targets come from a hidden reference model, not real polling",
    }


# ---------------------------------------------------------------------------- interval coverage

COVERAGE_POOL = tuple(range(21, 37))   # 16 seeds, disjoint from EVAL_SEEDS and TARGET_SEEDS


def interval_coverage(tuning: Tuning, ns=(3, 5, 8, 12, 16), gen_seeds=None, pool=COVERAGE_POOL) -> dict:
    """How often the *reported* p10-p90 band (after small-sample widening) holds the synthetic reference, by N seeds.

    Scenarios: fit + validation + held-out; reported separately for the held-out set. Synthetic targets only.
    """
    from .uncertainty import widen_factor
    sets = {"all": tuple(gen_seeds or (*FIT_SCENARIOS, *VAL_SCENARIOS, *HELDOUT_SCENARIOS)), "heldout": HELDOUT_SCENARIOS}
    ens = {g: ensemble(make_scenario(g), tuning, pool) for g in {*sets["all"], *sets["heldout"]}}
    out: dict = {"seeds_pool": list(pool), "note": "synthetic reference targets, not real polling", "by_n": {}}
    for n in ns:
        k = widen_factor(n)
        row = {}
        for name, gs in sets.items():
            for widened in (False, True):
                hits = tot = 0
                for g in gs:
                    tgt = target(g)
                    for m in METRICS:
                        xs = ens[g][m][:n]
                        mu, lo, hi = statistics.fmean(xs), percentile(xs, 0.1), percentile(xs, 0.9)
                        f = k if widened else 1.0
                        hits += mu - f * (mu - lo) <= tgt[m] <= mu + f * (hi - mu)
                        tot += 1
                row[f"{name}_{'widened' if widened else 'raw'}"] = round(hits / tot, 3)
        out["by_n"][str(n)] = {"widen": k, **row}
    return out


# ---------------------------------------------------------------------------- cross-validation

CV_SCENARIOS = tuple(range(400, 436))   # 36 scenarios disjoint from every set above


def cross_validate(folds: int = 3, sweeps: int = 3, pool=CV_SCENARIOS, params=FIT_PARAMS, log=None) -> dict:
    """k-fold CV of the *fitting procedure*: fit on k-1 folds (from ORIGINAL), score on the held-out fold.

    Fold j holds scenarios pool[j::folds]. Compares the refit against the untouched original defaults and the shipped
    defaults on the same held-out folds, so the gain attributable to fitting is measured out-of-sample.
    """
    rows = []
    for j in range(folds):
        test = tuple(g for i, g in enumerate(pool) if i % folds == j)
        train = tuple(g for i, g in enumerate(pool) if i % folds != j)
        t, _ = fit(ORIGINAL, sweeps=sweeps, params=params, gen_seeds=train, val_seeds=())
        row = {"fold": j, "train": list(train), "test": list(test), "fitted": t.model_dump()}
        for name, tn in (("original", ORIGINAL), ("shipped", Tuning()), ("refit", t)):
            row[name] = round(score(tn, test).total, 5)
        rows.append(row)
        if log:
            log(f"fold {j}: original {row['original']}  shipped {row['shipped']}  refit {row['refit']}")
    mean = {k: round(statistics.fmean(r[k] for r in rows), 5) for k in ("original", "shipped", "refit")}
    return {"folds": rows, "mean_heldout_error": mean,
            "note": "synthetic parameter-recovery backtest; targets come from a hidden reference model, not real polling"}
