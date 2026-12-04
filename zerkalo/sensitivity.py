"""One-at-a-time sensitivity of a forecast to the model's tuning knobs.

Seed intervals (uncertainty.py) cover dynamics noise only. This asks the other question: how much would the
headline forecast move if a tuning parameter were somewhat wrong? Each knob is scaled down and up by ``rel`` (clamped
to its validated range), the scenario is re-run on the same public under the same seeds, and the mean change in
final support is reported, largest first. A knob that moves the forecast a lot is where model error matters most.
"""

from __future__ import annotations

import statistics

from .simulation import Simulation
from .tuning import Tuning
from .uncertainty import reseeded

KNOBS = [n for n, f in Tuning.model_fields.items()]


def _bounds(name: str) -> tuple[float, float]:
    lo = hi = None
    for m in Tuning.model_fields[name].metadata:
        lo = getattr(m, "ge", lo)
        hi = getattr(m, "le", hi)
    return lo, hi


def perturbed(base: Tuning, name: str, factor: float) -> Tuning:
    """Copy of base with one knob multiplied by factor, clamped to its range (ints rounded)."""
    cur = getattr(base, name)
    lo, hi = _bounds(name)
    v = min(hi, max(lo, cur * factor))
    if isinstance(cur, int) and not isinstance(cur, bool):
        v = int(round(v))
    return base.model_copy(update={name: v})


async def _mean_support(template: Simulation, premise, tuning: Tuning, seeds: list[int]) -> float:
    vals = []
    for sd in seeds:
        res = await reseeded(template, sd, premise, tuning).run()
        vals.append(res.summary()["final_support"])
    return statistics.fmean(vals)


async def sensitivity(sim: Simulation, premise, rel: float = 0.25, n_seeds: int = 3) -> dict:
    """Run on a set-up (sim.setup() awaited) Simulation. Returns baseline and per-knob effects, sorted by impact."""
    base = sim.sc.tuning
    seed0 = sim.sc.random_seed
    seeds = [seed0 + 1000 * k for k in range(max(1, n_seeds))]
    template = reseeded(sim, seed0, premise)
    b = await _mean_support(template, premise, base, seeds)
    rows = []
    for name in KNOBS:
        cur = getattr(base, name)
        lo_t, hi_t = perturbed(base, name, 1 - rel), perturbed(base, name, 1 + rel)
        lo_v, hi_v = getattr(lo_t, name), getattr(hi_t, name)
        if lo_v == hi_v == cur:
            continue
        lo = await _mean_support(template, premise, lo_t, seeds) if lo_v != cur else b
        hi = await _mean_support(template, premise, hi_t, seeds) if hi_v != cur else b
        rows.append({"knob": name, "value": cur, "low_value": lo_v, "high_value": hi_v,
                     "support_at_low": round(lo, 4), "support_at_high": round(hi, 4),
                     "delta_low": round(lo - b, 4), "delta_high": round(hi - b, 4),
                     "swing": round(abs(hi - lo), 4)})
    rows.sort(key=lambda r: (-r["swing"], r["knob"]))
    total = sum(r["swing"] for r in rows) or 1.0
    # root-sum-square of one-at-a-time swings/2: a rough (independence-assuming) model-uncertainty half-width
    half = (sum((r["swing"] / 2) ** 2 for r in rows)) ** 0.5
    return {"scenario": sim.sc.name, "relative_perturbation": rel, "seeds": seeds, "baseline_support": round(b, 4),
            "model_uncertainty_halfwidth": round(half, 4),
            "knobs": [{**r, "share": round(r["swing"] / total, 3)} for r in rows],
            "note": "one-at-a-time, +/- relative change per knob on the same public and seeds; not a calibrated interval"}


def to_markdown(res: dict) -> str:
    out = [f"# Sensitivity: {res['scenario']}", "",
           f"Baseline final support {res['baseline_support']:.1%} (mean of {len(res['seeds'])} seeds). Each knob moved by "
           f"±{res['relative_perturbation']:.0%}. Rough model-uncertainty half-width (root-sum-square): ±{res['model_uncertainty_halfwidth']:.1%}.", "",
           "| Knob | Value | Support at low | Support at high | Swing | Share |", "|---|---|---|---|---|---|"]
    for r in res["knobs"]:
        out.append(f"| {r['knob']} | {r['value']} | {r['support_at_low']:.1%} ({r['low_value']}) | "
                   f"{r['support_at_high']:.1%} ({r['high_value']}) | {r['swing']:.1%} | {r['share']:.0%} |")
    out += ["", f"_{res['note']}_"]
    return "\n".join(out) + "\n"
