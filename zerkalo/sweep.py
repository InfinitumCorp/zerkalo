"""Sensitivity sweep: how the outcome responds to one premise parameter.

The premise under test is replayed with one field (reach, stance or inject_round) set to
each value in turn, against the same world, agents, graph and random stream as a no-premise
baseline. The result is a response curve: final support per value, with the min-max range and
the paired difference vs baseline when replayed on several seeds.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .compare import paired, supports, variant_dir
from .config import Premise, Scenario
from .llm import LLM
from .simulation import RunResult, Simulation

PARAMS = ("reach", "stance", "inject_round")
MAX_VALUES = 50


def parse_values(param: str, raw: str) -> list[float | int]:
    """'0.05,0.1,0.2' -> [0.05, 0.1, 0.2]; tokens may be ranges 'start:stop:step'
    (inclusive, e.g. '0:0.4:0.1'). Validated for the parameter, de-duplicated, order kept."""
    if param not in PARAMS:
        raise ValueError(f"unknown sweep parameter {param!r} (choose from {', '.join(PARAMS)})")
    out: list[float | int] = []
    for tok in (t.strip() for t in raw.split(",")):
        if not tok:
            continue
        for v in _expand(param, tok):
            _check(param, v, _fmt(v))
            if v not in out:
                out.append(v)
    if not out:
        raise ValueError("no sweep values given")
    if len(out) > MAX_VALUES:
        raise ValueError(f"too many sweep values ({len(out)}; at most {MAX_VALUES})")
    return out


def _num(param: str, tok: str) -> float | int:
    try:
        return int(tok) if param == "inject_round" else float(tok)
    except ValueError:
        raise ValueError(f"bad {param} value {tok!r}") from None


def _expand(param: str, tok: str) -> list[float | int]:
    """'0.1' -> [0.1]; 'start:stop:step' -> inclusive range, e.g. '0:0.3:0.1' -> [0, 0.1, 0.2, 0.3]."""
    parts = [x.strip() for x in tok.split(":")]
    if len(parts) == 1:
        return [_num(param, tok)]
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"bad {param} range {tok!r} (use start:stop:step)")
    start, stop, step = (_num(param, x) for x in parts)
    if step <= 0:
        raise ValueError(f"range step must be > 0, got {parts[2]}")
    if stop < start:
        raise ValueError(f"range stop must be >= start in {tok!r}")
    n = int((stop - start) / step + 1e-9)
    if n + 1 > MAX_VALUES:
        raise ValueError(f"range {tok!r} gives too many values (at most {MAX_VALUES})")
    if param == "inject_round":
        return [int(start + i * step) for i in range(n + 1)]
    # round away float noise (0.1 * 3 = 0.30000000000000004) so labels and de-dup stay clean
    return [round(start + i * step, 10) for i in range(n + 1)]


def _check(param: str, v: float | int, tok: str) -> None:
    if param == "reach" and not 0.0 <= v <= 1.0:
        raise ValueError(f"reach must be within 0..1, got {tok}")
    if param == "stance" and not -1.0 <= v <= 1.0:
        raise ValueError(f"stance must be within -1..1, got {tok}")
    if param == "inject_round" and v < 1:
        raise ValueError(f"inject_round must be >= 1, got {tok}")


def pick_premise(sc: Scenario, label: str | None) -> Premise:
    premises = sc.all_premises()
    if not premises:
        raise ValueError("scenario has no premise or variants to sweep")
    if label is None:
        return premises[0]
    for p in premises:
        if p.label.casefold() == label.casefold():
            return p
    raise ValueError(f"no premise labelled {label!r} (have: {', '.join(p.label for p in premises)})")


def _fmt(v: float | int) -> str:
    return str(v) if isinstance(v, int) else f"{v:g}"


def point(premise: Premise, param: str, value: float | int) -> Premise:
    return premise.model_copy(update={param: value, "label": f"{premise.label}-{param}-{_fmt(value)}"})


async def sweep(sc: Scenario, llm: LLM, out_dir: Path, param: str, values: list[float | int],
                label: str | None = None, seeds: int = 1, progress=None) -> tuple[RunResult, list[tuple[float | int, RunResult]]]:
    """Returns (baseline, [(value, result), …]) in the order of values. Writes sweep.md and sweep.json."""
    if seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {seeds}")
    base_premise = pick_premise(sc, label)
    if param == "inject_round" and (late := [v for v in values if v > sc.rounds]):
        raise ValueError(f"inject_round {late[0]} is after the last round ({sc.rounds})")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = Simulation(sc, llm)
    await base.setup()

    async def replay(p: Premise | None, name: str) -> RunResult:
        if progress:
            progress(name)
        res = await base.fork(p).run()
        for k in range(1, seeds):
            res.replicates.append((await base.fork(p).run(run_seed=sc.random_seed + k)).summary())
        dest = res.save(variant_dir(out_dir, name))
        if res.replicates:
            (dest / "replicates.json").write_text(json.dumps([res.summary()] + res.replicates, ensure_ascii=False,
                                                             indent=2), encoding="utf-8")
        return res

    baseline = await replay(None, "baseline")
    points = []
    for v in values:
        p = point(base_premise, param, v)
        points.append((v, await replay(p, p.label)))
    (out_dir / "sweep.md").write_text(table(sc, base_premise, param, baseline, points), encoding="utf-8")
    (out_dir / "sweep.json").write_text(json.dumps(curve(sc, base_premise, param, baseline, points), ensure_ascii=False,
                                                   indent=2), encoding="utf-8")
    return baseline, points


def best(sc: Scenario, points: list[tuple[float | int, RunResult]]) -> tuple[float | int, RunResult]:
    sign = 1 if sc.goal == "increase" else -1
    return max(points, key=lambda vr: sign * statistics.fmean(supports(vr[1])))


def curve(sc: Scenario, premise: Premise, param: str, baseline: RunResult,
          points: list[tuple[float | int, RunResult]]) -> dict:
    rows = []
    for v, r in points:
        sup = supports(r)
        d, wins, n = paired(sc, r, baseline)
        rows.append({"value": v, "label": r.premise.label, "support_mean": round(statistics.fmean(sup), 4),
                     "support_min": min(sup), "support_max": max(sup), "vs_baseline": round(d, 4),
                     "wins": wins, "seeds": n, "oppose": r.summary()["final_oppose"],
                     "exposure": r.summary()["exposure"]})
    bsup = supports(baseline)
    return {"scenario": sc.name, "goal": sc.goal, "premise": premise.label, "param": param,
            "baseline_support_mean": round(statistics.fmean(bsup), 4), "points": rows,
            "best_value": best(sc, points)[0]}


def table(sc: Scenario, premise: Premise, param: str, baseline: RunResult,
          points: list[tuple[float | int, RunResult]]) -> str:
    c = curve(sc, premise, param, baseline, points)
    n = len(supports(baseline))
    rows = [f"| {_fmt(p['value'])}{' ★' if p['value'] == c['best_value'] else ''} | {p['support_mean']:.0%} "
            f"| {p['support_min']:.0%}–{p['support_max']:.0%} | {p['vs_baseline']:+.1%} | {p['wins']}/{p['seeds']} "
            f"| {p['oppose']:.0%} | {p['exposure']:.0%} |" for p in c["points"]]
    return (f"# Zerkalo™ sweep — {sc.name}\n\nGoal: **{sc.goal}** support for: {sc.proposition}\n\n"
            f"Premise **{premise.label}** with `{param}` varied (other fields as in the scenario). "
            f"Baseline (no premise) support: {c['baseline_support_mean']:.0%}"
            f"{f' (mean over {n} seeds)' if n > 1 else ''}.\n"
            "vs baseline is the mean per-seed difference from the baseline run on the same seed; Wins counts seeds "
            f"where the point beats baseline in the goal's direction. ★ marks the best value. Oppose and Exposure are "
            "from the first seed.\n\n"
            f"| {param} | Support (mean) | Range | vs baseline | Wins | Oppose | Exposure |\n"
            "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
