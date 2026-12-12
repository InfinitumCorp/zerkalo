"""Find the dose: how the outcome responds to one setting of a premise.

The premise is replayed with ``reach``, ``stance``, ``inject_round`` or ``audience`` set to each
value in turn, in the same world, with the same agents, graph and random stream as a no-premise
baseline. The result is a response curve: final support per value and its difference from the
baseline, with the spread when each point is replayed on several seeds.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .compare import _BAD_CHARS, MAX_LABEL, variant_dir
from .config import Premise, Scenario, segment_key
from .ensemble import check_seeds, mean_support, paired, run_seeds, supports, total_decisions, total_failures
from .llm import LLM
from .public import Public
from .report import md_cell, one_line
from .rundata import ensure_dir, write_text_atomic
from .simulation import RunResult, Simulation

PARAMS = ("reach", "stance", "inject_round", "audience")
# Audience values besides segment names: the whole public, and "the whole public, then every segment".
EVERYONE, EACH = "all", "each"
BOUNDS = {"reach": (0.0, 1.0), "stance": (-1.0, 1.0)}
# Each value is a whole simulation (times --seeds); the cap catches a mistyped step.
MAX_VALUES = 50


def format_value(v) -> str:
    return str(v) if isinstance(v, (int, str)) else f"{v:.10g}"


def _number(param: str, text: str):
    try:
        v = int(text) if param == "inject_round" else float(text)
    except ValueError:
        kind = "a whole number" if param == "inject_round" else "a number"
        raise ValueError(f"bad {param} value {text!r}: expected {kind}") from None
    if not math.isfinite(v):
        raise ValueError(f"bad {param} value {text!r}: expected a number")
    return v


def _expand(param: str, token: str) -> list:
    """``0.1`` is one value; ``start:stop:step`` is every step from start up to and including stop."""
    parts = [x.strip() for x in token.split(":")]
    if len(parts) == 1:
        return [_number(param, parts[0])]
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"bad {param} range {token!r} (use start:stop:step)")
    start, stop, step = (_number(param, x) for x in parts)
    if step <= 0:
        raise ValueError(f"bad {param} range {token!r}: the step must be above 0")
    if stop < start:
        raise ValueError(f"bad {param} range {token!r}: stop is below start")
    steps = (stop - start) / step + 1e-9
    if not steps < MAX_VALUES:  # also true for an infinite quotient (a vanishingly small step)
        raise ValueError(f"{param} range {token!r} gives too many values (at most {MAX_VALUES})")
    return [start + i * step for i in range(int(steps) + 1)]


def parse_values(param: str, text: str) -> list:
    """``"0.05,0.1,0.2"`` or ``"0:0.4:0.1"`` (or a mix) to a list: validated, duplicates dropped, order kept."""
    if param not in PARAMS:
        raise ValueError(f"unknown sweep parameter {param!r} (choose from {', '.join(PARAMS)})")
    out: list = []
    for token in (t.strip() for t in text.split(",")):
        if not token:
            continue
        # Segment names stay text here; resolve_audiences matches them once the segments are known.
        for v in [token] if param == "audience" else _expand(param, token):
            if param in BOUNDS:
                lo, hi = BOUNDS[param]
                if not lo <= v <= hi:
                    raise ValueError(f"{param} must be within {lo:g} to {hi:g}, got {format_value(v)}")
                # Rounding drops float noise (0.1 * 3 = 0.30000000000000004) and makes values that
                # would share a folder name one value; + 0.0 turns -0.0 into 0.0.
                v = round(v, 10) + 0.0
            elif param == "inject_round" and v < 1:
                raise ValueError(f"inject_round must be 1 or more, got {v}")
            if v not in out:
                out.append(v)
            if len(out) > MAX_VALUES:
                raise ValueError(f"too many sweep values (at most {MAX_VALUES})")
    if not out:
        raise ValueError("no sweep values given")
    return out


def resolve_audiences(values: list[str], segments: list[str]) -> list[str]:
    """Audience values as the segments are really spelled: ``each`` expands to the whole public
    (``all``) followed by every segment. A segment actually named "all" or "each" wins, and ``each`` then
    has no separate whole-public value."""
    if not segments:
        raise ValueError("sweeping the audience needs `segments` in the scenario (or --public)")
    known = {segment_key(s): s for s in segments}
    out: list[str] = []
    for v in values:
        key = segment_key(v)
        if key in known:
            chosen = [known[key]]
        elif key == EVERYONE:
            chosen = [EVERYONE]
        elif key == EACH:
            # A segment called "All" stands in for the whole public, as above; sweeping both would
            # put "audience-all" and "audience-All" in one folder on Windows and macOS.
            chosen = [*([] if EVERYONE in known else [EVERYONE]), *known.values()]
        else:
            raise ValueError(f"no segment named {v!r} (have: {', '.join(known.values())}; or {EVERYONE}, {EACH})")
        if EVERYONE in chosen and EVERYONE in known:
            # Run folders and sweep.json record the audience as this text, and "all" there means the
            # whole public: the segment's run would silently have been a whole-public run.
            raise ValueError(f"a segment named exactly {EVERYONE!r} cannot be swept by audience, as {EVERYONE!r} "
                             "means the whole public; rename the segment (for example 'All')")
        out += [x for x in chosen if x not in out]
    if len(out) > MAX_VALUES:
        raise ValueError(f"too many sweep values (at most {MAX_VALUES})")
    return out


def pick_premise(sc: Scenario, label: str | None = None) -> Premise:
    """The premise to vary: the one with ``label``, else the scenario's first."""
    premises = sc.all_premises()
    if not premises:
        raise ValueError("scenario has no premise or variants to sweep")
    if label is None:
        return premises[0]
    matches = [p for p in premises if p.label.casefold() == label.casefold()]
    if not matches:
        raise ValueError(f"no premise labelled {label!r} (have: {', '.join(p.label for p in premises)})")
    return matches[0]


def point(premise: Premise, param: str, value) -> Premise:
    """``premise`` with one setting replaced. Its label names the run folder."""
    if param == "audience":
        audience = [] if value == EVERYONE else [value]
        return premise.model_copy(update={"audience": audience, "label": _audience_label(value)})
    return premise.model_copy(update={param: value, "label": f"{param}-{format_value(value)}"})


def _audience_label(name: str) -> str:
    """A segment name as a folder name. When it has to be altered (a slash, too long), a digest of
    the real name keeps two segments from sharing a folder."""
    label = f"audience-{name}"
    safe = _BAD_CHARS.sub("-", label).rstrip(". ")
    if safe == label and len(label) <= MAX_LABEL:
        return label
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    return f"{safe[:MAX_LABEL - 9].rstrip('. ')}-{digest}"


def check_sweep(sc: Scenario, param: str, values: list, label: str | None = None, seeds: int = 1) -> Premise:
    """Everything that can be wrong with a sweep, checked before anything is simulated or written."""
    check_seeds(seeds)
    premise = pick_premise(sc, label)
    if param == "inject_round" and (late := [v for v in values if v > sc.rounds]):
        raise ValueError(f"inject_round {late[0]} is after the last round ({sc.rounds})")
    if param != "inject_round" and premise.inject_round > sc.rounds:
        raise ValueError(f"premise {premise.label!r} is injected in round {premise.inject_round} but the run has "
                         f"only {sc.rounds} rounds; every value would give the same result")
    return premise


async def sweep(sc: Scenario, llm: LLM, out_dir: Path, param: str, values: list, label: str | None = None,
                seeds: int = 1, progress=None, public: Public | None = None,
                done: dict[str, RunResult] | None = None) -> dict:
    """Run the baseline and one variant per value; write sweep.md and sweep.json; return the curve.
    ``done``: runs a stopped sweep already finished, by folder name (see ``resume``); any seeds they
    are short of are added."""
    premise = check_sweep(sc, param, values, label, seeds)
    out_dir = ensure_dir(Path(out_dir))
    base = Simulation(sc, llm)
    await base.prepare(public)

    have = dict(done or {})

    def complete(name: str) -> bool:
        return name in have and len(supports(have[name])) >= seeds

    async def replay(p: Premise | None, name: str) -> RunResult:
        if complete(name):
            return have[name]
        if progress:
            progress(name)
        dest = variant_dir(out_dir, name)
        # A stop between seeds still saves the ones that ran, for --resume to build on.
        res = await run_seeds(base.fork(p), seeds, earlier=have.get(name), on_stop=lambda r: r.save(dest))
        res.save(dest)
        return res

    baseline = await replay(None, "baseline")
    points = []
    try:
        for v in values:
            p = point(premise, param, v)
            points.append((v, await replay(p, p.label)))
    except BaseException:  # includes Ctrl+C: the finished points were paid for, so still chart them
        # A resumed sweep may also hold values listed after the one that stopped it.
        ran = dict(points)
        for v in values:
            name = point(premise, param, v).label
            if v not in ran and complete(name):
                ran[v] = have[name]
        points = [(v, ran[v]) for v in values if v in ran]
        if points:
            try:
                write(sc, curve(sc, premise, param, baseline, points), out_dir,
                      missing=[v for v in values if v not in ran])
            except OSError:
                pass  # the error that stopped the run is the one to report
        raise
    result = curve(sc, premise, param, baseline, points)
    write(sc, result, out_dir)
    return result


def plan(sc: Scenario, param: str, values: list, label: str | None = None) -> list[tuple[str, Premise | None]]:
    """(folder name, premise) of every run a sweep makes, in the order it makes them."""
    premise = pick_premise(sc, label)
    points = [point(premise, param, v) for v in values]
    return [("baseline", None), *((p.label, p) for p in points)]


def write(sc: Scenario, result: dict, out_dir: Path, missing: list | None = None) -> None:
    """sweep.md and sweep.json. ``missing``: values a stopped sweep never finished."""
    text = table(sc, result)
    if missing:
        result = {**result, "missing": missing}
        title, _, body = text.partition("\n\n")
        names = ", ".join(format_value(v) for v in missing)
        text = f"{title}\n\n**Incomplete:** the sweep stopped before these values finished: {names}.\n\n{body}"
    write_text_atomic(out_dir / "sweep.md", text)
    write_text_atomic(out_dir / "sweep.json", json.dumps(result, ensure_ascii=False, indent=2))


def curve(sc: Scenario, premise: Premise, param: str, baseline: RunResult, points: list) -> dict:
    rows = []
    for value, res in points:
        diff, wins, n = paired(res, baseline, sc.goal)
        summary = res.summary()
        rows.append({
            "value": value, "run": res.premise.label,
            "support_mean": round(mean_support(res), 4),
            "support_min": min(supports(res)), "support_max": max(supports(res)),
            "vs_baseline": round(diff, 4), "wins": wins, "seeds": n,
            "oppose": summary["final_oppose"], "exposure": summary["exposure"],
            "sharers": res.spread["sharers"], "shares": res.spread["shares"], "depth": res.spread["depth"],
            "llm_decisions": total_decisions(res), "llm_failures": total_failures(res),
        })
    sign = 1 if sc.goal == "increase" else -1
    # Ties go to the value listed first: with a flat curve the sweep should not suggest spending more.
    best = max(rows, key=lambda row: sign * row["support_mean"])
    return {
        "scenario": sc.name, "proposition": sc.proposition, "goal": sc.goal, "premise": premise.label,
        "param": param, "seeds": len(supports(baseline)),
        "baseline_support_mean": round(mean_support(baseline), 4),
        "best_value": best["value"], "points": rows,
    }


def table(sc: Scenario, result: dict) -> str:
    n, param = result["seeds"], result["param"]
    rows = []
    for p in result["points"]:
        star = " ★" if p["value"] == result["best_value"] else ""
        cells = [md_cell(format_value(p["value"])) + star, f"{p['support_mean']:.0%}"]
        if n > 1:
            cells.append(f"{p['support_min']:.0%}–{p['support_max']:.0%}")
        cells.append(f"{p['vs_baseline'] * 100:+.1f}")
        if n > 1:
            cells.append(f"{p['wins']}/{p['seeds']}")
        cells += [f"{p['oppose']:.0%}", f"{p['exposure']:.0%}", f"{p['sharers']:,}"]
        rows.append("| " + " | ".join(cells) + " |")
    columns = [param, "Support", *(["Range"] if n > 1 else []), "vs baseline (points)", *(["Wins"] if n > 1 else []),
               "Oppose", "Exposure", "Sharers"]
    seeds_note = (f" Each point was replayed on {n} seeds: Support and vs baseline are means, Wins counts the seeds "
                  "that beat the baseline in the goal's direction, Oppose, Exposure and Sharers are from the first seed."
                  if n > 1 else "")
    if param == "audience":
        seeds_note += (" `reach` is a share of the audience, so a small segment means fewer people reached "
                       "directly; Support is always of the whole public.")
    return (f"# Zerkalo™ sweep — {one_line(sc.name)}\n\nGoal: **{sc.goal}** support for: {one_line(sc.proposition)}\n\n"
            f"Premise **{md_cell(result['premise'])}** with `{param}` varied; its other settings are unchanged. "
            f"Baseline (no premise) support: {result['baseline_support_mean']:.0%}. ★ marks the best value. "
            "Sharers is how many people passed the message on."
            f"{seeds_note}\n\n| {' | '.join(columns)} |\n{'|---' * len(columns)}|\n" + "\n".join(rows) + "\n")
