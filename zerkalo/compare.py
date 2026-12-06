"""Design the outcome: A/B test premise variants against the same synthetic public.

Every variant runs in the same world, with the same agents, graph and random stream
(common random numbers), so differences in outcome come from the premise alone.
With seeds > 1 every variant is replayed on the same seeds, ranked by mean support,
and shown with its min-max range, so a gap can be read against run-to-run noise.
Seed k of a variant and seed k of the baseline share all randomness, so the table also
reports the paired difference against baseline and on how many seeds the variant beats it.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .config import Scenario
from .llm import LLM
from .simulation import RunResult, Simulation


def variant_dir(out_dir: Path, label: str) -> Path:
    """A premise label is a folder name, not a path."""
    if label in {"", ".", ".."} or label != Path(label).name:
        raise ValueError(f"premise label is not a single folder name: {label!r}")
    root = out_dir.resolve()
    dest = (root / label).resolve()
    if dest.parent != root:
        raise ValueError(f"premise label is not a single folder name: {label!r}")
    return dest


async def compare(sc: Scenario, llm: LLM, out_dir: Path, include_baseline: bool = True, progress=None,
                  seeds: int = 1) -> list[RunResult]:
    if seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {seeds}")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = Simulation(sc, llm)
    await base.setup()
    premises = ([None] if include_baseline else []) + sc.all_premises()
    results = []
    for p in premises:
        label = p.label if p else "baseline"
        dest = variant_dir(out_dir, label)
        if progress:
            progress(label)
        res = await base.fork(p).run()
        for k in range(1, seeds):
            res.replicates.append((await base.fork(p).run(run_seed=sc.random_seed + k)).summary())
        res.save(dest)
        if res.replicates:
            (dest / "replicates.json").write_text(json.dumps([res.summary()] + res.replicates, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
        results.append(res)
    (out_dir / "comparison.md").write_text(table(sc, results), encoding="utf-8")
    return results


def supports(r: RunResult) -> list[float]:
    """Final support of the primary run and every replicate seed."""
    return [r.summary()["final_support"]] + [s["final_support"] for s in r.replicates]


def paired(sc: Scenario, r: RunResult, baseline: RunResult) -> tuple[float, int, int]:
    """Mean per-seed support difference vs baseline, seeds won in the goal's direction, seeds paired."""
    diffs = [v - b for v, b in zip(supports(r), supports(baseline))]
    sign = 1 if sc.goal == "increase" else -1
    wins = sum(1 for d in diffs if sign * d > 0)
    return statistics.fmean(diffs), wins, len(diffs)


def rank(sc: Scenario, results: list[RunResult]) -> list[RunResult]:
    sign = 1 if sc.goal == "increase" else -1
    return sorted(results, key=lambda r: sign * statistics.fmean(supports(r)), reverse=True)


def table(sc: Scenario, results: list[RunResult]) -> str:
    multi = any(r.replicates for r in results)
    baseline = next((r for r in results if r.premise is None), None)
    pair = multi and baseline is not None
    rows = []
    for i, r in enumerate(rank(sc, results), 1):
        s = r.summary()
        label = r.premise.label if r.premise else "baseline"
        text = (r.premise.text[:70] + "…") if r.premise and len(r.premise.text) > 70 else (r.premise.text if r.premise else "—")
        sup = supports(r)
        mean = statistics.fmean(sup)
        spread = f" | {min(sup):.0%}–{max(sup):.0%}" if multi else ""
        if pair:
            if r is baseline:
                spread += " | — | —"
            else:
                d, wins, n = paired(sc, r, baseline)
                spread += f" | {d:+.1%} | {wins}/{n}"
        rows.append(f"| {i} | {label} | {mean:.0%}{spread} | {mean - s['baseline_support']:+.0%} | {s['final_oppose']:.0%} "
                    f"| {s['exposure']:.0%} | {s['final_polarization']:.2f} | {text} |")
    if multi:
        n = max(len(supports(r)) for r in results)
        head = f"Support is the mean over {n} seeds; Oppose, Exposure and Polarization are from the first seed.\n"
        if pair:
            head += ("vs baseline is the mean per-seed difference from the baseline run on the same seed; "
                     f"Wins counts seeds where the variant beats baseline in the goal's direction ({sc.goal}).\n\n"
                     "| Rank | Variant | Support (mean) | Range | vs baseline | Wins | Δ | Oppose | Exposure "
                     "| Polarization | Premise |\n"
                     "|---|---|---|---|---|---|---|---|---|---|---|\n")
        else:
            head += ("\n| Rank | Variant | Support (mean) | Range | Δ | Oppose | Exposure | Polarization | Premise |\n"
                     "|---|---|---|---|---|---|---|---|---|\n")
    else:
        head = ("| Rank | Variant | Support | Δ | Oppose | Exposure | Polarization | Premise |\n"
                "|---|---|---|---|---|---|---|---|\n")
    return (f"# Zerkalo™ comparison — {sc.name}\n\nGoal: **{sc.goal}** support for: {sc.proposition}\n\n"
            + head + "\n".join(rows) + "\n")
