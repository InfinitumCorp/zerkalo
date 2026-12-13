"""Design the outcome: A/B test premise variants against the same synthetic public.

Every variant runs in the same world, with the same agents, graph and random stream
(common random numbers), so differences in outcome come from the premise alone.
With seeds > 1 every variant is replayed on the same further seeds, ranked by mean support and
shown with its min-max range and its paired difference against the baseline.
Writes comparison.md (the ranking, then how far each variant moved each segment) and the same
numbers as comparison.json. When a comparison is stopped part-way (Ctrl+C, an LLM or disk error),
both are still written for the variants that finished, and say which ones are missing.
"""

from __future__ import annotations

import json
import re
import statistics
import unicodedata
from pathlib import Path

from .config import Premise, Scenario
from .ensemble import check_seeds, mean_support, paired, run_seeds, supports, total_failures
from .llm import LLM
from .public import Public
from .report import md_cell, one_line
from .rundata import write_artifact
from .simulation import RunResult, Simulation


# Folder names that Windows refuses or silently rewrites (runs are shared across OSes).
_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10)),
             "conin$", "conout$", "com¹", "com²", "com³", "lpt¹", "lpt²", "lpt³"}  # Windows device names


MAX_LABEL = 64


def _folder_key(label: str) -> str:
    """How a case-insensitive filesystem (Windows, macOS) sees the folder name. macOS also ignores
    Unicode normalization: a composed "é" and "e" + combining accent open the same folder."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", label).casefold())


def variant_dir(out_dir: Path, label: str) -> Path:
    """A premise label is a folder name, not a path."""
    if label in {"", ".", ".."} or label != Path(label).name:
        raise ValueError(f"premise label is not a single folder name: {label!r}")
    if len(label) > MAX_LABEL:
        # Each variant is a folder under the run folder; a long label breaks Windows paths (and
        # the 255-char name limit everywhere) only when that variant is saved, after paid runs.
        raise ValueError(f"premise label is longer than {MAX_LABEL} characters: {label[:40]!r}…")
    if _BAD_CHARS.search(label) or label != label.rstrip(". ") or label.split(".")[0].rstrip(" ").casefold() in _RESERVED:
        raise ValueError(f"premise label is not a portable folder name: {label!r}")
    root = out_dir.resolve()
    dest = (root / label).resolve()
    if dest.parent != root:
        raise ValueError(f"premise label is not a single folder name: {label!r}")
    return dest


def check_labels(sc: Scenario, out_dir: Path, include_baseline: bool = True) -> None:
    """Every variant needs its own folder. Raises ValueError before anything is written."""
    labels = [p.label for p in sc.all_premises()]
    if len({_folder_key(x) for x in labels}) != len(labels):
        raise ValueError("premise labels must be unique (ignoring case); two variants would overwrite one run folder")
    if include_baseline and "baseline" in {_folder_key(x) for x in labels}:
        raise ValueError("premise label 'baseline' is reserved for the no-premise run; rename that variant")
    for name in ("comparison.md", "comparison.json"):
        # That variant's folder would take the name of a file compare writes after every (paid) run.
        if name in {_folder_key(x) for x in labels}:
            raise ValueError(f"premise label '{name}' is reserved for the comparison table; rename that variant")
    for label in labels:
        variant_dir(Path(out_dir), label)


async def compare(sc: Scenario, llm: LLM, out_dir: Path, include_baseline: bool = True, progress=None,
                  seeds: int = 1, public: Public | None = None,
                  done: dict[str, RunResult] | None = None) -> list[RunResult]:
    """``done``: runs a stopped comparison already finished, by label (see ``resume``); they are
    not run again, except for any seeds they are short of. ``public`` must then be the one they were
    made with."""
    check_seeds(seeds)
    check_labels(sc, out_dir, include_baseline)
    planned = plan(sc, include_baseline)
    have = {label: r for label, _ in planned if (r := (done or {}).get(label))}
    for label, r in have.items():
        # Its mean would cover seeds the new variants never ran on: the ranking and the paired
        # "vs baseline" columns would compare different random streams. Checked before any paid run.
        if (had := len(supports(r))) > seeds:
            raise ValueError(f"variant {label!r} already ran on {had} seed(s), more than {seeds}; "
                             f"compare with seeds={had}")
    base = Simulation(sc, llm)
    await base.prepare(public)

    def complete(label: str) -> bool:
        return label in have and len(supports(have[label])) >= seeds

    def finished() -> list[RunResult]:
        return [have[label] for label, _ in planned if complete(label)]

    try:
        for label, p in planned:
            if complete(label):
                continue
            dest = variant_dir(out_dir, label)
            if progress:
                progress(label)
            # A stop between seeds still saves the ones that ran, for --resume to build on.
            res = await run_seeds(base.fork(p), seeds, earlier=have.get(label), on_stop=lambda r: r.save(dest))
            res.save(dest)
            have[label] = res
    except BaseException:  # includes Ctrl+C: the finished variants were paid for, so still compare them
        if finished():
            try:
                write(sc, finished(), out_dir, missing=[label for label, _ in planned if not complete(label)])
            except OSError:
                pass  # the error that stopped the run is the one to report
        raise
    results = finished()
    write(sc, results, out_dir)
    return results


def plan(sc: Scenario, include_baseline: bool = True) -> list[tuple[str, Premise | None]]:
    """(folder name, premise) of every run a comparison makes, in the order it makes them."""
    premises = ([None] if include_baseline else []) + sc.all_premises()
    return [(p.label if p else "baseline", p) for p in premises]


def write(sc: Scenario, results: list[RunResult], out_dir: Path, missing: list[str] | None = None) -> None:
    """comparison.md and comparison.json. ``missing``: variants a stopped comparison never finished."""
    text, data = table(sc, results), as_data(sc, results)
    if missing:
        title, _, body = text.partition("\n\n")
        names = ", ".join(md_cell(x) for x in missing)
        text = f"{title}\n\n**Incomplete:** the comparison stopped before these variants finished: {names}.\n\n{body}"
        data["missing"] = missing
    write_artifact(out_dir / "comparison.md", text)
    write_artifact(out_dir / "comparison.json", json.dumps(data, ensure_ascii=False, indent=2))


def rank(sc: Scenario, results: list[RunResult]) -> list[RunResult]:
    """Best first by final support (the mean over seeds, when replayed) in the goal's direction."""
    sign = 1 if sc.goal == "increase" else -1
    return sorted(results, key=lambda r: sign * mean_support(r), reverse=True)


def _label(r: RunResult) -> str:
    return r.premise.label if r.premise else "baseline"


def segment_shifts(r: RunResult) -> dict[str, float]:
    """How far each segment's mean stance moved (final minus initial), averaged over the seeds."""
    shifts: dict[str, list[float]] = {}
    for summary in (r.summary(), *r.replicates):
        for name, seg in summary["segments"].items():
            shifts.setdefault(name, []).append(seg["final"] - seg["initial"])
    return {name: round(statistics.fmean(v), 4) for name, v in shifts.items()}


def as_data(sc: Scenario, results: list[RunResult]) -> dict:
    """The comparison as data (comparison.json): variants best first."""
    baseline = next((r for r in results if r.premise is None), None)
    variants = []
    for i, r in enumerate(rank(sc, results), 1):
        s = r.summary()
        row = {
            "rank": i, "label": _label(r), "premise": s["premise"],
            "support_mean": round(mean_support(r), 4),
            "support_min": min(supports(r)), "support_max": max(supports(r)),
            "support_delta": round(mean_support(r) - s["baseline_support"], 4),
            "oppose": s["final_oppose"], "exposure": s["exposure"], "polarization": s["final_polarization"],
            "llm_failures": total_failures(r),
            "segment_shifts": segment_shifts(r),
        }
        if baseline and r is not baseline:
            diff, wins, _ = paired(r, baseline, sc.goal)
            row |= {"vs_baseline": round(diff, 4), "wins": wins}
        if r.spread:
            row["spread"] = r.spread
        variants.append(row)
    return {
        "scenario": sc.name, "proposition": sc.proposition, "goal": sc.goal,
        "seeds": max((len(supports(r)) for r in results), default=1),
        "best": variants[0]["label"] if variants else None,
        "variants": variants,
    }


def segment_table(sc: Scenario, results: list[RunResult]) -> str:
    """Which message moves whom: mean stance shift per segment (rows) and variant (columns)."""
    ranked = rank(sc, results)
    shifts = [segment_shifts(r) for r in ranked]
    names = list(dict.fromkeys(name for s in shifts for name in s))
    if len(ranked) < 2 or not names:
        return ""
    sign = 1 if sc.goal == "increase" else -1
    rows = []
    for name in names:
        values = [s.get(name) for s in shifts]
        shown = ["—" if v is None else f"{v:+.2f}" for v in values]
        # Star the variant that moved this segment furthest toward the goal, unless the printed numbers tie.
        top = max((i for i, v in enumerate(values) if v is not None), key=lambda i: sign * values[i])
        if shown.count(shown[top]) == 1:
            shown[top] += " ★"
        rows.append("| " + " | ".join([md_cell(name), *shown]) + " |")
    columns = ["Segment", *(md_cell(_label(r)) for r in ranked)]
    return ("\n## By segment\n\nChange in mean stance (-1 against to +1 for) from the first round to the last. "
            "★ marks the variant that moved the segment furthest toward the goal.\n\n"
            f"| {' | '.join(columns)} |\n{'|---' * len(columns)}|\n" + "\n".join(rows) + "\n")


def table(sc: Scenario, results: list[RunResult]) -> str:
    seeds = max((len(supports(r)) for r in results), default=1)
    baseline = next((r for r in results if r.premise is None), None)
    columns = ["Rank", "Variant", "Support"]
    if seeds > 1:
        columns[-1] = "Support (mean)"
        columns.append("Range")
        if baseline:
            columns += ["vs baseline", "Wins"]
    columns += ["Δ", "Oppose", "Exposure", "Polarization", "Premise"]
    rows = []
    for i, r in enumerate(rank(sc, results), 1):
        s = r.summary()
        label = _label(r)
        text = (r.premise.text[:70] + "…") if r.premise and len(r.premise.text) > 70 else (r.premise.text if r.premise else "—")
        if r.premise and r.premise.audience:
            text = f"(to {', '.join(r.premise.audience)}) {text}"
        cells = [str(i), md_cell(label), f"{mean_support(r):.0%}"]
        if seeds > 1:
            cells.append(f"{min(supports(r)):.0%}–{max(supports(r)):.0%}")
            if baseline:
                if r is baseline:
                    cells += ["—", "—"]
                else:
                    diff, wins, n = paired(r, baseline, sc.goal)
                    cells += [f"{diff:+.1%}", f"{wins}/{n}"]
        cells += [f"{mean_support(r) - s['baseline_support']:+.0%}", f"{s['final_oppose']:.0%}",
                  f"{s['exposure']:.0%}", f"{s['final_polarization']:.2f}", md_cell(text)]
        rows.append("| " + " | ".join(cells) + " |")
    note = ""
    if seeds > 1:
        note = (f"Each variant was replayed on {seeds} seeds. Support and Δ are means; Oppose, Exposure and "
                "Polarization are from the first seed.\n")
        if baseline:
            note += ("vs baseline is the mean difference from the baseline run on the same seed; Wins counts the "
                     "seeds where the variant beat the baseline in the goal's direction.\n")
        note += "\n"
    return (f"# Zerkalo™ comparison — {one_line(sc.name)}\n\nGoal: **{sc.goal}** support for: {one_line(sc.proposition)}\n\n"
            f"{note}| {' | '.join(columns)} |\n{'|---' * len(columns)}|\n" + "\n".join(rows) + "\n"
            + segment_table(sc, results))
