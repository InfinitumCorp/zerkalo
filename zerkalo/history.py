"""What is in a runs folder: one line per run, comparison and sweep, newest first. No model calls."""

from __future__ import annotations

from pathlib import Path

from .roster import interview_counts
from .rundata import RunDataError, read_json


def _read(path: Path) -> dict | None:
    try:
        return read_json(path, dict)
    except (OSError, RunDataError):
        return None


def _percent(v) -> str:
    return f"{v:.0%}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "?"


def _run(folder: Path) -> dict:
    s = _read(folder / "summary.json")
    if s is None:
        return {"kind": "run", "about": "summary.json is damaged", "mock": False}
    premise = s.get("premise")
    label = premise.get("label", "?") if isinstance(premise, dict) else "baseline"
    about = f"{label}: support {_percent(s.get('baseline_support'))} → {_percent(s.get('final_support'))}"
    if isinstance(s.get("ensemble"), dict):
        about += f" (mean {_percent(s['ensemble'].get('final_support_mean'))} of {s['ensemble'].get('seeds')} seeds)"
    if isinstance(stopped := s.get("stopped_early"), dict):
        about += f" · stopped after round {s.get('rounds')} of {stopped.get('planned_rounds')}"
    if asked := _asked(folder):
        about += f" · {asked} interviewed"
    return {"kind": "run", "about": about, "mock": s.get("mock") is True}


def _scenario_name(runs: list[Path]) -> str | None:
    """The scenario name saved with the first of ``runs`` that has a readable one."""
    for run in runs:
        name = (_read(run / "scenario.json") or {}).get("name")
        if isinstance(name, str):
            return name
    return None


def _asked(run: Path) -> int:
    """How many people have saved interview answers in one run folder (0 when the log is unreadable)."""
    try:
        return len(interview_counts(run)[0])
    except (OSError, RunDataError):
        return 0


def _asked_across(runs: list[Path]) -> str:
    """" · N interviewed in K runs" for a comparison or sweep, or "" when nobody was asked."""
    per_run = [n for n in (_asked(d) for d in runs) if n]
    if not per_run:
        return ""
    return f" · {sum(per_run)} interviewed in {len(per_run)} run{'s' if len(per_run) > 1 else ''}"


def _variant_runs(folder: Path) -> list[Path]:
    return sorted(d for d in folder.iterdir() if (d / "summary.json").is_file())


def _incomplete(data: dict) -> str:
    missing = data.get("missing")
    return f" · incomplete, {len(missing)} not run" if isinstance(missing, list) and missing else ""


def _comparison(folder: Path) -> dict:
    data = _read(folder / "comparison.json") or {}
    variants = data.get("variants")
    if isinstance(variants, list) and variants and isinstance(variants[0], dict):
        best = variants[0]
        about = f"{len(variants)} variants, best {best.get('label')}: support {_percent(best.get('support_mean'))}"
    else:
        about = "comparison.json is missing or damaged"
    return {"kind": "compare", "about": about + _incomplete(data)}


def _sweep(folder: Path) -> dict:
    data = _read(folder / "sweep.json") or {}
    points = data.get("points")
    if isinstance(points, list) and points:
        about = f"{data.get('param')} over {len(points)} value(s), best {data.get('best_value')}"
    else:
        about = "sweep.json is missing or damaged"
    return {"kind": "sweep", "about": about + _incomplete(data)}


def describe(folder: Path) -> dict | None:
    """What ``folder`` holds, or None when it is not something zerkalo wrote."""
    if (folder / "summary.json").is_file():
        return {**_run(folder), "scenario": _scenario_name([folder])}
    inside = _variant_runs(folder)
    if (folder / "sweep.md").is_file():
        entry = _sweep(folder)
    elif (folder / "comparison.md").is_file():
        entry = _comparison(folder)
    elif inside:  # stopped before there was anything to tabulate
        entry = {"kind": "unfinished", "about": f"only {', '.join(d.name for d in inside)} ran; see --resume"}
    else:
        return None
    entry["about"] += _asked_across(inside)
    entry["mock"] = any((_read(d / "summary.json") or {}).get("mock") is True for d in inside)
    entry["scenario"] = _scenario_name(inside)
    return entry


def matches_scenario(entry: dict, text: str) -> bool:
    """``runs --scenario``: part of the scenario name, any case; the folder name when the name is unknown."""
    name = entry.get("scenario")
    return text.casefold() in (name if isinstance(name, str) else entry["name"]).casefold()


def list_runs(base: str | Path) -> list[dict]:
    """Newest first. Run folders start with their date and time, so the name orders them."""
    out = []
    for folder in sorted((d for d in Path(base).iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True):
        try:
            entry = describe(folder)
        except OSError:  # a folder that cannot be listed must not hide the others
            continue
        if entry:
            out.append({"name": folder.name, **entry})
    return out


def format_runs(entries: list[dict]) -> str:
    # Labels and folder names come from files: one entry stays on one line.
    clean = lambda v: " ".join(str(v).split())
    width = max(len(clean(e["name"])) for e in entries)
    return "\n".join(f"{clean(e['name']):<{width}}  {e['kind']:<10}  {clean(e['about'])}"
                     f"{'  [mock]' if e['mock'] else ''}" for e in entries)
