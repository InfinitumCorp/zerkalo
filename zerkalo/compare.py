"""Design the outcome: A/B test premise variants against the same synthetic public.

Every variant runs in the same world, with the same agents, graph and random stream
(common random numbers), so differences in outcome come from the premise alone.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from .config import Scenario
from .llm import LLM
from .report import md_cell, one_line
from .rundata import write_text_atomic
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
    if "comparison.md" in {_folder_key(x) for x in labels}:
        # That variant's folder would take the name of the table compare writes after every (paid) run.
        raise ValueError("premise label 'comparison.md' is reserved for the comparison table; rename that variant")
    for label in labels:
        variant_dir(Path(out_dir), label)


async def compare(sc: Scenario, llm: LLM, out_dir: Path, include_baseline: bool = True, progress=None) -> list[RunResult]:
    check_labels(sc, out_dir, include_baseline)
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
        res.save(dest)
        results.append(res)
    write_text_atomic(out_dir / "comparison.md", table(sc, results))
    return results


def rank(sc: Scenario, results: list[RunResult]) -> list[RunResult]:
    sign = 1 if sc.goal == "increase" else -1
    return sorted(results, key=lambda r: sign * r.summary()["final_support"], reverse=True)


def table(sc: Scenario, results: list[RunResult]) -> str:
    rows = []
    for i, r in enumerate(rank(sc, results), 1):
        s = r.summary()
        label = r.premise.label if r.premise else "baseline"
        text = (r.premise.text[:70] + "…") if r.premise and len(r.premise.text) > 70 else (r.premise.text if r.premise else "—")
        rows.append(f"| {i} | {label} | {s['final_support']:.0%} | {s['support_delta']:+.0%} | {s['final_oppose']:.0%} "
                    f"| {s['exposure']:.0%} | {s['final_polarization']:.2f} | {md_cell(text)} |")
    return (f"# Zerkalo™ comparison — {one_line(sc.name)}\n\nGoal: **{sc.goal}** support for: {one_line(sc.proposition)}\n\n"
            "| Rank | Variant | Support | Δ | Oppose | Exposure | Polarization | Premise |\n|---|---|---|---|---|---|---|---|\n"
            + "\n".join(rows) + "\n")
