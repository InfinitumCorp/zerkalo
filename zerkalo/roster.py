"""Who is worth interviewing: list the people of a finished run."""

from __future__ import annotations

from pathlib import Path

from .interview import read_log
from .rundata import AGENT_KEYS, RunDataError, _is_number, read_json, require_keys

# Largest first, for each way of looking for someone.
SORTS = {
    "moved": lambda a: abs(a["stance"] - a["initial_stance"]),
    "influence": lambda a: a["influence"],
    "support": lambda a: a["stance"],
    "oppose": lambda a: -a["stance"],
}


def load_roster(run_path: Path) -> list[dict]:
    path = Path(run_path) / "agents.json"
    agents = read_json(path, list)
    for i, a in enumerate(agents):
        where = f"{path} agent #{i}"
        require_keys(a, AGENT_KEYS, where)
        if type(a["id"]) is not int or not _is_number(a["stance"]) or not _is_number(a["initial_stance"]):
            raise RunDataError(f"{where}: id, stance and initial_stance must be numbers")
        if not _is_number(a.get("influence")):
            a["influence"] = 0.0
    return agents


def select(agents: list[dict], sort: str = "moved", segment: str | None = None, llm_only: bool = False,
           limit: int = 15) -> list[dict]:
    """The ``limit`` agents ranking highest by ``sort``, optionally within one segment (name or
    part of it, ignoring case). Ties keep id order."""
    if segment is not None:
        wanted = segment.casefold()
        names = sorted({str(a["segment"]) for a in agents})
        exact = [n for n in names if n.casefold() == wanted]
        matched = set(exact or (n for n in names if wanted in n.casefold()))
        if not matched:
            raise ValueError(f"no segment matching {segment!r} (have: {', '.join(names) or 'none'})")
        agents = [a for a in agents if str(a["segment"]) in matched]
    if llm_only:
        agents = [a for a in agents if a.get("is_llm")]
    return sorted(agents, key=lambda a: (-SORTS[sort](a), a["id"]))[:limit]


def interview_counts(run_path: Path, mock: bool | None = None) -> tuple[dict[int, int], list[int]]:
    """How many saved answers each agent has in the run's interviews.jsonl (no file: none), and the
    numbers of damaged lines. ``mock`` set: only answers of that kind count."""
    rows, skipped = read_log(run_path)
    counts: dict[int, int] = {}
    for e in rows:
        i, r = e.get("agent"), e.get("answer")
        if type(i) is not int or not (isinstance(r, str) and r.strip()):
            continue
        if mock is not None and bool(e.get("mock")) != mock:
            continue
        counts[i] = counts.get(i, 0) + 1
    return counts, skipped


def roster_rows(agents: list[dict], asked: dict[int, int]) -> list[dict]:
    """The listed agents as plain records, for ``agents --json``: one dict per person, in list order."""
    return [{"id": a["id"], "name": str(a["name"]), "segment": str(a["segment"]),
             "initial_stance": a["initial_stance"], "stance": a["stance"],
             "moved": round(a["stance"] - a["initial_stance"], 6), "influence": a["influence"],
             "persona": "llm" if a.get("is_llm") else "crowd", "asked": asked.get(a["id"], 0)}
            for a in agents]


def format_roster(agents: list[dict], asked: dict[int, int] | None = None) -> str:
    # Names come from a model: collapse newlines so one person stays on one line.
    clean = lambda v, width: " ".join(str(v).split())[:width]
    lines = [f"{'id':>6}  {'name':<24} {'segment':<28} {'stance':>14}  {'influence':>9}  persona"
             + ("  asked" if asked is not None else "")]
    for a in agents:
        lines.append((f"{a['id']:>6}  {clean(a['name'], 24):<24} {clean(a['segment'], 28):<28} "
                     f"{a['initial_stance']:+.2f} → {a['stance']:+.2f}  {a['influence']:>9.2f}  "
                     f"{'LLM' if a.get('is_llm') else 'crowd':<7}"
                     + (f"  {asked.get(a['id'], 0) or '-':>5}" if asked is not None else "")).rstrip())
    return "\n".join(lines)
