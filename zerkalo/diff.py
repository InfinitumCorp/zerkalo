"""Two finished runs side by side: what changed, and for whom.

Typical use: test one message today, another tomorrow on the same people (``--public``), then ask
which of them each message won over. Reads saved runs only; no model calls.
"""

from __future__ import annotations

from pathlib import Path

from .report import md_cell, one_line
from .rundata import RunDataError, _is_number, check_summary, check_timeline, read_json
from .roster import load_roster
from .schemas import scrub
from .simulation import SUPPORT

# How many people each list names.
TOP = 5


def load_run(run_path: Path) -> dict:
    """What a diff needs from one run folder."""
    run_path = Path(run_path)
    summary_path = run_path / "summary.json"
    summary = scrub(read_json(summary_path, dict))
    check_summary(summary, str(summary_path))
    timeline_path = run_path / "timeline.json"
    timeline = scrub(read_json(timeline_path, list))
    check_timeline(timeline, str(timeline_path))
    return {"path": str(run_path), "summary": summary, "timeline": timeline, "agents": scrub(load_roster(run_path)),
            "agent_model": _agent_model(run_path)}


def _agent_model(run_path: Path) -> str | None:
    """The model the run's scenario named for its agents; None when scenario.json cannot say."""
    try:
        models = read_json(run_path / "scenario.json", dict).get("models")
    except (OSError, RunDataError):
        return None
    name = models.get("agent") if isinstance(models, dict) else None
    return scrub(name) if isinstance(name, str) else None


def _backend(summary: dict) -> str | None:
    """Who answered most of a run's model calls; None for runs saved before that was recorded."""
    counts = summary.get("answered_by")
    if not isinstance(counts, dict):
        return None
    counts = {k: v for k, v in counts.items() if _is_number(v) and v > 0}
    return max(counts, key=counts.get) if counts else None


def _model_warning(a: dict, b: dict) -> str | None:
    """Two models read the same message differently, so a change of model looks like a change of effect."""
    sa, sb = a["summary"], b["summary"]
    # Rule-only runs ask no model for decisions, and a mock run is already warned about.
    if any(s.get("llm_agents") == 0 or s.get("mock") is True for s in (sa, sb)):
        return None
    who = [_backend(sa), _backend(sb)]
    if all(who) and who[0] != who[1]:
        return (f"The runs were answered by different model backends (A: {one_line(who[0])}, "
                f"B: {one_line(who[1])}), so part of the difference may be the model, not the message.")
    # The scenario's model name is what ran only on Claude or the open-weights server; Google and
    # configured providers pick their own.
    if any(w not in (None, "claude", "open-weights") for w in who):
        return None
    x, y = a.get("agent_model"), b.get("agent_model")
    if x and y and x != y:
        return (f"The runs used different agent models (A: {one_line(x)}, B: {one_line(y)}), so part of the "
                "difference may be the model, not the message.")
    return None


def same_public(a: list[dict], b: list[dict]) -> bool:
    """The same people with the same starting views, so they can be compared one by one."""
    key = lambda x: (x["id"], x["name"], x["segment"], round(x["initial_stance"], 6))
    return len(a) == len(b) and all(key(x) == key(y) for x, y in zip(a, b))


def _metrics(run: dict) -> dict:
    s = run["summary"]
    spread = s.get("spread") if isinstance(s.get("spread"), dict) else {}
    ensemble = s.get("ensemble") if isinstance(s.get("ensemble"), dict) else {}
    out = {
        "support": s["final_support"],
        "support_delta": s["support_delta"],
        "oppose": s["final_oppose"],
        "exposure": s["exposure"],
        "polarization": s.get("final_polarization"),
        "sharers": spread.get("sharers"),
    }
    if ensemble:
        out["support_mean"] = ensemble.get("final_support_mean")
        out["seeds"] = ensemble.get("seeds")
    # The optional numbers are not covered by check_summary: a hand-edited NaN, Infinity or oversized
    # integer would crash the table, or make --json output that no JSON parser accepts.
    return {k: v if _is_number(v) else None for k, v in out.items()}


def _warnings(a: dict, b: dict, shared: bool) -> list[str]:
    sa, sb = a["summary"], b["summary"]
    out = []
    if " ".join(sa["proposition"].split()) != " ".join(sb["proposition"].split()):
        out.append("The two runs debated different propositions.")
    if not shared:
        out.append("The runs used different people, so part of the difference is the public, not the message. "
                   "Use --public to test both on the same one.")
    if sa["rounds"] != sb["rounds"]:
        out.append(f"The runs lasted different numbers of rounds ({sa['rounds']} and {sb['rounds']}).")
    if sa.get("run_seed") != sb.get("run_seed"):
        out.append("The runs used different random seeds, so small differences may be luck.")
    counts = [s["ensemble"].get("seeds") if isinstance(s.get("ensemble"), dict) else None for s in (sa, sb)]
    if all(_is_number(n) for n in counts) and counts[0] != counts[1]:
        out.append(f"The runs averaged different numbers of seeds ({counts[0]} and {counts[1]}), so the "
                   "\"mean of seeds\" row does not compare like with like.")
    if warning := _model_warning(a, b):
        out.append(warning)
    if (sa.get("mock") is True) != (sb.get("mock") is True):
        name = "A" if sa.get("mock") is True else "B"
        out.append(f"Run {name} was made with --mock and the other was not: its numbers are synthetic, "
                   "so the difference means nothing.")
    for name, s in (("A", sa), ("B", sb)):
        if isinstance(s.get("stopped_early"), dict):
            out.append(f"Run {name} was stopped early, so its numbers are not where it would have ended.")
        asked, failed = s.get("llm_decisions"), s.get("llm_failures")
        if isinstance(asked, int) and isinstance(failed, int) and asked and failed * 2 >= asked:
            out.append(f"Run {name} mostly reflects the rule model: {failed} of {asked} LLM decisions failed.")
    return out


def diff(a: dict, b: dict) -> dict:
    """``a`` and ``b`` from ``load_run``. Differences are B minus A."""
    ma, mb = _metrics(a), _metrics(b)
    shared = same_public(a["agents"], b["agents"])
    sa, sb = a["summary"]["segments"], b["summary"]["segments"]
    segments = []
    for name in dict.fromkeys([*sa, *sb]):
        shift = lambda segs: round(segs[name]["final"] - segs[name]["initial"], 4) if name in segs else None
        x, y = shift(sa), shift(sb)
        segments.append({"segment": name, "a": x, "b": y,
                         "difference": None if x is None or y is None else round(y - x, 4)})
    out = {
        "a": {"path": a["path"], "premise": a["summary"]["premise"], **ma},
        "b": {"path": b["path"], "premise": b["summary"]["premise"], **mb},
        "same_public": shared,
        "warnings": _warnings(a, b, shared),
        "segments": segments,
    }
    if shared:
        out["people"] = _people(a["agents"], b["agents"])
    return out


def _people(a: list[dict], b: list[dict]) -> dict:
    """Who supports the proposition after one run and not the other, widest gap first."""
    pairs = list(zip(a, b))

    def side(only_b: bool) -> dict:
        chosen = [(x, y) for x, y in pairs
                  if (y["stance"] > SUPPORT) is only_b and (x["stance"] > SUPPORT) is not only_b]
        chosen.sort(key=lambda p: (-abs(p[1]["stance"] - p[0]["stance"]), p[0]["id"]))
        return {"count": len(chosen),
                "top": [{"id": x["id"], "name": x["name"], "segment": x["segment"],
                         "a": round(x["stance"], 4), "b": round(y["stance"], 4)} for x, y in chosen[:TOP]]}

    return {"only_a": side(False), "only_b": side(True)}


def _premise_line(side: dict) -> str:
    pr = side["premise"]
    if not pr:
        return "baseline (no premise)"
    text = one_line(pr.get("text", ""))
    if len(text) > 90:
        text = text[:90] + "…"
    return f"{one_line(pr.get('label', '—'))}: {text}"


def format_diff(d: dict) -> str:
    """The diff as Markdown, readable in a terminal."""
    a, b = d["a"], d["b"]
    lines = [f"A  {a['path']}", f"   {_premise_line(a)}", f"B  {b['path']}", f"   {_premise_line(b)}", ""]
    for w in d["warnings"]:
        lines.append(f"warning: {w}")
    if d["warnings"]:
        lines.append("")
    lines += ["| | A | B | B − A |", "|---|---|---|---|"]
    rows = [("Support", "support"), ("Support, mean of seeds", "support_mean"), ("Support gained", "support_delta"),
            ("Oppose", "oppose"), ("Exposure", "exposure")]
    for title, key in rows:
        x, y = a.get(key), b.get(key)
        if not _is_number(x) or not _is_number(y):
            continue
        signed = key == "support_delta"
        show = (lambda v: f"{v:+.0%}") if signed else (lambda v: f"{v:.0%}")
        lines.append(f"| {title} | {show(x)} | {show(y)} | {(y - x) * 100:+.1f} points |")
    if _is_number(a["polarization"]) and _is_number(b["polarization"]):
        lines.append(f"| Polarization | {a['polarization']:.2f} | {b['polarization']:.2f} | "
                     f"{b['polarization'] - a['polarization']:+.2f} |")
    if _is_number(a["sharers"]) or _is_number(b["sharers"]):
        x, y = (side["sharers"] if _is_number(side["sharers"]) else 0 for side in (a, b))
        lines.append(f"| People who passed it on | {x:,} | {y:,} | {y - x:+,} |")

    lines += ["", "Change in each segment's mean stance (-1 against to +1 for):", "",
              "| Segment | A | B | B − A |", "|---|---|---|---|"]
    show = lambda v: "—" if v is None else f"{v:+.2f}"
    for s in d["segments"]:
        lines.append(f"| {md_cell(s['segment'])} | {show(s['a'])} | {show(s['b'])} | {show(s['difference'])} |")

    if people := d.get("people"):
        for key, title in (("only_b", "Support it after B but not after A"),
                           ("only_a", "Support it after A but not after B")):
            group = people[key]
            lines += ["", f"{title}: {group['count']:,}"]
            lines += [f"  #{p['id']} {one_line(p['name'])} ({one_line(p['segment'])})  "
                      f"A {p['a']:+.2f}, B {p['b']:+.2f}" for p in group["top"]]
    return "\n".join(lines) + "\n"
