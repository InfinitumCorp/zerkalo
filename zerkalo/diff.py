"""Two finished runs side by side: what changed, and for whom.

Typical use: test one message today, another tomorrow on the same people (``--public``), then ask
which of them each message won over. Reads saved runs only; no model calls.
"""

from __future__ import annotations

from pathlib import Path

from .report import md_cell, one_line
from .rundata import RunDataError, check_summary, check_timeline, read_json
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
    counts = {k: v for k, v in counts.items() if _number(v) and v > 0}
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
    return out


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
        if not _number(x) or not _number(y):
            continue
        signed = key == "support_delta"
        show = (lambda v: f"{v:+.0%}") if signed else (lambda v: f"{v:.0%}")
        lines.append(f"| {title} | {show(x)} | {show(y)} | {(y - x) * 100:+.1f} points |")
    if _number(a["polarization"]) and _number(b["polarization"]):
        lines.append(f"| Polarization | {a['polarization']:.2f} | {b['polarization']:.2f} | "
                     f"{b['polarization'] - a['polarization']:+.2f} |")
    if _number(a["sharers"]) or _number(b["sharers"]):
        x, y = (side["sharers"] if _number(side["sharers"]) else 0 for side in (a, b))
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


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# --- Two comparisons (or two sweeps) side by side -------------------------------------------------

def load_table(folder: Path) -> dict:
    """What a diff needs from a compare or sweep folder: its comparison.json or sweep.json."""
    folder = Path(folder)
    kind = "comparison" if (folder / "comparison.json").is_file() else "sweep"
    path = folder / f"{kind}.json"
    data = scrub(read_json(path, dict))
    key = "variants" if kind == "comparison" else "points"
    rows = data.get(key)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise RunDataError(f"{path}: {key} must be a list of JSON objects")
    missing = data.get("missing", [])
    if not isinstance(missing, list):
        raise RunDataError(f"{path}: missing must be a list")
    name = "label" if kind == "comparison" else "value"
    entries = {}
    for r in rows:
        if name not in r or isinstance(r[name], (dict, list)):
            raise RunDataError(f"{path}: every entry of {key} needs a {name}")
        entries[_entry_key(r[name])] = r
    return {"path": str(folder), "kind": kind, "data": data, "entries": entries,
            "missing": [_entry_key(m) for m in missing if not isinstance(m, (dict, list))],
            "mock": _any_mock(folder), "agents": _first_roster(folder)}


def _first_roster(folder: Path) -> list[dict] | None:
    """The people of one variant run inside (all variants of a compare or sweep share them)."""
    try:
        subs = sorted(d for d in folder.iterdir() if (d / "summary.json").is_file())
    except OSError:
        return None
    for d in subs:
        try:
            return scrub(load_roster(d))
        except (OSError, RunDataError, KeyError, TypeError, ValueError):
            continue
    return None


def _entry_key(v) -> str:
    """Variants match by label, sweep points by value (0.3 and 0.30 are the same value)."""
    if _number(v):
        return format(float(v), "g")
    return one_line(str(v))


def _any_mock(folder: Path) -> bool:
    """Whether any variant run inside was made with --mock (comparison.json/sweep.json don't say)."""
    try:
        subs = [d for d in folder.iterdir() if d.is_dir()]
    except OSError:
        return False
    for d in subs:
        try:
            if read_json(d / "summary.json", dict).get("mock") is True:
                return True
        except (OSError, RunDataError):
            continue
    return False


def diff_tables(a: dict, b: dict) -> dict:
    """``a`` and ``b`` from ``load_table``, both comparisons or both sweeps of one setting.
    Each variant (or value) found in either, matched by name; differences are B minus A."""
    da, db = a["data"], b["data"]
    kind = a["kind"]
    warnings = []
    if " ".join(str(da.get("proposition", "")).split()) != " ".join(str(db.get("proposition", "")).split()):
        warnings.append("The two debated different propositions.")
    if da.get("seeds") != db.get("seeds"):
        warnings.append(f"They used different numbers of seeds ({da.get('seeds')} and {db.get('seeds')}).")
    if kind == "sweep" and da.get("premise") != db.get("premise"):
        warnings.append(f"They varied different premises ({one_line(str(da.get('premise')))} and "
                        f"{one_line(str(db.get('premise')))}).")
    if a.get("agents") and b.get("agents") and not same_public(a["agents"], b["agents"]):
        warnings.append("They used different people, so part of the difference is the public, not the messages. "
                        "Use --public to run both on the same one.")
    if a["mock"] != b["mock"]:
        warnings.append(f"{'A' if a['mock'] else 'B'} was made with --mock and the other was not: its numbers are "
                        "synthetic, so the difference means nothing.")
    for name, side in (("A", a), ("B", b)):
        if side["missing"]:
            warnings.append(f"{name} was stopped before it finished {', '.join(side['missing'])}.")

    rows = []
    for key in dict.fromkeys([*a["entries"], *b["entries"]]):
        x, y = a["entries"].get(key), b["entries"].get(key)
        sx = x.get("support_mean") if x else None
        sy = y.get("support_mean") if y else None
        sx, sy = (v if _number(v) else None for v in (sx, sy))
        row = {"name": key, "a": sx, "b": sy, "difference": None if sx is None or sy is None else round(sy - sx, 4)}
        if kind == "comparison":
            row["rank_a"] = x.get("rank") if x else None
            row["rank_b"] = y.get("rank") if y else None
            shifts = _segment_shift_diff(x, y)
            if shifts:
                row["segment_shifts"] = shifts
        rows.append(row)
    if kind == "comparison":
        best = (da.get("best"), db.get("best"))
    else:
        best = (da.get("best_value"), db.get("best_value"))
    out = {"kind": kind, "a": {"path": a["path"], "scenario": da.get("scenario"), "best": best[0]},
           "b": {"path": b["path"], "scenario": db.get("scenario"), "best": best[1]},
           "warnings": warnings, "rows": rows}
    if kind == "sweep":
        out["param"] = da.get("param")
        out["a"]["baseline"] = da.get("baseline_support_mean")
        out["b"]["baseline"] = db.get("baseline_support_mean")
    return out


def _shifts(entry: dict | None) -> dict:
    """A variant's per-segment stance shifts from comparison.json, numbers only."""
    raw = entry.get("segment_shifts") if entry else None
    if not isinstance(raw, dict):
        return {}
    return {one_line(str(k)): v for k, v in raw.items() if _number(v)}


def _segment_shift_diff(x: dict | None, y: dict | None) -> list[dict]:
    """Each segment's mean stance shift under one variant in A and in B (segments of either side)."""
    sx, sy = _shifts(x), _shifts(y)
    out = []
    for seg in dict.fromkeys([*sx, *sy]):
        va, vb = sx.get(seg), sy.get(seg)
        out.append({"segment": seg, "a": va, "b": vb,
                    "difference": None if va is None or vb is None else round(vb - va, 4)})
    return out


def _segment_section(rows: list[dict]) -> list[str]:
    """The "By segment" part of a comparison diff: shifts per variant and segment, A next to B."""
    shown = [r for r in rows if r.get("segment_shifts")]
    if not shown:
        return []
    num = lambda v: "—" if v is None else f"{v:+.2f}"
    lines = ["", "## By segment", "",
             "Change in mean stance (-1 against to +1 for) from the first round to the last, per variant.", "",
             "| Variant | Segment | A | B | B − A |", "|---|---|---|---|---|"]
    for r in shown:
        for s in r["segment_shifts"]:
            lines.append(f"| {md_cell(r['name'])} | {md_cell(s['segment'])} | {num(s['a'])} | {num(s['b'])} | "
                         f"{num(s['difference'])} |")
    return lines


def format_table_diff(d: dict) -> str:
    """Two comparisons or sweeps as Markdown, readable in a terminal."""
    a, b = d["a"], d["b"]
    sweep = d["kind"] == "sweep"
    what = f"{one_line(str(d.get('param')))} value" if sweep else "variant"
    lines = [f"A  {a['path']}", f"B  {b['path']}", ""]
    for w in d["warnings"]:
        lines.append(f"warning: {w}")
    if d["warnings"]:
        lines.append("")
    pct = lambda v: "—" if v is None else f"{v:.0%}"
    if sweep:
        lines += ["| Value | A | B | B − A |", "|---|---|---|---|"]
        x, y = (s["baseline"] if _number(s.get("baseline")) else None for s in (a, b))
        diff_cell = "—" if x is None or y is None else f"{(y - x) * 100:+.1f} points"
        lines.append(f"| baseline (no premise) | {pct(x)} | {pct(y)} | {diff_cell} |")
    else:
        lines += ["| Variant | A | B | B − A | Rank A | Rank B |", "|---|---|---|---|---|---|"]
    for r in d["rows"]:
        diff_cell = "—" if r["difference"] is None else f"{r['difference'] * 100:+.1f} points"
        cells = [md_cell(r["name"]), pct(r["a"]), pct(r["b"]), diff_cell]
        if not sweep:
            cells += [str(r["rank_a"]) if r["rank_a"] is not None else "—",
                      str(r["rank_b"]) if r["rank_b"] is not None else "—"]
        lines.append("| " + " | ".join(cells) + " |")
    show = lambda v: "—" if v is None else one_line(str(v))
    if a["best"] == b["best"]:
        lines += ["", f"Best {what} in both: {show(a['best'])}"]
    else:
        lines += ["", f"Best {what}: {show(a['best'])} in A, {show(b['best'])} in B"]
    if not sweep:
        lines += _segment_section(d["rows"])
    return "\n".join(lines) + "\n"
