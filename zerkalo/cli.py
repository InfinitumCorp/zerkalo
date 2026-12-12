"""Command line: zerkalo run | compare | sweep | check | report | runs | diff | agents | interview | export | rank | init | settings"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from . import __version__
from .compare import check_labels, compare, plan, rank
from .config import MAX_ROUNDS, ScenarioError, load_scenario
from .diff import diff, diff_tables, format_diff, format_table_diff, load_run, load_table
from .ensemble import MAX_SEEDS, fallback_note, run_seeds, supports, total_decisions, total_failures
from .estimate import estimate
from .export import export_run, export_summary, summary_kind
from .feed_rank import load_drafts, score_candidates, top_terms
from .geo import announce, annotate_saved_run
from .history import describe, format_runs, list_runs, matches_scenario
from .interview import ask, earlier, load_agent, load_proposition, record
from .llm import MockLLM, ZerkaloLLMError, backend_order, make_llm
from .public import load_public
from .report import generate
from .resume import is_finished, load_finished
from .roster import SORTS, format_roster, interview_counts, load_roster, roster_rows, select
from .rundata import RunDataError, ensure_dir
from .settings import (
    GeoSettingsError,
    Settings,
    geo_routing_enabled,
    load_settings,
    save_settings,
    set_cli_geo_override,
    settings_path,
)
from .simulation import Simulation, chain_answers, chain_usage, run_dir
from .spread import format_spread
from .sweep import PARAMS, check_sweep, format_value, parse_values, resolve_audiences, sweep
from .sweep import plan as plan_sweep

BANNER = "ZERKALO™ — reflexive simulation engine"
MAX_PANEL = 20

SCENARIO_TEMPLATE = """# Zerkalo scenario
name: {name}
proposition: "Residents support <the thing being decided>"   # +1 = support
goal: increase            # or: decrease
context: |
  One paragraph of background the public already knows.
seed_files:
  - seed/brief.md         # news, research, transcripts: anything that shapes the world
language: Russian
n_agents: 300             # whole public
n_llm_agents: 24          # how many of them reason with Claude each round
rounds: 10
active_fraction: 0.35
random_seed: 7
# geo_routing: false   # cyber geo-routing annotations; leave unset to keep the default off
premise:
  label: A
  source: "Owned outlet"
  text: "The message under test."
  stance: 0.8             # direction it pushes
  reach: 0.15             # share of the public the source reaches directly
  inject_round: 2
variants: []              # more premises for `zerkalo compare`
models:
  agent: claude-opus-5-5
  analyst: claude-opus-5-5
  agent_effort: low
  analyst_effort: high
  concurrency: 8
"""


def _bar(v: float, w: int = 24) -> str:
    k = int(round(v * w))
    return "█" * k + "·" * (w - k)


def _positive_int(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if v < 1:
        raise argparse.ArgumentTypeError("must be a positive integer (>= 1)")
    return v


def _rounds(text: str) -> int:
    v = _positive_int(text)
    if v > MAX_ROUNDS:
        raise argparse.ArgumentTypeError(f"at most {MAX_ROUNDS} rounds")
    return v


def _seeds(text: str) -> int:
    v = _positive_int(text)
    if v > MAX_SEEDS:
        raise argparse.ArgumentTypeError(f"at most {MAX_SEEDS} seeds")
    return v


def _agent_ids(text: str) -> list[int]:
    """``3`` or ``3,7,12`` (a panel); repeats are asked once."""
    try:
        ids = list(dict.fromkeys(int(x) for x in text.split(",") if x.strip()))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an agent id, or a list like 3,7,12") from None
    if not ids:
        raise argparse.ArgumentTypeError("needs an agent id")
    if len(ids) > MAX_PANEL:  # every question is one model call per person
        raise argparse.ArgumentTypeError(f"at most {MAX_PANEL} agents at once")
    return ids


def _add_seeds_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", type=_seeds, default=1,
                        help="replay on N random seeds (same world and public) and report the spread; "
                             "agent LLM calls grow N-fold")


def _progress(snap: dict) -> None:
    print(f"  round {snap['round']:>2}  support {_bar(snap['support'])} {snap['support']:>5.0%}  "
          f"oppose {snap['oppose']:>5.0%}  exposed {snap['exposed']:>5.0%}", flush=True)


def _add_geo_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--geo-routing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="annotate with cyber geo-routing for this run (IP country and domain category). Default off.",
    )


def _warn_late_premises(sc) -> None:
    """A premise injected after the last round never reaches the public; say so instead of a silent no-op."""
    for p in sc.all_premises():
        if p.inject_round > sc.rounds:
            print(f"warning: premise {p.label!r} is injected in round {p.inject_round} but the run has only "
                  f"{sc.rounds} rounds; it will have no effect", file=sys.stderr)


def _check_out(base: str) -> None:
    """Fail before the (paid) simulation, not after it, when --out can't hold the results:
    a file in the way or a read-only folder raises OSError, reported by main()."""
    import tempfile

    ensure_dir(Path(base))
    with tempfile.TemporaryFile(dir=base):
        pass


def _add_budget_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-calls", type=_positive_int, metavar="N",
                        help="don't start if this is expected to make more than N model calls (see `zerkalo check`)")


def _over_budget(a, expected: int) -> bool:
    """True, with the reason printed, when --max-calls rules the command out. Called before any model call."""
    if a.max_calls is None or expected <= a.max_calls:
        return False
    print(f"not started: this is expected to make about {expected:,} model calls, over --max-calls {a.max_calls:,}. "
          "Nothing was spent. Lower n_llm_agents, rounds or --seeds, or raise the limit.", file=sys.stderr)
    return True


def _usage_line(llm) -> str:
    """What the command really cost, counted by the backends that answered."""
    u = chain_usage(llm)
    tokens = ""
    if u.get("input_tokens") or u.get("output_tokens"):
        tokens = f" ({u.get('input_tokens', 0):,} input and {u.get('output_tokens', 0):,} output tokens)"
    calls = u.get("calls", 0)
    line = f"Used {calls:,} model call{'' if calls == 1 else 's'}{tokens}"
    answers = chain_answers(llm)
    if set(answers) - {"claude", "mock"}:  # something other than the scenario's Claude models answered
        line += ", answered by " + ", ".join(f"{name} ({n:,})" for name, n in answers.items())
    return line


def _add_public_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--public", metavar="RUN_DIR",
                        help="reuse the world and people of a finished run (no setup calls; the scenario's "
                             "n_agents, n_llm_agents and segments are not used)")


def _add_public_or_resume_flags(parser: argparse.ArgumentParser, table: str) -> None:
    either = parser.add_mutually_exclusive_group()
    _add_public_flag(either)
    either.add_argument("--resume", metavar="FOLDER",
                        help=f"finish a stopped one: keep the runs already in FOLDER, run the rest, rewrite {table}")


def _resume(a, sc, planned, table: str, other: str):
    """(folder, finished runs, their public) for --resume, checked before anything is spent."""
    path = Path(a.resume)
    if not a.resume.strip() or not path.is_dir():
        raise RunDataError(f"--resume needs a folder, got: {a.resume!r}")
    if a.out != "runs":
        raise RunDataError("--resume writes into the folder it resumes; drop --out")
    if (path / other).is_file() and not (path / table).is_file():
        raise RunDataError(f"--resume: {path} holds {other}, not {table}; use the command that made it")
    done, public = load_finished(sc, path, planned, a.seeds)
    left = [label for label, _ in planned if label not in done]
    short = [label for label, res in done.items() if len(supports(res)) < a.seeds]
    kept = [label for label in done if label not in short]
    todo = [f"running {len(left)} more"] if left else []
    if short:
        todo.append(f"adding seeds to {len(short)} ({', '.join(short)})")
    names = f" ({', '.join(kept)})" if kept else ""
    print(f"· resuming {path}: keeping {len(kept)} finished run(s){names}, {', '.join(todo) or 'nothing left to run'}")
    return path, done, public


def _check_same_kind(llm, done, folder: Path) -> None:
    """A resumed table must not rank synthetic runs against real ones. Called before any model call."""
    mock = isinstance(llm, MockLLM)
    if mixed := [label for label, res in done.items() if res.mock != mock]:
        how, fix = ("without --mock", "drop --mock") if mock else ("with --mock (synthetic numbers)", "add --mock")
        raise RunDataError(f"cannot resume: {', '.join(mixed)} in {folder} ran {how}, and real and synthetic runs "
                           f"can't share a table; {fix}, or start a new folder")


def _public(a, sc):
    """The public named by --public, loaded and checked before anything is spent or written; else None."""
    if a.public is None:
        return None
    path = Path(a.public)
    if not a.public.strip() or not path.is_dir():
        raise RunDataError(f"--public needs a run folder, got: {a.public!r}")
    try:
        public = load_public(path)
    except FileNotFoundError as e:
        _compare_hint(path)
        raise RunDataError(f"--public: not found: {e.filename or path}") from e
    public.check(sc)
    if public.mock and getattr(a, "mock", None) is False:  # `check` has no --mock and spends nothing
        raise RunDataError(f"--public: {path} was made with --mock, so its people are placeholders; "
                           "add --mock, or reuse a real run")
    if " ".join(public.proposition.split()) != " ".join(sc.proposition.split()):
        print(f"warning: the reused public took its stances on a different proposition: {public.proposition!r}",
              file=sys.stderr)
    return public


def _populated(public) -> str:
    n, llm = len(public.agents), sum(x.is_llm for x in public.agents)
    return f"· reusing a public of {n} agents ({llm} LLM-driven)"


async def cmd_run(a) -> int:
    sc = load_scenario(a.scenario)
    if a.rounds:
        sc.rounds = a.rounds
    _warn_late_premises(sc)
    if not sc.premise and sc.variants:  # `run` simulates only `premise`; it would quietly run a no-premise baseline
        print("warning: this scenario has variants but no premise; `zerkalo run` simulates the baseline "
              "without any premise. Use `zerkalo compare` to test the variants.", file=sys.stderr)
    geo_routing_enabled(sc)
    public = _public(a, sc)
    if _over_budget(a, estimate(sc, public).run(a.seeds)):
        return 2
    _check_out(a.out)
    llm = make_llm(sc.models, a.mock, sc.random_seed)
    print(f"{BANNER}\n{'[MOCK MODE — synthetic numbers] ' if a.mock else ''}Scenario: {sc.name}")
    sim = Simulation(sc, llm)
    print(_populated(public) if public else "· mirroring the world …", flush=True)
    await sim.prepare(public)
    if not public:
        print(f"· populated {len(sim.agents)} agents ({sum(x.is_llm for x in sim.agents)} LLM-driven), "
              f"{sim.graph.number_of_edges()} follow ties")
    print("· rehearsing:")

    def keep_finished_seeds(partial) -> None:
        saved = partial.save(run_dir(a.out, sc))
        print(f"stopped early; the run is saved with the {len(supports(partial))} of {a.seeds} seeds that "
              f"finished: {saved}\nWrite its forecast with: zerkalo report {saved}", file=sys.stderr)

    def keep_finished_rounds(partial) -> None:
        saved = partial.save(run_dir(a.out, sc))
        done = len(partial.timeline) - 1
        unseen = ""
        if partial.premise and partial.premise.inject_round > done:
            unseen = f" The premise (round {partial.premise.inject_round}) had not been released yet."
        print(f"stopped early; the {done} of {partial.planned_rounds} rounds that finished are saved: {saved}"
              f"{unseen}\nWrite their forecast with: zerkalo report {saved}", file=sys.stderr)

    res = await run_seeds(sim, a.seeds, progress=_progress,
                          on_seed=lambda seed: print(f"· replaying on seed {seed} …", flush=True),
                          on_stop=keep_finished_seeds, on_stop_early=keep_finished_rounds)
    out = res.save(run_dir(a.out, sc))
    announce(out, sc)
    print("· reading the forecast …", flush=True)
    try:
        fc = await generate(out, llm)
    except ZerkaloLLMError as e:
        # The simulation itself is saved; only the analyst's write-up failed. Say how to retry it.
        print(f"LLM error while writing the forecast: {e}\nThe run is saved in {out}; "
              f"retry the report with: zerkalo report {out}", file=sys.stderr)
        return 1
    s = res.summary()
    print(f"\n{fc.headline}\nSupport {s['baseline_support']:.0%} → {s['final_support']:.0%} "
          f"({s['support_delta']:+.0%}) · confidence {fc.confidence}")
    if res.replicates:
        en = s["ensemble"]
        print(f"Across {en['seeds']} seeds: support {en['final_support_mean']:.0%} on average, "
              f"range {en['final_support_min']:.0%}–{en['final_support_max']:.0%}, "
              f"standard deviation {en['final_support_stdev'] * 100:.1f} points")
    if res.spread:
        print(format_spread(res.spread))
    print(f"Report: {out / 'report.html'}")
    print(_usage_line(llm))
    if note := fallback_note(total_failures(res), total_decisions(res), res.last_error):
        print(note, file=sys.stderr)
    return 0


async def cmd_compare(a) -> int:
    sc = load_scenario(a.scenario)
    if a.rounds:
        sc.rounds = a.rounds
    if not sc.all_premises():
        print("scenario has no premise or variants to compare", file=sys.stderr)
        return 2
    try:
        check_labels(sc, Path(a.out))
    except ValueError as e:
        print(f"scenario error: {e}", file=sys.stderr)
        return 2
    _warn_late_premises(sc)
    geo_routing_enabled(sc)
    print(f"{BANNER}\n{'[MOCK MODE — synthetic numbers] ' if a.mock else ''}Comparing {len(sc.all_premises())} premise(s) + baseline")
    done = {}
    unchanged: set[str] = set()  # resumed runs that get no new seeds, so a report of theirs still holds
    if a.resume is not None:
        out, done, public = _resume(a, sc, plan(sc), "comparison.md", "sweep.md")
        unchanged = {label for label, res in done.items() if len(supports(res)) >= a.seeds}
        labels = [label for label, _ in plan(sc)]
        reports = sum(a.report and not (label in unchanged and (out / label / "forecast.json").is_file())
                      for label in labels)
        seeds_done = {label: len(supports(res)) for label, res in done.items()}
        if _over_budget(a, estimate(sc, public).remaining(labels, seeds_done, a.seeds, reports)):
            return 2
        llm = make_llm(sc.models, a.mock, sc.random_seed)
        _check_same_kind(llm, done, out)
    else:
        public = _public(a, sc)
        if _over_budget(a, estimate(sc, public).compare(len(sc.all_premises()), a.seeds, reports=a.report)):
            return 2
        _check_out(a.out)
        llm = make_llm(sc.models, a.mock, sc.random_seed)
        out = run_dir(a.out, sc, "compare")
        if public:
            print(_populated(public))
    try:
        results = await compare(sc, llm, out, progress=lambda l: print(f"· running {l} …", flush=True), seeds=a.seeds,
                                public=public, done=done)
    except BaseException:
        _after_stop(out, "comparison.md", "comparison")
        raise
    best = rank(sc, results)[0]
    print((out / "comparison.md").read_text(encoding="utf-8"))
    failed: list[Path] = []
    if a.report:
        for r in results:
            run_path = out / (r.premise.label if r.premise else "baseline")
            kept = (r.premise.label if r.premise else "baseline") in unchanged
            if kept and (run_path / "forecast.json").is_file():
                continue  # its report was already paid for
            try:
                await generate(run_path, llm)
            except ZerkaloLLMError as e:  # keep writing the other variants' reports
                print(f"LLM error while writing the report for {run_path.name}: {e}", file=sys.stderr)
                failed.append(run_path)
    announce(out, sc)
    print(f"Best: {best.premise.label if best.premise else 'baseline'}  ·  {out}")
    print(_usage_line(llm))
    for r in results:  # like `run`: a variant whose agents fell back to the rule model is less comparable
        if note := fallback_note(total_failures(r), total_decisions(r), r.last_error):
            kind, _, text = note.partition(": ")
            print(f"{kind}: {r.premise.label if r.premise else 'baseline'}: {text}", file=sys.stderr)
    if failed:
        print("retry the missing report(s) with: " + "; ".join(f"zerkalo report {p}" for p in failed), file=sys.stderr)
        return 1
    return 0


def _segment_names(a, sc) -> list[str]:
    """The segments of the public a sweep will run on: a reused or resumed one has its own."""
    source = a.public
    if a.resume is not None and (Path(a.resume) / "baseline" / "agents.json").is_file():
        source = str(Path(a.resume) / "baseline")
    if source is not None and Path(source).is_dir():
        try:
            return list(dict.fromkeys(x.segment for x in load_public(source).agents))
        except FileNotFoundError:
            pass  # --public / --resume say what is wrong with the folder
    return [s.name for s in sc.segments]


async def cmd_sweep(a) -> int:
    sc = load_scenario(a.scenario)
    if a.rounds:
        sc.rounds = a.rounds
    try:
        values = parse_values(a.param, a.values)
        if a.param == "audience":
            values = resolve_audiences(values, _segment_names(a, sc))
        premise = check_sweep(sc, a.param, values, a.premise, a.seeds)
    except ValueError as e:
        print(f"sweep error: {e}", file=sys.stderr)
        return 2
    geo_routing_enabled(sc)
    print(f"{BANNER}\n{'[MOCK MODE — synthetic numbers] ' if a.mock else ''}Sweeping {a.param} of premise "
          f"{premise.label!r} over {len(values)} value(s) + baseline")
    done = {}
    if a.resume is not None:
        planned = plan_sweep(sc, a.param, values, a.premise)
        out, done, public = _resume(a, sc, planned, "sweep.md", "comparison.md")
        seeds_done = {label: len(supports(res)) for label, res in done.items()}
        if _over_budget(a, estimate(sc, public).remaining([label for label, _ in planned], seeds_done, a.seeds)):
            return 2
        llm = make_llm(sc.models, a.mock, sc.random_seed)
        _check_same_kind(llm, done, out)
    else:
        public = _public(a, sc)
        if _over_budget(a, estimate(sc, public).sweep(len(values), a.seeds)):
            return 2
        _check_out(a.out)
        llm = make_llm(sc.models, a.mock, sc.random_seed)
        out = run_dir(a.out, sc, "sweep")
        if public:
            print(_populated(public))
    try:
        result = await sweep(sc, llm, out, a.param, values, label=a.premise, seeds=a.seeds, public=public, done=done,
                             progress=lambda l: print(f"· running {l} …", flush=True))
    except BaseException:
        _after_stop(out, "sweep.md", "sweep")
        raise
    print((out / "sweep.md").read_text(encoding="utf-8"))
    announce(out, sc)
    print(f"Best {a.param}: {format_value(result['best_value'])}  ·  {out}")
    print(_usage_line(llm))
    points = result["points"]
    if note := fallback_note(sum(p["llm_failures"] for p in points), sum(p["llm_decisions"] for p in points)):
        print(note, file=sys.stderr)
    return 0


def _after_stop(out: Path, table: str, kind: str) -> None:
    """A compare or sweep was stopped: say where its partial results are, or tidy the empty folder."""
    resume = f"Finish it later with the same command plus --resume {out} (drop --out/--public)"
    if (out / table).is_file():
        print(f"stopped early; the finished runs are summarised in {out / table} (a partial {kind}). {resume}",
              file=sys.stderr)
    elif is_finished(out / "baseline"):  # a sweep has nothing to chart with only its baseline, but it is paid for
        print(f"stopped early; the baseline run is saved. {resume}", file=sys.stderr)
    else:
        _discard_if_empty(out)


def _discard_if_empty(out: Path) -> None:
    """run_dir claimed the folder up front; leave no empty one behind when nothing was saved."""
    try:
        out.rmdir()
    except OSError:
        pass


def _run_dir_problem(path: Path) -> bool:
    """Name a run folder that is missing or is a file (same message on every OS: POSIX reads
    `file/summary.json` as "Not a directory", Windows as "not found: file/summary.json")."""
    if not path.exists():
        print(f"run folder not found: {path}", file=sys.stderr)
        return True
    if not path.is_dir():
        print(f"not a run folder (it is a file): {path}", file=sys.stderr)
        return True
    return False


def _not_found(path: Path, e: FileNotFoundError) -> None:
    """Name the run file missing from an existing folder."""
    print(f"not found: {e.filename or path}", file=sys.stderr)
    _compare_hint(path)


def _compare_hint(path: Path) -> None:
    """`report`/`interview` take one run folder; a compare or sweep folder holds one per variant."""
    kind = "compare" if (path / "comparison.md").is_file() else "sweep" if (path / "sweep.md").is_file() else None
    if kind:
        subs = sorted(d.name for d in path.iterdir() if (d / "summary.json").is_file())
        print(f"hint: {path} is a {kind} folder; pass one of its variant runs: {', '.join(subs) or '(none)'}",
              file=sys.stderr)
    elif path.is_dir():
        # The --out folder itself (e.g. `runs`): point at its newest run.
        runs = sorted(d.name for d in path.iterdir() if (d / "summary.json").is_file())
        if runs:
            print(f"hint: {path} holds {len(runs)} run folder(s); pass one, e.g. {path / runs[-1]}", file=sys.stderr)


def _saved_models(run_path: Path):
    """The models a run was made with (its scenario.json), so a later report or interview
    talks to the same models; the defaults when that record is missing or damaged."""
    from pydantic import ValidationError

    from .config import Models
    try:
        data = json.loads((run_path / "scenario.json").read_text(encoding="utf-8-sig"))
        return Models(**data["models"])
    except (OSError, ValueError, KeyError, TypeError, ValidationError, RecursionError):
        return Models()


def _is_mock_run(run_path: Path) -> bool:
    try:
        return json.loads((run_path / "summary.json").read_text(encoding="utf-8-sig"))["mock"] is True
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return False


def _stopped_early(run_path: Path) -> int | None:
    """The rounds a stopped run was meant to last; None for a complete (or unreadable) one."""
    try:
        s = json.loads((run_path / "summary.json").read_text(encoding="utf-8-sig"))
        return int(s["stopped_early"]["planned_rounds"])
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return None


def _saved_scenario_name(run_path: Path) -> str | None:
    try:
        name = json.loads((run_path / "scenario.json").read_text(encoding="utf-8-sig"))["name"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    return name if isinstance(name, str) else None


async def cmd_report(a) -> int:
    path = Path(a.run)
    if _run_dir_problem(path):
        return 2
    sc = load_scenario(a.scenario) if a.scenario else None
    saved = _saved_scenario_name(path)
    if sc and saved is not None and saved != sc.name:
        # --scenario only adds models/geo context, but a wrong file mislabels the report.
        print(f"warning: --scenario is '{sc.name}' but this run was made from '{saved}'", file=sys.stderr)
    geo_routing_enabled(sc)
    if not a.mock and _is_mock_run(path):
        print("warning: this run was made with --mock; its numbers are synthetic, and so is any forecast of them",
              file=sys.stderr)
    if planned := _stopped_early(path):
        print(f"note: this run was stopped before its {planned} rounds were done; the forecast covers the "
              "rounds it finished", file=sys.stderr)
    llm = make_llm(sc.models if sc else _saved_models(path), a.mock)
    try:
        fc = await generate(path, llm)
    except FileNotFoundError as e:
        _not_found(path, e)
        return 2
    annotate_saved_run(path, sc)
    announce(path, sc)
    print(f"{fc.headline}\n{path / 'report.html'}")
    return 0


async def cmd_interview(a) -> int:
    path = Path(a.run)
    if a.ask is not None and not a.ask.strip():
        # A script passing an empty variable would otherwise "succeed" with no answer at all.
        print("--ask needs a question (omit --ask for an interactive interview)", file=sys.stderr)
        return 2
    if _run_dir_problem(path):
        return 2
    llm = make_llm(_saved_models(path), a.mock)
    try:
        people = {i: load_agent(path, i) for i in a.agent}
        # Checked before the prompt opens: a damaged scenario.json would otherwise end the
        # session only after the first question was typed.
        proposition = load_proposition(path)
    except FileNotFoundError as e:
        # Name the missing file: a folder that exists but is not a run read as "not found: <folder>".
        _not_found(path, e)
        return 2
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 2
    panel = len(people) > 1
    described = [f"{x['name']} ({x['segment']}, stance {x['stance']:+.2f})" for x in people.values()]
    if panel:
        print("Interviewing a panel; everyone answers each question. Empty line to quit.")
        print("\n".join(f"  #{i} {text}" for i, text in zip(people, described)))
    else:
        print(f"Interviewing {described[0]}. Empty line to quit.")
    # Each person has their own conversation: nobody hears what the others answered.
    histories: dict[int, list[dict]] = {i: [] for i in people}
    if a.resume_talk:
        histories, damaged = earlier(path, list(people), a.mock)
        if damaged:
            print(f"note: left out {len(damaged)} damaged line(s) of interviews.jsonl", file=sys.stderr)
        for i, x in people.items():
            n = len(histories[i]) // 2
            who = f"{x['name']} (#{i})" if panel else x["name"]
            print(f"continuing with {who}: {n} earlier answer{'' if n == 1 else 's'}" if n else
                  f"no earlier {'mock ' if a.mock else ''}answers from {who} to continue; starting afresh",
                  file=sys.stderr)
    one_shot = a.ask is not None  # `--ask ""` must not fall into the interactive prompt
    questions = [a.ask.strip()] if one_shot else None
    session = datetime.now().isoformat(timespec="seconds")
    saved_to: Path | None = None
    save_failed = False

    def keep(q: str, replies: list) -> None:
        """Write this question's answers to the run's interviews.jsonl (unless --no-save)."""
        nonlocal saved_to, save_failed
        if a.no_save or save_failed:
            return
        at = datetime.now().isoformat(timespec="seconds")
        entries = [{"at": at, "session": session, "agent": i, "name": x["name"], "segment": x["segment"],
                    "stance": round(x["stance"], 4), "question": q, "answer": r, **({"mock": True} if a.mock else {})}
                   for (i, x), r in zip(people.items(), replies) if not isinstance(r, ZerkaloLLMError)]
        try:
            if entries:
                saved_to = record(path, entries)
        except OSError as e:
            # A read-only run folder must not end the interview: the answers are on screen.
            save_failed = True
            print(f"warning: could not save the answers to {path}: {e.strerror or e}", file=sys.stderr)

    async def answer(i: int, q: str) -> str | ZerkaloLLMError:
        history = histories[i]
        history.append({"role": "user", "content": q})
        try:
            reply = await ask(path, i, history, llm, people[i], proposition)
        except ZerkaloLLMError as e:
            history.pop()  # unanswered: don't leave a dangling user turn in the conversation
            return e
        history.append({"role": "assistant", "content": reply})
        return reply

    while True:
        try:
            q = questions.pop(0) if questions else (None if one_shot else input("you › ").strip())
        except EOFError:  # piped stdin (scripts): stop the interview cleanly
            break
        if not q:
            break
        replies = await asyncio.gather(*(answer(i, q) for i in people))
        keep(q, replies)
        errors = [r for r in replies if isinstance(r, ZerkaloLLMError)]
        for (i, agent), reply in zip(people.items(), replies):
            name = f"{agent['name']} (#{i})" if panel else agent['name'].split()[0].lower()
            if not isinstance(reply, ZerkaloLLMError):
                print(f"{name} › {reply}\n")
            elif panel:
                print(f"{name}: no answer\n")
        if errors:
            if one_shot:
                raise errors[0]
            # One rate limit or network blip must not end an interactive interview.
            print(f"LLM error: {errors[0]}\n(ask again, or an empty line to quit)", file=sys.stderr)
        if one_shot:
            break
    if saved_to:
        print(f"answers saved to {saved_to}", file=sys.stderr)
    return 0


def cmd_settings(a) -> int:
    path = settings_path()
    try:
        current = load_settings(strict=True)
    except GeoSettingsError as e:
        if a.geo_routing is None:
            raise
        # Choosing a value is how a person repairs an unreadable file (it holds only this switch).
        print(f"warning: {e}; replacing it", file=sys.stderr)
        current = Settings()
    if a.geo_routing is not None:
        current.geo_routing = a.geo_routing
        path = save_settings(current)
    print(f"cyber geo-routing: {'on' if current.geo_routing else 'off'}")
    env = os.environ.get("INFINITUM_GEO_ENABLED")
    if env is not None and env.strip() != "":
        print(f"INFINITUM_GEO_ENABLED: {env.strip()}")
    print(f"file: {path}")
    return 0


def cmd_runs(a) -> int:
    path = Path(a.folder)
    if not a.folder.strip() or not path.is_dir():
        print(f"no runs folder at {a.folder!r} (run something first, or name the folder you gave --out)",
              file=sys.stderr)
        return 2
    entries = list_runs(path)
    if a.scenario is not None:
        if not a.scenario.strip():
            print("--scenario needs part of a scenario name", file=sys.stderr)
            return 2
        entries = [e for e in entries if matches_scenario(e, a.scenario.strip())]
    if a.json:
        print(json.dumps(entries[:a.limit], ensure_ascii=False, indent=2))
        return 0
    if not entries:
        print(f"no runs of a scenario matching {a.scenario.strip()!r} in {path}" if a.scenario is not None
              else f"no runs in {path}")
        try:
            itself = describe(path) if a.scenario is None else None
        except OSError:
            itself = None
        if itself and itself["kind"] == "run":  # the run folder itself, not the folder that holds runs
            print(f"hint: {path} is a run; list the folder that holds it: zerkalo runs {path.resolve().parent}",
                  file=sys.stderr)
        return 0
    print(format_runs(entries[:a.limit]))
    if len(entries) > a.limit:
        print(f"\n{a.limit} of {len(entries)} shown; --limit N shows more")
    return 0


def cmd_agents(a) -> int:
    path = Path(a.run)
    if _run_dir_problem(path):
        return 2
    try:
        everyone = load_roster(path)
    except FileNotFoundError as e:
        _not_found(path, e)
        return 2
    asked, damaged = interview_counts(path)
    known = {x["id"] for x in everyone}
    asked = {i: n for i, n in asked.items() if i in known}
    if damaged:
        print(f"note: left out {len(damaged)} damaged line(s) of interviews.jsonl", file=sys.stderr)
    try:
        # Segment names are matched against everyone, so --new on a fully interviewed segment is
        # "nobody left", not "no such segment".
        chosen = select(everyone, a.sort, a.segment, a.llm_only, len(everyone))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if a.new:
        chosen = [x for x in chosen if not asked.get(x["id"])]
    chosen = chosen[:a.limit]
    if a.json:  # always a list (empty when nobody matches), so a script need not parse prose
        print(json.dumps(roster_rows(chosen, asked), ensure_ascii=False, indent=2))
        return 0
    if not chosen:
        print("no agents match" + (" who have not been interviewed yet" if a.new and asked else ""))
        return 0
    # The column only appears once someone has been interviewed: a fresh run's list stays as it was.
    print(format_roster(chosen, asked if asked else None))
    first = chosen[0]["id"]
    again = " --continue" if asked.get(first) else ""
    print(f"\n{len(chosen)} of {len(everyone)} agents. Interview one: zerkalo interview {path} --agent {first}{again}")
    if asked and not a.new:
        print(f"{len(asked)} already interviewed (asked: saved answers); --new lists only the others")
    return 0


def cmd_diff(a) -> int:
    paths = (Path(a.run_a), Path(a.run_b))
    for path in paths:
        if _run_dir_problem(path):
            return 2
    try:
        same = paths[0].samefile(paths[1])
    except OSError:
        same = False
    if same:  # a mistyped second path; the all-zero table would read as "no difference"
        print(f"warning: A and B are the same folder ({paths[0]}), so every difference is zero", file=sys.stderr)
    kinds = [None if (p / "summary.json").is_file() else summary_kind(p) for p in paths]
    if any(kinds):
        return _diff_tables(paths, kinds, a.json)
    runs = []
    for path in paths:
        try:
            runs.append(load_run(path))
        except FileNotFoundError as e:
            _not_found(path, e)
            return 2
    result = diff(*runs)
    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_diff(result), end="")
    return 0


def _diff_tables(paths, kinds, as_json: bool) -> int:
    """Two compare folders (or two sweep folders): each variant's support side by side."""
    if kinds[0] != kinds[1]:
        name = lambda k: {"comparison": "a compare folder", "sweep": "a sweep folder"}.get(k, "a single run")
        print(f"cannot diff {name(kinds[0])} with {name(kinds[1])}: pass two runs, two compare folders "
              "or two sweep folders", file=sys.stderr)
        if None in kinds:
            _compare_hint(paths[0] if kinds[0] else paths[1])
        return 2
    try:
        tables = [load_table(p) for p in paths]
    except (OSError, RunDataError) as e:
        print(f"zerkalo: {e}", file=sys.stderr)
        return 2
    if kinds[0] == "sweep" and tables[0]["data"].get("param") != tables[1]["data"].get("param"):
        print(f"cannot diff sweeps of different settings ({tables[0]['data'].get('param')} and "
              f"{tables[1]['data'].get('param')})", file=sys.stderr)
        return 2
    result = diff_tables(*tables)
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_table_diff(result), end="")
    return 0


def cmd_export(a) -> int:
    path = Path(a.run)
    if _run_dir_problem(path):
        return 2
    if a.out is not None and not a.out.strip():  # a blank argument from a script is a mistake
        print("--out needs a folder name", file=sys.stderr)
        return 2
    if not (path / "summary.json").is_file() and summary_kind(path):
        # A compare or sweep folder: its table, one row per variant (each variant run exports on its own).
        print(export_summary(path, a.out))
        return 0
    skipped: list[int] = []
    try:
        written = export_run(path, a.out, skipped)
    except FileNotFoundError as e:
        _not_found(path, e)
        return 2
    for f in written:
        print(f)
    if skipped:
        print(f"note: left out {len(skipped)} damaged line(s) of interviews.jsonl (line {', '.join(map(str, skipped[:5]))}"
              f"{', …' if len(skipped) > 5 else ''})", file=sys.stderr)
    return 0


def cmd_check(a) -> int:
    """Validate a scenario the way a run would, then say what it will cost. No model calls."""
    sc = load_scenario(a.scenario)
    if a.rounds:
        sc.rounds = a.rounds
    seed_chars = len(sc.seed_text())  # raises for a missing, oversized or non-UTF-8 seed file
    premises = sc.all_premises()
    try:
        check_labels(sc, Path("runs"))
        labels_problem = None
    except ValueError as e:
        labels_problem = str(e)
    _warn_late_premises(sc)
    public = _public(a, sc)
    e = estimate(sc, public)
    if public:
        n, n_llm = len(public.agents), sum(x.is_llm for x in public.agents)
    else:
        n, n_llm = sc.n_agents, min(sc.n_llm_agents, sc.n_agents)
    if a.json:
        calls = {"run": e.run(a.seeds)}
        if premises and not labels_problem:
            calls.update(compare=e.compare(len(premises), a.seeds),
                         compare_report=e.compare(len(premises), a.seeds, reports=True))
        if premises:
            calls.update(sweep_per_value=a.seeds * e.agent_per_run, sweep_once=e.setup + a.seeds * e.agent_per_run)
        print(json.dumps({
            "ok": labels_problem is None, "problems": [labels_problem] if labels_problem else [],
            "scenario": sc.name, "agents": n, "llm_agents": n_llm, "rounds": sc.rounds,
            "public_reused": bool(public), "seeds": a.seeds,
            "models": sc.models.model_dump(include={"agent", "agent_effort", "analyst", "analyst_effort"}),
            "backends": backend_order(), "seed_files": len(sc.seed_files), "seed_chars": seed_chars,
            "premises": [{"label": p.label, "audience": p.audience} for p in premises],
            "estimated_calls": calls,
        }, indent=2, ensure_ascii=False))
        if labels_problem:
            print(f"scenario error: `compare` would refuse this: {labels_problem}", file=sys.stderr)
        return 2 if labels_problem else 0
    print(f"Scenario: {sc.name}")
    print(f"  public     {n:,} agents ({n_llm:,} LLM-driven){' reused' if public else ''}, {sc.rounds} rounds")
    print(f"  models     agent {sc.models.agent} ({sc.models.agent_effort}), "
          f"analyst {sc.models.analyst} ({sc.models.analyst_effort})")
    backends = backend_order()
    if backends != ["claude"]:
        print(f"  backends   {', then '.join(backends)} (the models above are what {backends[-1]} is asked for)")
    print(f"  seed text  {len(sc.seed_files)} file(s), {seed_chars:,} characters")
    named = [p.label + (f" (to {', '.join(p.audience)})" if p.audience else "") for p in premises]
    print(f"  premises   {', '.join(named) or '(none: only a baseline can be run)'}")
    note = f" on {a.seeds} seeds" if a.seeds > 1 else ""
    print(f"Estimated model calls{note}:")
    print(f"  run                ~{e.run(a.seeds):,}")
    if premises and not labels_problem:
        print(f"  compare            ~{e.compare(len(premises), a.seeds):,}")
        print(f"  compare --report   ~{e.compare(len(premises), a.seeds, reports=True):,}")
    if premises:
        print(f"  sweep, per value   ~{a.seeds * e.agent_per_run:,} (plus ~{e.setup + a.seeds * e.agent_per_run:,} once)")
    if labels_problem:
        print(f"scenario error: `compare` would refuse this: {labels_problem}", file=sys.stderr)
        return 2
    return 0


_DRAFT_NO = object()


def _draft_name(draft: dict, i: int) -> str:
    name = next((draft[k] for k in ("id", "label") if draft.get(k) not in (None, "")), None)
    text = draft.get("text")
    out = str(name) if name is not None else f"draft {i}"
    if isinstance(text, str) and text.strip():
        snippet = " ".join(text.split())
        out += f" — {snippet[:60]}{'…' if len(snippet) > 60 else ''}"
    return out


def cmd_rank(a) -> int:
    """Score drafts with the published For You value model. No model calls, no files written."""
    path = Path(a.drafts)
    if not path.is_file():
        print(f"drafts file not found: {path}" if not path.exists() else f"not a drafts file (it is a folder): {path}",
              file=sys.stderr)
        return 2
    try:
        drafts, weights, overridden = load_drafts(path)
        for i, d in enumerate(drafts, 1):
            d[_DRAFT_NO] = i  # a key no file can hold, so ranked copies point back at their input
        ranked = score_candidates(drafts, weights, oon_weight=a.oon_weight,
                                  rescore_in_network_replies=a.rescore_replies, author_diversity=a.author_diversity,
                                  diversity_decay=a.diversity_decay, diversity_floor=a.diversity_floor)
    except ValueError as e:
        print(f"drafts error: {e}", file=sys.stderr)
        return 2
    if a.json:
        rows = []
        for place, d in enumerate(ranked, 1):
            i = d.pop(_DRAFT_NO)
            rows.append({"rank": place, "draft": i, **d,
                         "top_terms": [{"name": k, "value": round(v, 6)} for k, v in top_terms(weights, d)]})
        print(json.dumps({"weights_overridden": overridden, "drafts": rows}, ensure_ascii=False, indent=2))
        return 0
    note = f", {len(overridden)} weight(s) overridden: {', '.join(overridden)}" if overridden else ""
    print(f"{len(ranked)} draft(s) ranked by the X For You value model (published weights{note})")
    for place, d in enumerate(ranked, 1):
        i = d.pop(_DRAFT_NO)
        adj = f"  (×{d['score'] / d['weighted']:.2f} after diversity/out-of-network)" \
            if d["weighted"] and abs(d["score"] - d["weighted"]) > 1e-12 else ""
        print(f"{place:>3}. {d['score']:.4f}  {_draft_name(d, i)}{adj}")
        terms = top_terms(weights, d)
        if terms:
            print("       " + ", ".join(f"{k} {v:+.3f}" for k, v in terms))
    return 0


def _unit(text: str) -> float:
    v = _non_negative(text)
    if v > 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return v


def _non_negative(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not (v >= 0 and v != float("inf")):
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return v


def cmd_init(a) -> int:
    if not a.dir.strip():  # Path("") is the current folder: a blank argument from a script is a mistake
        print("init needs a folder name", file=sys.stderr)
        return 2
    d = Path(a.dir)
    ensure_dir(d / "seed")
    f = d / "scenario.yaml"
    if f.exists():
        print(f"{f} already exists", file=sys.stderr)
        return 1
    # `init .` has no d.name; quote the name so folders like "yes" or "2026" stay YAML strings.
    name = d.resolve().name or "my-scenario"
    f.write_text(SCENARIO_TEMPLATE.format(name=json.dumps(name, ensure_ascii=False)), encoding="utf-8")
    brief = d / "seed" / "brief.md"
    if not brief.exists():  # seed material the user already gathered must survive `init`
        brief.write_text("# Seed material\n\nPaste news, research and context here.\n", encoding="utf-8")
    print(f"created {f}")
    return 0


def _attach_negative_values(argv: list[str]) -> list[str]:
    """`--values -0.5,0.5` as `--values=-0.5,0.5`: argparse reads a list starting with a minus
    sign as an unknown option and reports that --values got no argument."""
    out: list[str] = []
    for arg in argv:
        if out and out[-1] == "--values" and arg[:1] == "-" and arg[1:2] in set("0123456789."):
            out[-1] = f"--values={arg}"
        else:
            out.append(arg)
    return out


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles (e.g. cp1251) can't print the bars/Cyrillic otherwise
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="zerkalo", description=BANNER)
    p.add_argument("--version", action="version", version=f"zerkalo {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="simulate one scenario and write a forecast")
    r.add_argument("scenario")
    r.add_argument("--out", default="runs")
    r.add_argument("--rounds", type=_rounds)
    r.add_argument("--mock", action="store_true", help="offline deterministic LLM (no API calls, synthetic numbers)")
    _add_seeds_flag(r)
    _add_public_flag(r)
    _add_budget_flag(r)
    _add_geo_flag(r)

    c = sub.add_parser("compare", help="A/B test premise variants on the same public")
    c.add_argument("scenario")
    c.add_argument("--out", default="runs")
    c.add_argument("--rounds", type=_rounds)
    c.add_argument("--report", action="store_true", help="also write a full report per variant")
    c.add_argument("--mock", action="store_true")
    _add_seeds_flag(c)
    _add_public_or_resume_flags(c, "comparison.md")
    _add_budget_flag(c)
    _add_geo_flag(c)

    w = sub.add_parser("sweep", help="vary one setting of a premise and chart the outcome")
    w.add_argument("scenario")
    w.add_argument("--param", required=True, choices=PARAMS)
    w.add_argument("--values", required=True,
                   help="comma-separated values and/or start:stop:step ranges, e.g. 0.05,0.1,0.2 or 0:0.4:0.1; "
                        "for audience: segment names, all, or each (all, then every segment)")
    w.add_argument("--premise", help="label of the premise to vary (default: the scenario's first)")
    w.add_argument("--out", default="runs")
    w.add_argument("--rounds", type=_rounds)
    w.add_argument("--mock", action="store_true")
    _add_seeds_flag(w)
    _add_public_or_resume_flags(w, "sweep.md")
    _add_budget_flag(w)
    _add_geo_flag(w)

    k = sub.add_parser("check", help="validate a scenario and estimate its model calls (spends nothing)")
    k.add_argument("scenario")
    k.add_argument("--rounds", type=_rounds)
    _add_seeds_flag(k)
    _add_public_flag(k)
    k.add_argument("--json", action="store_true",
                   help="print the checked scenario and the estimates as JSON, for scripts")

    rp = sub.add_parser("report", help="(re)write the forecast for a finished run")
    rp.add_argument("run")
    rp.add_argument("--scenario")
    rp.add_argument("--mock", action="store_true")
    _add_geo_flag(rp)

    st = sub.add_parser("settings", help="show or save options; cyber geo-routing defaults to off")
    st.add_argument(
        "--geo-routing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="persist cyber geo-routing on or off",
    )

    i = sub.add_parser("interview", help="question an agent from a finished run")
    i.add_argument("run")
    i.add_argument("--agent", type=_agent_ids, required=True,
                   help="agent id, or several (3,7,12) to put the same questions to each")
    i.add_argument("--ask", help="ask a single question and exit")
    i.add_argument("--mock", action="store_true")
    i.add_argument("--no-save", action="store_true",
                   help="don't add the answers to the run's interviews.jsonl")
    i.add_argument("--continue", dest="resume_talk", action="store_true",
                   help="carry on the earlier conversations saved in interviews.jsonl: each person "
                        "remembers what they were asked and answered before")

    ls = sub.add_parser("runs", help="list the runs, comparisons and sweeps in a folder, newest first")
    ls.add_argument("folder", nargs="?", default="runs")
    ls.add_argument("--limit", type=_positive_int, default=20)
    ls.add_argument("--scenario", help="only runs of scenarios whose name contains this (any case)")
    ls.add_argument("--json", action="store_true", help="print the list as JSON, for scripts")

    g = sub.add_parser("agents", help="list the people in a finished run, to pick one to interview")
    g.add_argument("run")
    g.add_argument("--sort", choices=SORTS, default="moved",
                   help="moved: biggest change of stance (default); influence; support; oppose")
    g.add_argument("--segment", help="only this audience segment (name or part of it)")
    g.add_argument("--llm-only", action="store_true", help="only agents with an LLM-written persona")
    g.add_argument("--limit", type=_positive_int, default=15)
    g.add_argument("--json", action="store_true", help="print the listed agents as JSON, for scripts")
    g.add_argument("--new", action="store_true",
                   help="only people with no saved answers in the run's interviews.jsonl")

    df = sub.add_parser("diff", help="compare two finished runs (or two compare/sweep folders): the numbers, the segments and who differs")
    df.add_argument("run_a")
    df.add_argument("run_b")
    df.add_argument("--json", action="store_true", help="print the comparison as JSON")

    x = sub.add_parser("export", help="write a finished run as CSV files (timeline, agents, posts, seeds, interviews)")
    x.add_argument("run")
    x.add_argument("--out", help="folder for the CSV files (default: the run folder)")

    rk = sub.add_parser("rank", help="score draft posts with the published X For You value model (no model calls)")
    rk.add_argument("drafts", help="JSON or YAML file: a list of drafts, or {drafts: [...], weights: {...}}")
    rk.add_argument("--json", action="store_true", help="print the ranking as JSON, for scripts")
    rk.add_argument("--author-diversity", action="store_true",
                    help="damp later drafts by the same author, as For You does")
    rk.add_argument("--diversity-decay", type=_unit, default=0.5)
    rk.add_argument("--diversity-floor", type=_unit, default=0.25)
    rk.add_argument("--oon-weight", type=_non_negative, default=1.0,
                    help="multiplier for out-of-network drafts (default 1: no change)")
    rk.add_argument("--rescore-replies", action="store_true",
                    help="also apply --oon-weight to in-network replies and reposts")

    n = sub.add_parser("init", help="scaffold a scenario folder")
    n.add_argument("dir")

    a = p.parse_args(_attach_negative_values(sys.argv[1:] if argv is None else argv))
    if a.cmd != "settings":
        set_cli_geo_override(getattr(a, "geo_routing", None))
    try:
        if a.cmd == "init":
            return cmd_init(a)
        if a.cmd == "check":
            return cmd_check(a)
        if a.cmd == "runs":
            return cmd_runs(a)
        if a.cmd == "agents":
            return cmd_agents(a)
        if a.cmd == "export":
            return cmd_export(a)
        if a.cmd == "diff":
            return cmd_diff(a)
        if a.cmd == "rank":
            return cmd_rank(a)
        if a.cmd == "settings":
            return cmd_settings(a)
        commands = {"run": cmd_run, "compare": cmd_compare, "sweep": cmd_sweep, "report": cmd_report,
                    "interview": cmd_interview}
        return asyncio.run(commands[a.cmd](a))
    except ZerkaloLLMError as e:
        print(f"LLM error: {e}", file=sys.stderr)
        return 1
    except GeoSettingsError as e:
        print(str(e), file=sys.stderr)
        return 2
    except ScenarioError as e:
        print(f"scenario error: {e}", file=sys.stderr)
        return 2
    except RunDataError as e:
        print(f"run data error: {e}", file=sys.stderr)
        return 2
    except OSError as e:  # unwritable --out, a file where a folder should be, disk full …
        where = f": {e.filename}" if e.filename else ""
        print(f"file error{where}: {e.strerror or e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
