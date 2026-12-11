"""Command line: zerkalo run | compare | report | interview | init | settings"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

from . import __version__
from .compare import check_labels, compare, rank
from .config import MAX_ROUNDS, ScenarioError, load_scenario
from .geo import announce, annotate_saved_run
from .interview import MAX_QUESTION, ask, load_agent, load_proposition
from .llm import ZerkaloLLMError, make_llm
from .report import generate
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
from .simulation import Simulation, run_dir

BANNER = "ZERKALO™ — reflexive simulation engine"

# C0/C1 control characters except newline and tab. Model replies, forecast headlines and names
# read back from a run folder are printed to the terminal; an ESC or CSI sequence in them could
# rewrite the screen, retitle the window or hide earlier lines, so they are dropped before printing.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _term(text) -> str:
    """Text from a model or a run file, made safe to print to a terminal."""
    return _CONTROL.sub("", str(text))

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


async def cmd_run(a) -> int:
    sc = load_scenario(a.scenario)
    if a.rounds:
        sc.rounds = a.rounds
    _warn_late_premises(sc)
    if not sc.premise and sc.variants:  # `run` simulates only `premise`; it would quietly run a no-premise baseline
        print("warning: this scenario has variants but no premise; `zerkalo run` simulates the baseline "
              "without any premise. Use `zerkalo compare` to test the variants.", file=sys.stderr)
    geo_routing_enabled(sc)
    _check_out(a.out)
    llm = make_llm(sc.models, a.mock, sc.random_seed)
    print(f"{BANNER}\n{'[MOCK MODE — synthetic numbers] ' if a.mock else ''}Scenario: {_term(sc.name)}")
    sim = Simulation(sc, llm)
    print("· mirroring the world …", flush=True)
    await sim.setup()
    print(f"· populated {len(sim.agents)} agents ({sum(x.is_llm for x in sim.agents)} LLM-driven), "
          f"{sim.graph.number_of_edges()} follow ties\n· rehearsing:")
    res = await sim.run(progress=_progress)
    out = res.save(run_dir(a.out, sc))
    announce(out, sc)
    print("· reading the forecast …", flush=True)
    try:
        fc = await generate(out, llm)
    except ZerkaloLLMError as e:
        # The simulation itself is saved; only the analyst's write-up failed. Say how to retry it.
        print(f"LLM error while writing the forecast: {_term(e)}\nThe run is saved in {out}; "
              f"retry the report with: zerkalo report {out}", file=sys.stderr)
        return 1
    s = res.summary()
    print(f"\n{_term(fc.headline)}\nSupport {s['baseline_support']:.0%} → {s['final_support']:.0%} "
          f"({s['support_delta']:+.0%}) · confidence {fc.confidence}\nReport: {out / 'report.html'}")
    if res.failures:
        print(f"note: {res.failures} agent decisions fell back to the rule model after LLM errors", file=sys.stderr)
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
    _check_out(a.out)
    llm = make_llm(sc.models, a.mock, sc.random_seed)
    out = run_dir(a.out, sc, "compare")
    print(f"{BANNER}\n{'[MOCK MODE — synthetic numbers] ' if a.mock else ''}Comparing {len(sc.all_premises())} premise(s) + baseline")
    try:
        results = await compare(sc, llm, out, progress=lambda l: print(f"· running {l} …", flush=True))
    except BaseException:
        try:  # run_dir claimed the folder up front; leave no empty one behind when nothing was saved
            out.rmdir()
        except OSError:
            pass
        raise
    best = rank(sc, results)[0]
    print(_term((out / "comparison.md").read_text(encoding="utf-8")))
    failed: list[Path] = []
    if a.report:
        for r in results:
            run_path = out / (r.premise.label if r.premise else "baseline")
            try:
                await generate(run_path, llm)
            except ZerkaloLLMError as e:  # keep writing the other variants' reports
                print(f"LLM error while writing the report for {run_path.name}: {_term(e)}", file=sys.stderr)
                failed.append(run_path)
    announce(out, sc)
    print(f"Best: {best.premise.label if best.premise else 'baseline'}  ·  {out}")
    for r in results:  # like `run`: a variant whose agents fell back to the rule model is less comparable
        if r.failures:
            print(f"note: {r.premise.label if r.premise else 'baseline'}: {r.failures} agent decisions fell back "
                  "to the rule model after LLM errors", file=sys.stderr)
    if failed:
        print("retry the missing report(s) with: " + "; ".join(f"zerkalo report {p}" for p in failed), file=sys.stderr)
        return 1
    return 0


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
    """`report`/`interview` take one run folder; a compare folder holds one per variant."""
    if (path / "comparison.md").is_file():
        subs = sorted(d.name for d in path.iterdir() if (d / "summary.json").is_file())
        print(f"hint: {path} is a compare folder; pass one of its variant runs: {', '.join(subs) or '(none)'}",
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
        print(f"warning: --scenario is '{sc.name}' but this run was made from '{_term(saved)}'", file=sys.stderr)
    geo_routing_enabled(sc)
    llm = make_llm(sc.models if sc else _saved_models(path), a.mock)
    try:
        fc = await generate(path, llm)
    except FileNotFoundError as e:
        _not_found(path, e)
        return 2
    annotate_saved_run(path, sc)
    announce(path, sc)
    print(f"{_term(fc.headline)}\n{path / 'report.html'}")
    return 0


async def cmd_interview(a) -> int:
    path = Path(a.run)
    if a.ask is not None and not a.ask.strip():
        # A script passing an empty variable would otherwise "succeed" with no answer at all.
        print("--ask needs a question (omit --ask for an interactive interview)", file=sys.stderr)
        return 2
    if a.ask is not None and len(a.ask.strip()) > MAX_QUESTION:
        print(f"--ask question is longer than {MAX_QUESTION} characters", file=sys.stderr)
        return 2
    if _run_dir_problem(path):
        return 2
    llm = make_llm(_saved_models(path), a.mock)
    try:
        agent = load_agent(path, a.agent)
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
    print(f"Interviewing {_term(agent['name'])} ({_term(agent['segment'])}, stance {agent['stance']:+.2f}). Empty line to quit.")
    history: list[dict] = []
    one_shot = a.ask is not None  # `--ask ""` must not fall into the interactive prompt
    questions = [a.ask.strip()] if one_shot else None
    while True:
        try:
            q = questions.pop(0) if questions else (None if one_shot else input("you › ").strip())
        except EOFError:  # piped stdin (scripts): stop the interview cleanly
            break
        if not q:
            break
        if len(q) > MAX_QUESTION:
            # Every later turn would resend (and bill) it again; refuse it, keep the session.
            print(f"question is longer than {MAX_QUESTION} characters; ask a shorter one", file=sys.stderr)
            continue
        history.append({"role": "user", "content": q})
        try:
            reply = await ask(path, a.agent, history, llm, agent, proposition)
        except ZerkaloLLMError as e:
            history.pop()  # unanswered: don't leave a dangling user turn in the conversation
            if one_shot:
                raise
            # One rate limit or network blip must not end an interactive interview.
            print(f"LLM error: {_term(e)}\n(ask again, or an empty line to quit)", file=sys.stderr)
            continue
        history.append({"role": "assistant", "content": reply})
        print(f"{_term(agent['name'].split()[0].lower())} › {_term(reply)}\n")
        if one_shot:
            break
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


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles (e.g. cp1251) can't print the bars/Cyrillic otherwise
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="zerkalo", description=BANNER)
    p.add_argument("--version", action="version", version=f"zerkalo {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="simulate one scenario and write a forecast")
    r.add_argument("scenario", help="scenario YAML file")
    r.add_argument("--out", default="runs", help="folder the run is written under (default: runs)")
    r.add_argument("--rounds", type=_rounds, help="number of rounds (overrides the scenario)")
    r.add_argument("--mock", action="store_true", help="offline deterministic LLM (no API calls, synthetic numbers)")
    _add_geo_flag(r)

    c = sub.add_parser("compare", help="A/B test premise variants on the same public")
    c.add_argument("scenario", help="scenario YAML file")
    c.add_argument("--out", default="runs", help="folder the run is written under (default: runs)")
    c.add_argument("--rounds", type=_rounds, help="number of rounds (overrides the scenario)")
    c.add_argument("--report", action="store_true", help="also write a full report per variant")
    c.add_argument("--mock", action="store_true", help="offline deterministic LLM (no API calls, synthetic numbers)")
    _add_geo_flag(c)

    rp = sub.add_parser("report", help="(re)write the forecast for a finished run")
    rp.add_argument("run", help="run folder (for a compare folder, one of its variant runs)")
    rp.add_argument("--scenario", help="use this scenario's models and geo-routing setting instead of the saved ones")
    rp.add_argument("--mock", action="store_true", help="offline deterministic LLM (no API calls, synthetic numbers)")
    _add_geo_flag(rp)

    st = sub.add_parser("settings", help="show or save options; cyber geo-routing defaults to off")
    st.add_argument(
        "--geo-routing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="persist cyber geo-routing on or off",
    )

    i = sub.add_parser("interview", help="question an agent from a finished run")
    i.add_argument("run", help="run folder")
    i.add_argument("--agent", type=int, required=True, help="agent id (the id field in agents.json)")
    i.add_argument("--ask", help="ask a single question and exit")
    i.add_argument("--mock", action="store_true", help="offline deterministic LLM (no API calls, synthetic numbers)")

    n = sub.add_parser("init", help="scaffold a scenario folder")
    n.add_argument("dir", help="folder to create the scenario in")

    a = p.parse_args(argv)
    if a.cmd != "settings":
        set_cli_geo_override(getattr(a, "geo_routing", None))
    try:
        if a.cmd == "init":
            return cmd_init(a)
        if a.cmd == "settings":
            return cmd_settings(a)
        return asyncio.run({"run": cmd_run, "compare": cmd_compare, "report": cmd_report, "interview": cmd_interview}[a.cmd](a))
    except ZerkaloLLMError as e:
        print(f"LLM error: {_term(e)}", file=sys.stderr)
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
