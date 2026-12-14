"""Pick up a compare or sweep where it stopped: finished runs are read back, only the rest are run.

A run folder is finished once its posts.jsonl exists (``RunResult.save`` writes it last). A finished
run is only reused when it is the same experiment: the same premise and the same settings that steer
the simulation. One saved with fewer seeds than asked for (stopped between seeds, or --seeds raised
since) keeps them and gets the rest. Anything else is refused rather than overwritten, because those
results were paid for.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .compare import variant_dir
from .config import Premise, Scenario
from .export import _posts
from .public import Public, load_public
from .rundata import RunDataError, _numbers, check_summary, check_timeline, read_json, require_keys
from .schemas import WorldModel, scrub
from .personas import Agent
from .simulation import Post, RunResult

# What must not change between the first attempt and the resume for the runs to be comparable.
SETTINGS = ("proposition", "goal", "rounds", "active_fraction", "language", "random_seed", "n_agents",
            "n_llm_agents")
MODEL_SETTINGS = ("agent", "agent_effort")
_REPLICATE_NUMBERS = ("run_seed", "final_support", "final_oppose", "llm_failures", "llm_decisions")
# Beyond what `report` needs: what the tables of a resumed compare or sweep compute with.
_SUMMARY_NUMBERS = ("run_seed", "llm_decisions", "llm_failures")
_TIMELINE_NUMBERS = ("mean", "polarization")
_SPREAD_NUMBERS = ("sharers", "shares", "depth")


def is_finished(run_path: Path) -> bool:
    return (run_path / "posts.jsonl").is_file() and (run_path / "summary.json").is_file()


def _check_settings(sc: Scenario, run_path: Path) -> None:
    path = run_path / "scenario.json"
    saved = read_json(path, dict)
    models = saved.get("models") if isinstance(saved.get("models"), dict) else {}
    now = [(k, saved.get(k), getattr(sc, k)) for k in SETTINGS]
    now += [(f"models.{k}", models.get(k), getattr(sc.models, k)) for k in MODEL_SETTINGS]
    if changed := [f"{k} was {then!r}, is now {value!r}" for k, then, value in now if then != value]:
        raise RunDataError(f"cannot resume: the scenario has changed since {run_path} was run ({'; '.join(changed)}). "
                           "Put the old settings back, or start a new folder (--public reuses the same people)")


def _check_numbers(item, keys: tuple[str, ...], where: str) -> None:
    require_keys(item, keys, where)
    _numbers(item, keys, where)


def _check_replicate(replicate, where: str) -> None:
    require_keys(replicate, (*_REPLICATE_NUMBERS, "segments"), where)
    _numbers(replicate, _REPLICATE_NUMBERS, where)
    if not isinstance(replicate["segments"], dict):
        raise RunDataError(f"{where}: segments must be an object")
    for name, segment in replicate["segments"].items():
        _check_numbers(segment, ("initial", "final"), f"{where} segment {name!r}")


def load_result(sc: Scenario, run_path: Path) -> RunResult:
    """A saved run as the RunResult it was, for the tables (not for continuing the simulation)."""
    summary_path = run_path / "summary.json"
    summary = scrub(read_json(summary_path, dict))
    check_summary(summary, str(summary_path))
    _check_numbers(summary, _SUMMARY_NUMBERS, str(summary_path))
    timeline_path = run_path / "timeline.json"
    timeline = scrub(read_json(timeline_path, list))
    check_timeline(timeline, str(timeline_path))
    for i, t in enumerate(timeline):
        _check_numbers(t, _TIMELINE_NUMBERS, f"{timeline_path} round {i}")
    replicates: list[dict] = []
    if "ensemble" in summary:
        replicates_path = run_path / "replicates.json"
        replicates = scrub(read_json(replicates_path, list))[1:]  # the first entry is this run itself
        for i, r in enumerate(replicates, 2):
            _check_replicate(r, f"{replicates_path} seed {i}")
    _, rows = _posts(run_path)
    try:
        premise = Premise.model_validate(summary["premise"]) if summary["premise"] is not None else None
        world = WorldModel.model_validate(scrub(read_json(run_path / "world.json", dict)))
        agents = TypeAdapter(list[Agent]).validate_python(scrub(read_json(run_path / "agents.json", list)))
        posts = TypeAdapter(list[Post]).validate_python(rows)
    except ValidationError as e:
        err = e.errors()[0]
        where = ".".join(str(x) for x in err["loc"]) or "value"
        raise RunDataError(f"{run_path} is damaged ({where}: {err['msg']}); delete that folder to run it again") from e
    if premise is not None:
        if not isinstance(summary.get("spread"), dict):
            raise RunDataError(f"{summary_path} is missing: spread; delete that run's folder to run it again")
        _check_numbers(summary["spread"], _SPREAD_NUMBERS, f"{summary_path} spread")
    return RunResult(sc, premise, world, agents, posts, timeline, usage=summary.get("usage") or {},
                     failures=summary["llm_failures"], decisions=summary["llm_decisions"],
                     seed=summary["run_seed"], replicates=replicates, spread=summary.get("spread"),
                     mock=summary.get("mock") is True,
                     answered_by=summary.get("answered_by") if isinstance(summary.get("answered_by"), dict) else {})


def load_finished(sc: Scenario, folder: Path, planned: list[tuple[str, Premise | None]],
                  seeds: int) -> tuple[dict[str, RunResult], Public]:
    """The planned runs ``folder`` already holds, by label, and the public they were made with.

    ``planned``: (label, premise) of every run the command would make. Raises RunDataError when
    there is nothing to resume or a finished run does not match what is planned.
    """
    done: dict[str, RunResult] = {}
    first: Path | None = None
    for label, premise in planned:
        run_path = variant_dir(folder, label)
        if not is_finished(run_path):
            continue
        _check_settings(sc, run_path)
        res = load_result(sc, run_path)
        if res.premise != premise:
            raise RunDataError(f"cannot resume: {run_path} was run with a different premise than the scenario's "
                               f"{label!r}. Give the changed premise a new label, or start a new folder")
        if (had := 1 + len(res.replicates)) > seeds:
            raise RunDataError(f"cannot resume: {run_path} was run on {had} seed(s), more than {seeds}; "
                               f"use --seeds {had}")
        done[label] = res
        first = first or run_path
    if first is None:
        raise RunDataError(f"nothing to resume: {folder} holds no finished run of this scenario's premises")
    public = load_public(first)
    public.check(sc)
    for res in done.values():
        res.graph_seed = public.graph_seed  # kept in scenario.json if the run is saved again
    return done, public
