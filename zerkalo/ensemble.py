"""Replay a premise on several random seeds, so a result can be read against run-to-run noise.

Every seed uses the same world, public and follow graph; only the run's randomness changes (who
is online each round, which accounts the source reaches, the crowd's choices). Seed k of one
premise and seed k of another share that randomness, so their difference is a paired comparison.
"""

from __future__ import annotations

import statistics
from typing import Callable

from .simulation import RunResult, Simulation

# Each extra seed repeats every LLM agent call of a run; the cap catches typos before the bill.
MAX_SEEDS = 100


def check_seeds(seeds: int) -> None:
    if not 1 <= seeds <= MAX_SEEDS:
        raise ValueError(f"seeds must be between 1 and {MAX_SEEDS}, got {seeds}")


async def run_seeds(sim: Simulation, seeds: int = 1, progress: Callable[[dict], None] | None = None,
                    on_seed: Callable[[int], None] | None = None, earlier: RunResult | None = None,
                    on_stop: Callable[[RunResult], None] | None = None,
                    on_stop_early: Callable[[RunResult], None] | None = None) -> RunResult:
    """Run ``sim`` on the scenario's seed, then replay it on the next ``seeds - 1`` seeds.

    Returns the first run; the summaries of the others are in its ``replicates``.
    ``progress`` follows the first run round by round, ``on_seed`` announces each replay.
    ``earlier``: the same experiment as saved with fewer seeds; only the missing ones are run and
    added to it (``sim`` must not have been run).
    ``on_stop``: called with the seeds that did finish when a replay is stopped (Ctrl+C, an error),
    so that paid-for results can be saved.
    ``on_stop_early``: the same for the first seed stopped between rounds; it gets the rounds that
    finished. Only for a run on its own: in a compare or sweep a short run is not comparable.
    """
    check_seeds(seeds)
    if sim.world is None:
        await sim.setup()
    # Copied before the first run: running moves the agents' stances, and a replay that started
    # from there would be a continuation of the debate, not a second sample of it.
    untouched = sim.fork(sim.premise) if seeds > 1 else None
    res = earlier if earlier is not None else await sim.run(progress=progress, on_stop=on_stop_early)
    try:
        for k in range(1 + len(res.replicates), seeds):
            seed = sim.sc.random_seed + k
            if on_seed:
                on_seed(seed)
            replay = await untouched.fork(sim.premise).run(run_seed=seed)
            res.replicates.append(replay.summary())
            res.last_error = replay.last_error or res.last_error
    except BaseException:  # includes Ctrl+C
        if on_stop:
            try:
                on_stop(res)
            except OSError:
                pass  # the error that stopped the run is the one to report
        raise
    return res


def supports(res: RunResult) -> list[float]:
    """Final support of the first run and of every replay, in seed order."""
    return [res.timeline[-1]["support"]] + [s["final_support"] for s in res.replicates]


def mean_support(res: RunResult) -> float:
    return statistics.fmean(supports(res))


def total_failures(res: RunResult) -> int:
    """Agent decisions that fell back to the rule model, over every seed."""
    return res.failures + sum(s["llm_failures"] for s in res.replicates)


def total_decisions(res: RunResult) -> int:
    """Agent decisions the LLM was asked for, over every seed."""
    return res.decisions + sum(s["llm_decisions"] for s in res.replicates)


def fallback_note(failed: int, asked: int, last_error: str = "") -> str:
    """What to tell the user about agent decisions that fell back to the rule model. When they are
    half of all decisions or more, the numbers say more about the rule model than about the LLM."""
    if not failed:
        return ""
    of = f" of {asked}" if asked >= failed else ""
    why = f" Last error: {last_error}" if last_error else ""
    if asked and failed * 2 >= asked:
        return (f"WARNING: {failed}{of} agent decisions fell back to the rule model after LLM errors, so these "
                f"numbers mostly reflect the rule model, not your LLM.{why}")
    return f"note: {failed}{of} agent decisions fell back to the rule model after LLM errors.{why}"


def paired(res: RunResult, baseline: RunResult, goal: str) -> tuple[float, int, int]:
    """(mean per-seed support difference vs ``baseline``, seeds won in the goal's direction, seeds paired)."""
    diffs = [v - b for v, b in zip(supports(res), supports(baseline))]
    sign = 1 if goal == "increase" else -1
    return statistics.fmean(diffs), sum(sign * d > 0 for d in diffs), len(diffs)
