"""What a scenario will cost in model calls, worked out without making any.

Calls are the unit because price per call depends on the model and effort the scenario names.
The counts for the world, personas and reports are exact for a model that answers every time;
the agents' share is an expectation, since who comes online each round is random.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import Scenario
from .personas import _allocate
from .public import Public

PERSONA_BATCH = 10
# LLM agents get an activity level drawn uniformly from 0.6-1.0 (personas.build_population);
# each round one is online with probability active_fraction * activity.
MEAN_LLM_ACTIVITY = 0.8
# Segments the analyst typically returns when the scenario names none (it is asked for 3-6).
ASSUMED_SEGMENTS = 4


@dataclass
class Estimate:
    setup: int  # world model + persona batches, paid once per command
    agent_per_run: int  # agent decisions in one simulation of one premise on one seed
    report: int = 1  # analyst calls per written report

    def run(self, seeds: int = 1) -> int:
        return self.setup + seeds * self.agent_per_run + self.report

    def compare(self, premises: int, seeds: int = 1, reports: bool = False) -> int:
        runs = premises + 1  # the no-premise baseline
        return self.setup + runs * seeds * self.agent_per_run + (runs * self.report if reports else 0)

    def sweep(self, values: int, seeds: int = 1) -> int:
        return self.setup + (values + 1) * seeds * self.agent_per_run

    def remaining(self, planned: list[str], seeds_done: dict[str, int], seeds: int, reports: int = 0) -> int:
        """Calls left in a resumed compare or sweep: the runs and seeds it is missing, no setup."""
        missing = sum(max(seeds - seeds_done.get(label, 0), 0) for label in planned)
        return missing * self.agent_per_run + reports * self.report


def estimate(sc: Scenario, public: Public | None = None) -> Estimate:
    """``public``: a reused one (--public). It costs no setup calls and its own people are counted."""
    if public is not None:
        activity = sum(a.activity for a in public.agents if a.is_llm)
        return Estimate(setup=0, agent_per_run=round(sc.rounds * sc.active_fraction * activity))
    n_llm = min(sc.n_llm_agents, sc.n_agents)
    total = sum(s.share for s in sc.segments)
    if sc.segments:
        shares = [s.share / total if total > 0 else 1 / len(sc.segments) for s in sc.segments]
    else:
        shares = [1 / ASSUMED_SEGMENTS] * ASSUMED_SEGMENTS
    batches = sum(math.ceil(n / PERSONA_BATCH) for n in _allocate(n_llm, shares))
    per_run = round(sc.rounds * n_llm * sc.active_fraction * MEAN_LLM_ACTIVITY)
    return Estimate(setup=1 + batches, agent_per_run=per_run)
