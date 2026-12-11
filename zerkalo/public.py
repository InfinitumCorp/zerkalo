"""Reuse the public of a finished run: the same world and the same people, as they were before it.

World and personas are the paid part of setting up, and a model writes them differently every time.
Reusing them lets a new message be tested later against exactly the public an earlier one met.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .config import Scenario, segment_key
from .personas import Agent
from .rundata import RunDataError, read_json
from .schemas import WorldModel, clamp, scrub


@dataclass
class Public:
    world: WorldModel
    agents: list[Agent]  # at their starting stance, with no memories
    graph_seed: int  # the follow graph is rebuilt from this, so it is the same graph
    proposition: str

    @property
    def mock(self) -> bool:
        """World and people written by the offline mock: placeholders, not a public worth paying to simulate."""
        return self.world.summary.startswith("[mock]")

    def check(self, sc: Scenario) -> None:
        """Every audience a premise names must exist among these people."""
        have = {segment_key(a.segment) for a in self.agents}
        for p in sc.all_premises():
            if missing := [x for x in p.audience if segment_key(x) not in have]:
                names = ", ".join(sorted({a.segment for a in self.agents}))
                raise RunDataError(f"premise {p.label!r}: audience {', '.join(map(repr, missing))} is not in the "
                                   f"reused public (its segments: {names})")


def _first_problem(e: ValidationError) -> str:
    err = e.errors()[0]
    return f"{'.'.join(str(x) for x in err['loc']) or 'value'}: {err['msg']}"


def load_public(run_path: str | Path) -> Public:
    """Read a run folder's world.json, agents.json and scenario.json."""
    run_path = Path(run_path)
    world_path, agents_path, scenario_path = (run_path / f for f in ("world.json", "agents.json", "scenario.json"))
    try:
        world = WorldModel.model_validate(scrub(read_json(world_path, dict)))
    except ValidationError as e:
        raise RunDataError(f"{world_path}: {_first_problem(e)}") from e
    try:
        agents = TypeAdapter(list[Agent]).validate_python(scrub(read_json(agents_path, list)))
    except ValidationError as e:
        raise RunDataError(f"{agents_path}: {_first_problem(e)}") from e
    if not agents:
        raise RunDataError(f"{agents_path} has no agents")
    # The simulation and `interview` find people by position as well as by id.
    if [a.id for a in agents] != list(range(len(agents))):
        raise RunDataError(f"{agents_path}: agent ids must run 0, 1, 2 … in order")
    for a in agents:
        a.initial_stance = a.stance = clamp(a.initial_stance)
        a.memory = []
    saved = read_json(scenario_path, dict)
    seed, proposition = saved.get("random_seed"), saved.get("proposition")
    if type(seed) is not int or not isinstance(proposition, str):
        raise RunDataError(f"{scenario_path} is missing: random_seed or proposition")
    # A run that itself reused a public built its graph from that public's seed, not its own.
    graph_seed = saved.get("graph_seed", seed)
    if type(graph_seed) is not int:
        raise RunDataError(f"{scenario_path}: graph_seed must be a whole number")
    return Public(world, agents, graph_seed, proposition)
