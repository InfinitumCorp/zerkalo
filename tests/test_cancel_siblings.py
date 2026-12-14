"""A concurrent batch of model calls that fails stops asking: no orphaned, billed calls."""

import asyncio

import pytest

from zerkalo.config import load_scenario
from zerkalo.llm import MockLLM
from zerkalo.personas import build_population
from zerkalo.simulation import Simulation
from zerkalo.world import build_world

YAML = ("name: x\nproposition: y\nn_agents: 40\nn_llm_agents: 20\nrounds: 3\nactive_fraction: 1.0\n"
        "premise:\n  label: a\n  text: first\n")


class OneCallBreaks(MockLLM):
    """Once armed, the first structured call raises; the others take a while, a few at a time."""

    def __init__(self):
        super().__init__()
        self.armed = False
        self.sem = asyncio.Semaphore(2)
        self.started = self.finished = 0

    async def structured(self, *a, **k):
        if not self.armed:
            return await super().structured(*a, **k)
        async with self.sem:
            self.started += 1
            if self.started == 1:
                raise RuntimeError("boom")
            await asyncio.sleep(0.01)
            self.finished += 1
            return await super().structured(*a, **k)


@pytest.fixture
def scenario(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    return load_scenario(f)


async def assert_nothing_runs_on(llm: OneCallBreaks):
    others = asyncio.all_tasks() - {asyncio.current_task()}
    assert not others
    started = llm.started
    await asyncio.sleep(0.1)  # a caller whose event loop lives on (a service, a notebook)
    assert llm.started == started


def test_a_failing_round_cancels_the_other_agents_calls(scenario):
    async def main():
        llm = OneCallBreaks()
        sim = Simulation(scenario, llm, scenario.premise)
        await sim.setup()
        llm.armed = True
        with pytest.raises(RuntimeError, match="boom"):
            await sim.run()
        await assert_nothing_runs_on(llm)
        assert llm.started < 5

    asyncio.run(main())


def test_failing_persona_generation_cancels_the_other_segments(scenario):
    async def main():
        llm = OneCallBreaks()
        world = await build_world(scenario, llm)
        assert len(world.segments) > 2
        llm.armed = True
        with pytest.raises(RuntimeError, match="boom"):
            await build_population(scenario, world, llm)
        await assert_nothing_runs_on(llm)
        assert llm.started < len(world.segments) + 1
        assert llm.finished == 0

    asyncio.run(main())
