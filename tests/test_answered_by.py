"""A run records which backend really answered: the scenario's models are only the last in the chain."""

import asyncio
from types import SimpleNamespace

from zerkalo.cli import _usage_line
from zerkalo.config import Premise, Scenario
from zerkalo.llm import MockLLM, Usage
from zerkalo.simulation import Simulation, chain_answers


class FreeTier:
    """A provider ahead of the base backend: it answers every other call and passes the rest on."""

    def __init__(self, fallback):
        self.spec = SimpleNamespace(name="freebie")
        self.fallback, self.usage, self.n = fallback, Usage(), 0

    async def structured(self, system, prompt, schema, **kw):
        self.n += 1
        if self.n % 2:
            return await self.fallback.structured(system, prompt, schema, **kw)
        out = await MockLLM().structured(system, prompt, schema, **kw)
        self.usage.calls += 1
        return out


def scenario():
    return Scenario(name="t", proposition="p", n_agents=30, n_llm_agents=6, rounds=3,
                    premise=Premise(text="message", inject_round=1))


def test_each_run_counts_the_calls_each_backend_answered():
    llm = FreeTier(MockLLM())
    sim = Simulation(scenario(), llm)

    async def both():
        await sim.setup()
        first = await sim.fork(None).run()
        sim_result = await sim.run()
        return first, sim_result

    forked, own = asyncio.run(both())
    total = chain_answers(llm)
    assert set(total) == {"freebie", "mock"}
    # The fork's run holds its own calls; the setup is counted once, in the simulation that made it.
    assert sum(forked.answered_by.values()) + sum(own.answered_by.values()) == sum(total.values())
    assert own.summary()["answered_by"] == own.answered_by


def test_the_usage_line_names_backends_only_when_not_just_claude():
    plain = MockLLM()
    plain.usage.calls = 3
    assert _usage_line(plain) == "Used 3 model calls"
    chain = FreeTier(plain)
    chain.usage.calls = 2
    assert _usage_line(chain) == "Used 5 model calls, answered by freebie (2), mock (3)"
