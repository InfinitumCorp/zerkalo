"""A run records which backend really answered: the scenario's models are only the last in the chain."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from zerkalo.cli import _usage_line, main
from zerkalo.config import Models, Premise, Scenario
from zerkalo.llm import MockLLM, Usage, backend_order, make_llm
from zerkalo.simulation import Simulation, backend_name, chain_answers

BACKEND_VARS = ("ZERKALO_LLM", "ZERKALO_OPEN_WEIGHTS_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                "AI_PROVIDERS_JSON", "AI_PROVIDERS_FILE")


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


def test_check_names_the_backends_when_claude_is_not_the_only_one(tmp_path, monkeypatch, capsys):
    for var in BACKEND_VARS:
        monkeypatch.delenv(var, raising=False)
    f = tmp_path / "s.yaml"
    f.write_text("name: t\nproposition: p\n", encoding="utf-8")
    assert main(["check", str(f)]) == 0
    assert "backends" not in capsys.readouterr().out

    monkeypatch.setenv("AI_PROVIDERS_JSON",
                       '[{"name": "local", "kind": "openai", "baseUrl": "http://localhost:1/v1", "smart": ["m"]}]')
    assert main(["check", str(f)]) == 0
    assert "backends   local, then claude" in capsys.readouterr().out


@pytest.mark.parametrize("env", [
    {},
    {"ZERKALO_LLM": "claude", "GEMINI_API_KEY": "k"},
    {"ZERKALO_OPEN_WEIGHTS_URL": "http://localhost:1/v1"},
    {"GEMINI_API_KEY": "k", "AI_PROVIDERS_JSON": json.dumps([
        {"name": "late", "kind": "openai", "baseUrl": "http://localhost:1/v1", "smart": ["m"], "priority": 50},
        {"name": "early", "kind": "openai", "baseUrl": "http://localhost:2/v1", "smart": ["m"], "priority": 1},
        {"name": "keyless", "kind": "openai", "baseUrl": "http://localhost:3/v1", "smart": ["m"],
         "apiKeyEnv": "UNSET_FOR_THIS_TEST"},
    ])},
])
def test_the_listed_order_is_the_chain_a_run_builds(env, monkeypatch):
    for var in (*BACKEND_VARS, "UNSET_FOR_THIS_TEST"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    llm, built = make_llm(Models(), False), []
    while llm is not None:
        built.append(backend_name(llm))
        llm = getattr(llm, "fallback", None)
    assert backend_order() == built
