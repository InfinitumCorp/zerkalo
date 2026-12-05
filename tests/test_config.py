"""Config validation: degenerate numeric settings fail at load, not mid-run."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from zerkalo.config import Models, Premise, Scenario


def test_models_concurrency_must_be_positive():
    assert Models(concurrency=1).concurrency == 1
    with pytest.raises(ValidationError):
        Models(concurrency=0)  # would build an asyncio.Semaphore(0) that hangs every run
    with pytest.raises(ValidationError):
        Models(concurrency=-3)


def test_scenario_population_and_round_bounds():
    ok = Scenario(name="t", proposition="p", n_agents=1, n_llm_agents=0, rounds=1, active_fraction=0.0)
    assert ok.n_agents == 1 and ok.rounds == 1
    for field, bad in [
        ("n_agents", 0),      # crashed build_graph/snapshot with max()/ZeroDivision
        ("n_llm_agents", -1),
        ("rounds", 0),
        ("rounds", -5),
        ("active_fraction", 1.5),   # outside [0, 1]
        ("active_fraction", -0.1),
    ]:
        with pytest.raises(ValidationError):
            Scenario(name="t", proposition="p", **{field: bad})


def test_premise_inject_round_must_be_a_real_round():
    assert Premise(text="x", inject_round=1).inject_round == 1
    with pytest.raises(ValidationError):
        Premise(text="x", inject_round=0)  # rounds start at 1; 0 silently never fired
