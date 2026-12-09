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


def test_non_finite_numbers_and_non_utf8_scenarios_are_clean_errors(tmp_path):
    import pytest

    from zerkalo.config import ScenarioError, load_scenario

    for bad in ("premise: {text: t, stance: .nan}", "premise: {text: t, reach: .nan}",
                "segments: [{name: a, share: .nan}]", "premise: {text: t, stance: .inf}"):
        f = tmp_path / "s.yaml"
        f.write_text(f"name: x\nproposition: p\n{bad}\n", encoding="utf-8")
        with pytest.raises(ScenarioError, match="finite"):
            load_scenario(f)
    f = tmp_path / "b.yaml"
    f.write_bytes(bytes([0xFF, 0xFE, 0x00]))
    with pytest.raises(ScenarioError, match="UTF-8"):
        load_scenario(f)
