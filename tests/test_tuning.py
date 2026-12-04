import asyncio

import pytest
from pydantic import ValidationError

from zerkalo.llm import MockLLM
from zerkalo.simulation import Simulation
from zerkalo.tuning import Tuning

from test_pipeline import small


def test_defaults_valid_and_strict():
    Tuning()
    with pytest.raises(ValidationError):
        Tuning(learn_rate=1.5)
    with pytest.raises(ValidationError):
        Tuning(bogus=1)
    with pytest.raises(ValidationError):
        Tuning(homophily=-0.1)


def test_tuning_changes_forecast():
    def final(**kw):
        sc = small()
        sc.tuning = Tuning(**kw)
        return asyncio.run(Simulation(sc, MockLLM()).run()).summary()["final_support"]

    assert final(learn_rate=0.0, llm_blend=1.0) != final(learn_rate=0.9, llm_blend=1.0)
    assert final() == final()


def test_tuning_in_scenario_yaml(tmp_path):
    from zerkalo.config import load_scenario

    p = tmp_path / "s.yaml"
    p.write_text("name: x\nproposition: y\ntuning: {learn_rate: 0.5}\n", encoding="utf-8")
    assert load_scenario(p).tuning.learn_rate == 0.5
