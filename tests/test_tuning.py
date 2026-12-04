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


def test_run_with_intervals_and_report(tmp_path):
    from zerkalo.report import generate
    from zerkalo.uncertainty import run_with_intervals

    sc = small()
    sim = Simulation(sc, MockLLM())
    asyncio.run(sim.setup())
    res, iv = asyncio.run(run_with_intervals(sim, sim.premise, 5))
    m = iv["metrics"]["final_support"]
    assert iv["n_seeds"] == 5 and len(set(iv["seeds"])) == 5
    assert m["p10"] <= m["mean"] <= m["p90"] and m["min"] <= m["p10"]
    out = res.save(tmp_path / "r")
    assert "intervals" in (out / "summary.json").read_text(encoding="utf-8")
    fc = asyncio.run(generate(out, MockLLM()))
    assert "p10-p90" in (out / "report.md").read_text(encoding="utf-8")
    assert "p10-p90" in (out / "report.html").read_text(encoding="utf-8")
    assert "p10-p90" in fc.predicted_outcome
    # deterministic
    sim2 = Simulation(small(), MockLLM())
    asyncio.run(sim2.setup())
    assert asyncio.run(run_with_intervals(sim2, sim2.premise, 5))[1] == iv


def test_single_seed_has_no_interval():
    from zerkalo.uncertainty import run_with_intervals

    sim = Simulation(small(), MockLLM())
    asyncio.run(sim.setup())
    res, iv = asyncio.run(run_with_intervals(sim, sim.premise, 1))
    assert iv is None and "intervals" not in res.summary()


def test_decision_log_jsonl(tmp_path):
    import json

    sim = Simulation(small(), MockLLM())
    sim.log_decisions = True
    res = asyncio.run(sim.run())
    out = res.save(tmp_path / "r")
    rows = [json.loads(x) for x in (out / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows and {"agent", "feed", "decision", "round"} <= set(rows[0])
    off = asyncio.run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r2")
    assert not (off / "decisions.jsonl").exists()
