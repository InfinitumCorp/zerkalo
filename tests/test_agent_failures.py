"""A model that never answers stops the run; one that mostly fails is called out."""

import asyncio
import json

import pytest

from zerkalo import cli
from zerkalo.cli import main
from zerkalo.config import Premise, Scenario
from zerkalo.ensemble import fallback_note, run_seeds
from zerkalo.llm import MockLLM, ZerkaloLLMError
from zerkalo.schemas import AgentAction
from zerkalo.simulation import DEAD_MODEL_CALLS, Simulation


def scenario(**kw) -> Scenario:
    return Scenario(**{"name": "x", "proposition": "y", "n_agents": 60, "n_llm_agents": 40, "rounds": 6,
                       "active_fraction": 1.0, "premise": Premise(label="a", text="t", source="s"), **kw})


class Dead(MockLLM):
    """World and personas work (the analyst model is right); the agent model name is wrong."""
    asked = 0

    async def structured(self, system, prompt, schema, *, role, hint=None):
        if schema is AgentAction:
            self.asked += 1
            raise ZerkaloLLMError("API error 404: model not found")
        return await super().structured(system, prompt, schema, role=role, hint=hint)


class AnswersThenDies(Dead):
    def __init__(self, good: int):
        super().__init__()
        self.good = good

    async def structured(self, system, prompt, schema, *, role, hint=None):
        if schema is AgentAction and self.good > 0:
            self.good -= 1
            return await MockLLM.structured(self, system, prompt, schema, role=role, hint=hint)
        return await super().structured(system, prompt, schema, role=role, hint=hint)


def test_a_model_that_never_answers_stops_the_run_early():
    llm = Dead()
    with pytest.raises(ZerkaloLLMError, match="model not found") as e:
        asyncio.run(Simulation(scenario(), llm).run())
    assert "models.agent" in str(e.value)
    # Stopped at the end of the round that crossed the line, not after all six.
    assert DEAD_MODEL_CALLS <= llm.asked < DEAD_MODEL_CALLS + 40


def test_a_model_that_has_answered_is_never_treated_as_dead():
    # An outage after paid, successful calls (here: in the replays) must not throw the work away.
    res = asyncio.run(run_seeds(Simulation(scenario(), AnswersThenDies(1)), 3))
    assert res.decisions > DEAD_MODEL_CALLS and res.failures == res.decisions - 1
    assert len(res.replicates) == 2
    assert res.summary()["llm_decisions"] == res.decisions
    assert "model not found" in res.last_error


def test_rule_only_run_needs_no_agent_model():
    res = asyncio.run(Simulation(scenario(n_llm_agents=0), Dead()).run())
    assert res.decisions == res.failures == 0


def test_fallback_note_levels():
    assert fallback_note(0, 100) == ""
    assert fallback_note(3, 100, "boom").startswith("note: 3 of 100 agent decisions fell back")
    assert fallback_note(3, 100, "boom").endswith("Last error: boom")
    assert fallback_note(50, 100).startswith("WARNING: 50 of 100")
    assert "mostly reflect the rule model" in fallback_note(50, 100)


YAML = ("name: x\nproposition: y\nn_agents: 60\nn_llm_agents: 40\nrounds: 3\nactive_fraction: 1\n"
        "premise:\n  label: a\n  text: t\n")


@pytest.mark.parametrize("command", [["run"], ["compare"], ["sweep", "--param", "reach", "--values", "0.1"]])
def test_cli_stops_with_the_reason_and_leaves_nothing_behind(command, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_llm", lambda *a, **k: Dead())
    (tmp_path / "s.yaml").write_text(YAML, encoding="utf-8")
    out = tmp_path / "o"
    assert main([command[0], str(tmp_path / "s.yaml"), *command[1:], "--out", str(out)]) == 1
    assert "LLM error: stopping:" in capsys.readouterr().err
    assert list(out.iterdir()) == []


def test_cli_warns_when_most_decisions_failed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "make_llm", lambda *a, **k: AnswersThenDies(2))
    (tmp_path / "s.yaml").write_text(YAML, encoding="utf-8")
    assert main(["run", str(tmp_path / "s.yaml"), "--out", str(tmp_path / "o")]) == 0
    err = capsys.readouterr().err
    assert "WARNING:" in err and "model not found" in err
    summary = json.loads(next((tmp_path / "o").rglob("summary.json")).read_text(encoding="utf-8"))
    assert 0 < summary["llm_failures"] == summary["llm_decisions"] - 2
