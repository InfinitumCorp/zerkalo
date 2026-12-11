"""--max-calls refuses before anything is spent; each command says what it used."""

import re

import pytest

from zerkalo.cli import main
from zerkalo.estimate import Estimate
from zerkalo.llm import MockLLM

YAML = """name: x
proposition: p
n_agents: 60
n_llm_agents: 20
rounds: 5
premise: {label: a, text: first, inject_round: 1}
variants:
  - {label: b, text: second, inject_round: 1}
"""


@pytest.fixture
def scenario(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    return str(f)


@pytest.fixture
def calls(monkeypatch):
    made = []
    real = MockLLM.structured

    async def spy(self, *a, **kw):
        made.append(1)
        return await real(self, *a, **kw)

    monkeypatch.setattr(MockLLM, "structured", spy)
    return made


COMMANDS = [["run"], ["compare"], ["compare", "--report"], ["sweep", "--param", "reach", "--values", "0.1,0.2"]]


@pytest.mark.parametrize("command", COMMANDS)
def test_over_budget_spends_nothing_and_writes_nothing(command, scenario, calls, tmp_path, capsys):
    out = tmp_path / "runs"
    assert main([command[0], scenario, *command[1:], "--mock", "--out", str(out), "--max-calls", "5"]) == 2
    assert calls == [] and not out.exists()
    err = capsys.readouterr().err
    assert "Nothing was spent" in err and "over --max-calls 5" in err


@pytest.mark.parametrize("command", COMMANDS)
def test_within_budget_runs_and_reports_the_calls_made(command, scenario, calls, tmp_path, capsys):
    assert main([command[0], scenario, *command[1:], "--mock", "--out", str(tmp_path), "--max-calls", "5000"]) == 0
    used = int(re.search(r"Used ([\d,]+) model calls", capsys.readouterr().out)[1].replace(",", ""))
    assert used == len(calls) > 0


def test_resume_only_counts_what_is_left(scenario, calls, tmp_path, capsys):
    assert main(["compare", scenario, "--mock", "--out", str(tmp_path / "r")]) == 0
    (folder,) = (tmp_path / "r").iterdir()
    calls.clear()
    # nothing left to run, so even the smallest budget is enough
    assert main(["compare", scenario, "--mock", "--resume", str(folder), "--max-calls", "1"]) == 0
    assert calls == []
    capsys.readouterr()
    # two more seeds for three runs are more than one call
    assert main(["compare", scenario, "--mock", "--resume", str(folder), "--seeds", "3", "--max-calls", "1"]) == 2
    assert calls == [] and "Nothing was spent" in capsys.readouterr().err


def test_remaining_counts_missing_runs_seeds_and_reports():
    e = Estimate(setup=100, agent_per_run=10)
    assert e.remaining(["baseline", "a", "b"], {"baseline": 3, "a": 1}, seeds=3) == (0 + 2 + 3) * 10
    assert e.remaining(["a"], {"a": 1}, seeds=1, reports=2) == 2
    assert e.remaining(["a"], {"a": 5}, seeds=1) == 0
