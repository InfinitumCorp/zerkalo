"""A --mock run says so in its files, and its synthetic results never mix with real ones."""

import json
from pathlib import Path

import pytest

from zerkalo.cli import main

SCENARIO = """name: t
proposition: Residents support the plan
n_agents: 20
n_llm_agents: 4
rounds: 3
premise: {label: A, text: The plan is good.}
variants:
  - {label: B, text: The plan is cheap.}
"""


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    # No credentials and no network: anything that got past the checks would fail loudly anyway.
    for var in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "AI_PROVIDERS_JSON", "AI_PROVIDERS_FILE"):
        monkeypatch.delenv(var, raising=False)
    f = tmp_path / "scenario.yaml"
    f.write_text(SCENARIO, encoding="utf-8")
    return str(f)


def only_dir(base: Path) -> Path:
    (d,) = [p for p in base.iterdir() if p.is_dir()]
    return d


def summary(run: Path) -> dict:
    return json.loads((run / "summary.json").read_text(encoding="utf-8"))


def test_a_mock_run_is_marked_and_reusing_its_people_needs_mock(scenario, tmp_path, capsys):
    assert main(["run", scenario, "--mock", "--out", str(tmp_path / "runs")]) == 0
    run = only_dir(tmp_path / "runs")
    assert summary(run)["mock"] is True

    assert main(["run", scenario, "--public", str(run), "--out", str(tmp_path / "real")]) == 2
    assert "made with --mock" in capsys.readouterr().err
    assert not (tmp_path / "real").exists()  # refused before anything was written

    assert main(["run", scenario, "--mock", "--public", str(run), "--out", str(tmp_path / "again")]) == 0
    assert summary(only_dir(tmp_path / "again"))["mock"] is True
    assert main(["check", scenario, "--public", str(run)]) == 0  # estimating spends nothing


def test_a_mock_comparison_cannot_be_resumed_for_real(scenario, tmp_path, capsys):
    assert main(["compare", scenario, "--mock", "--out", str(tmp_path / "runs")]) == 0
    folder = only_dir(tmp_path / "runs")
    before = (folder / "comparison.md").read_text(encoding="utf-8")

    assert main(["compare", scenario, "--resume", str(folder)]) == 2
    assert "add --mock" in capsys.readouterr().err
    assert (folder / "comparison.md").read_text(encoding="utf-8") == before
    assert main(["compare", scenario, "--mock", "--resume", str(folder)]) == 0


def test_a_real_run_cannot_be_resumed_with_mock(scenario, tmp_path, capsys):
    assert main(["compare", scenario, "--mock", "--out", str(tmp_path / "runs")]) == 0
    folder = only_dir(tmp_path / "runs")
    for run in (folder / "baseline", folder / "A", folder / "B"):
        s = summary(run)
        del s["mock"]  # how a real run's summary looks
        (run / "summary.json").write_text(json.dumps(s), encoding="utf-8")

    assert main(["compare", scenario, "--mock", "--resume", str(folder)]) == 2
    assert "drop --mock" in capsys.readouterr().err


def test_diff_warns_when_only_one_run_is_synthetic(scenario, tmp_path, capsys):
    assert main(["compare", scenario, "--mock", "--out", str(tmp_path / "runs")]) == 0
    folder = only_dir(tmp_path / "runs")
    capsys.readouterr()
    assert main(["diff", str(folder / "A"), str(folder / "B")]) == 0
    assert "--mock" not in capsys.readouterr().out

    s = summary(folder / "A")
    del s["mock"]
    (folder / "A" / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    assert main(["diff", str(folder / "A"), str(folder / "B")]) == 0
    assert "Run B was made with --mock" in capsys.readouterr().out
