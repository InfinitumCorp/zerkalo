"""A compare or sweep stopped part-way still summarises the runs that finished."""

import asyncio
import json

import pytest

from zerkalo import cli, compare as compare_mod, sweep as sweep_mod
from zerkalo.cli import main
from zerkalo.llm import MockLLM, ZerkaloLLMError

YAML = ("name: x\nproposition: y\nn_agents: 30\nn_llm_agents: 5\nrounds: 3\n"
        "premise:\n  label: a\n  text: first\nvariants:\n  - label: b\n    text: second\n")


def stop_after(monkeypatch, module, finished: int, error: BaseException):
    """Let ``finished`` simulations through, then raise ``error``."""
    real, count = module.run_seeds, [0]

    async def limited(*a, **k):
        if count[0] == finished:
            raise error
        count[0] += 1
        return await real(*a, **k)

    monkeypatch.setattr(module, "run_seeds", limited)


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "make_llm", lambda *a, **k: MockLLM())
    f = tmp_path / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    return str(f)


def only_folder(base):
    (folder,) = base.iterdir()
    return folder


@pytest.mark.parametrize("error, code", [(ZerkaloLLMError("quota"), 1), (KeyboardInterrupt(), 130),
                                         (OSError(28, "No space left on device"), 1)])
def test_stopped_compare_keeps_a_table_of_what_finished(scenario, tmp_path, monkeypatch, capsys, error, code):
    stop_after(monkeypatch, compare_mod, 2, error)  # baseline and a finish, b does not
    assert main(["compare", scenario, "--out", str(tmp_path / "o")]) == code
    out = only_folder(tmp_path / "o")
    text = (out / "comparison.md").read_text(encoding="utf-8")
    assert text.startswith("# Zerkalo") and "**Incomplete:**" in text and "finished: b." in text
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert data["missing"] == ["b"] and sorted(v["label"] for v in data["variants"]) == ["a", "baseline"]
    assert "partial comparison" in capsys.readouterr().err


def test_cancelled_compare_still_writes_and_stays_cancelled(scenario, tmp_path, monkeypatch):
    # Ctrl+C inside asyncio.run arrives as CancelledError in the running coroutine.
    from zerkalo.config import load_scenario

    stop_after(monkeypatch, compare_mod, 1, asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(compare_mod.compare(load_scenario(scenario), MockLLM(), tmp_path))
    assert json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))["missing"] == ["a", "b"]


def test_finished_compare_is_not_marked_incomplete(scenario, tmp_path):
    assert main(["compare", scenario, "--out", str(tmp_path / "o")]) == 0
    out = only_folder(tmp_path / "o")
    assert "Incomplete" not in (out / "comparison.md").read_text(encoding="utf-8")
    assert "missing" not in json.loads((out / "comparison.json").read_text(encoding="utf-8"))


def test_stopped_sweep_keeps_the_points_that_finished(scenario, tmp_path, monkeypatch, capsys):
    stop_after(monkeypatch, sweep_mod, 3, ZerkaloLLMError("quota"))  # baseline + two of three values
    argv = ["sweep", scenario, "--param", "reach", "--values", "0.1,0.2,0.3", "--out", str(tmp_path / "o")]
    assert main(argv) == 1
    out = only_folder(tmp_path / "o")
    data = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert [p["value"] for p in data["points"]] == [0.1, 0.2] and data["missing"] == [0.3]
    assert "**Incomplete:**" in (out / "sweep.md").read_text(encoding="utf-8")
    assert "partial sweep" in capsys.readouterr().err


def test_sweep_stopped_before_any_value_writes_no_curve(scenario, tmp_path, monkeypatch, capsys):
    stop_after(monkeypatch, sweep_mod, 1, ZerkaloLLMError("quota"))  # only the baseline
    assert main(["sweep", scenario, "--param", "reach", "--values", "0.1", "--out", str(tmp_path / "o")]) == 1
    assert not (only_folder(tmp_path / "o") / "sweep.md").exists()
    assert "partial" not in capsys.readouterr().err
