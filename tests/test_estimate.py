import asyncio
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.compare import compare
from zerkalo.config import load_scenario
from zerkalo.ensemble import run_seeds
from zerkalo.estimate import estimate
from zerkalo.llm import MockLLM
from zerkalo.report import generate
from zerkalo.simulation import Simulation
from zerkalo.sweep import sweep

EXAMPLE = Path(__file__).parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml"


def scenario():
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 200, 40, 10
    return sc


def calls(coro_for_llm):
    llm = MockLLM()
    asyncio.run(coro_for_llm(llm))
    return llm.usage.calls


def test_setup_calls_are_exact():
    sc = scenario()
    llm = MockLLM()
    asyncio.run(Simulation(sc, llm).setup())
    assert llm.usage.calls == estimate(sc).setup


@pytest.mark.parametrize("seeds", [1, 3])
def test_run_estimate_is_close_to_actual(seeds, tmp_path):
    sc = scenario()

    async def go(llm):
        res = await run_seeds(Simulation(sc, llm), seeds)
        await generate(res.save(tmp_path / "r"), llm)

    assert calls(go) == pytest.approx(estimate(sc).run(seeds), rel=0.15)


def test_compare_and_sweep_estimates_are_close_to_actual(tmp_path):
    sc = scenario()
    e = estimate(sc)
    got = calls(lambda llm: compare(sc, llm, tmp_path / "c"))
    assert got == pytest.approx(e.compare(len(sc.all_premises())), rel=0.15)
    got = calls(lambda llm: sweep(sc, llm, tmp_path / "s", "reach", [0.1, 0.3]))
    assert got == pytest.approx(e.sweep(2), rel=0.15)


def test_no_llm_agents_costs_only_the_world():
    sc = scenario()
    sc.n_llm_agents = 0
    e = estimate(sc)
    assert (e.setup, e.agent_per_run) == (1, 0)


def test_zero_share_segments_do_not_divide_by_zero():
    sc = scenario()
    for s in sc.segments:
        s.share = 0
    assert estimate(sc).setup > 1


def test_check_command_makes_no_model_calls_and_needs_no_credentials(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("zerkalo.cli.make_llm", lambda *a, **k: pytest.fail("check must not build a model client"))
    assert main(["check", str(EXAMPLE), "--seeds", "3"]) == 0
    out = capsys.readouterr().out
    assert "premises   A, B, C" in out and "on 3 seeds" in out and "compare --report" in out


def test_check_reports_a_missing_seed_file(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text("name: x\nproposition: y\nseed_files: [nope.md]\n", encoding="utf-8")
    assert main(["check", str(f)]) == 2
    assert "nope.md" in capsys.readouterr().err


def test_check_fails_on_labels_compare_would_refuse(tmp_path, capsys):
    f = tmp_path / "s.yaml"
    f.write_text("name: x\nproposition: y\nvariants:\n  - {label: a, text: one}\n  - {label: A, text: two}\n",
                 encoding="utf-8")
    assert main(["check", str(f)]) == 2
    captured = capsys.readouterr()
    assert "unique" in captured.err and "compare " not in captured.out


def test_estimate_for_a_reused_public(tmp_path, capsys, monkeypatch):
    from zerkalo.public import load_public

    sc = scenario()
    first = asyncio.run(Simulation(sc, MockLLM()).run()).save(tmp_path / "first")
    public = load_public(first)
    e = estimate(sc, public)
    assert e.setup == 0
    got = calls(lambda llm: compare(sc, llm, tmp_path / "c", public=public))
    assert got == pytest.approx(e.compare(len(sc.all_premises())), rel=0.15)

    monkeypatch.setattr("zerkalo.cli.make_llm", lambda *a, **k: pytest.fail("check must not build a model client"))
    assert main(["check", str(EXAMPLE), "--public", str(first)]) == 0
    out = capsys.readouterr().out
    assert "200 agents (40 LLM-driven) reused" in out
    assert main(["check", str(EXAMPLE), "--public", str(tmp_path / "nowhere")]) == 2


def test_check_json_matches_the_text_estimates(tmp_path, capsys, monkeypatch):
    import json

    monkeypatch.setattr("zerkalo.cli.make_llm", lambda *a, **k: pytest.fail("check must not build a model client"))
    assert main(["check", str(EXAMPLE), "--seeds", "2"]) == 0
    text = capsys.readouterr().out
    assert main(["check", str(EXAMPLE), "--seeds", "2", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["ok"] and got["problems"] == [] and got["seeds"] == 2 and not got["public_reused"]
    assert [p["label"] for p in got["premises"]] == ["A", "B", "C"]
    c = got["estimated_calls"]
    assert f"run                ~{c['run']:,}" in text and f"compare            ~{c['compare']:,}" in text
    assert f"compare --report   ~{c['compare_report']:,}" in text
    assert f"~{c['sweep_per_value']:,} (plus ~{c['sweep_once']:,} once)" in text

    f = tmp_path / "s.yaml"
    f.write_text("name: x\nproposition: y\nvariants:\n  - {label: a, text: one}\n  - {label: A, text: two}\n",
                 encoding="utf-8")
    assert main(["check", str(f), "--json"]) == 2
    captured = capsys.readouterr()
    got = json.loads(captured.out)
    assert not got["ok"] and "unique" in got["problems"][0] and "compare" not in got["estimated_calls"]
    assert "unique" in captured.err
