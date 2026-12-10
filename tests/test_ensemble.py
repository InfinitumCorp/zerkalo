import asyncio
import json
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.compare import compare, rank, table
from zerkalo.config import load_scenario
from zerkalo.ensemble import MAX_SEEDS, mean_support, paired, run_seeds, supports
from zerkalo.llm import MockLLM
from zerkalo.simulation import Simulation

EXAMPLE = Path(__file__).parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml"


def small():
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 80, 6, 5
    return sc


def run(coro):
    return asyncio.run(coro)


def test_one_seed_is_the_ordinary_run():
    plain = run(Simulation(small(), MockLLM()).run())
    res = run(run_seeds(Simulation(small(), MockLLM()), 1))
    assert res.timeline == plain.timeline
    assert res.replicates == []
    assert "ensemble" not in res.summary()


def test_first_seed_matches_plain_run_and_replays_start_from_the_untouched_public():
    sc = small()
    res = run(run_seeds(Simulation(sc, MockLLM()), 3))
    plain = run(Simulation(sc, MockLLM()).run())
    assert res.timeline == plain.timeline
    assert [r["run_seed"] for r in res.replicates] == [sc.random_seed + 1, sc.random_seed + 2]
    # A replay that began from the first run's final opinions would report them as its baseline.
    assert all(r["baseline_support"] == plain.summary()["baseline_support"] for r in res.replicates)
    # And each replay equals a fresh run with that seed.
    sim = Simulation(sc, MockLLM())
    fresh = run(sim.run(run_seed=sc.random_seed + 2))
    assert res.replicates[1]["final_support"] == fresh.summary()["final_support"]
    assert res.replicates[1]["segments"] == fresh.summary()["segments"]


def test_different_seeds_give_different_runs():
    sc = small()
    a = run(Simulation(sc, MockLLM()).run())
    b = run(Simulation(sc, MockLLM()).run(run_seed=sc.random_seed + 1))
    assert a.timeline[0] == b.timeline[0]  # same public
    assert a.timeline != b.timeline


def test_ensemble_summary_and_replicates_file(tmp_path):
    res = run(run_seeds(Simulation(small(), MockLLM()), 4))
    en = res.summary()["ensemble"]
    sup = supports(res)
    assert en["seeds"] == 4 == len(en["runs"]) == len(sup)
    assert en["final_support_min"] == min(sup) and en["final_support_max"] == max(sup)
    assert en["final_support_mean"] == pytest.approx(sum(sup) / 4, abs=1e-4)
    out = res.save(tmp_path / "r")
    reps = json.loads((out / "replicates.json").read_text(encoding="utf-8"))
    assert [r["final_support"] for r in reps] == sup
    assert all("ensemble" not in r for r in reps)


def test_single_run_writes_no_replicates_file(tmp_path):
    out = run(Simulation(small(), MockLLM()).run()).save(tmp_path / "r")
    assert not (out / "replicates.json").exists()


@pytest.mark.parametrize("seeds", [0, -1, MAX_SEEDS + 1])
def test_seed_count_is_bounded(seeds, tmp_path):
    with pytest.raises(ValueError, match="seeds"):
        run(run_seeds(Simulation(small(), MockLLM()), seeds))
    with pytest.raises(ValueError, match="seeds"):
        run(compare(small(), MockLLM(), tmp_path, seeds=seeds))
    assert not list(tmp_path.glob("*/summary.json"))


def test_paired_difference_and_wins():
    sc = small()
    base = Simulation(sc, MockLLM())
    run(base.setup())
    with_premise = run(run_seeds(base.fork(sc.premise), 3))
    baseline = run(run_seeds(base.fork(None), 3))
    diff, wins, n = paired(with_premise, baseline, "increase")
    assert n == 3
    assert diff == pytest.approx(mean_support(with_premise) - mean_support(baseline))
    assert wins == sum(a > b for a, b in zip(supports(with_premise), supports(baseline)))
    _, losses, _ = paired(with_premise, baseline, "decrease")
    assert wins + losses <= 3


def test_compare_with_seeds_ranks_by_mean_and_shows_spread(tmp_path):
    sc = small()
    results = run(compare(sc, MockLLM(), tmp_path, seeds=3))
    ranked = rank(sc, results)
    means = [mean_support(r) for r in ranked]
    assert means == sorted(means, reverse=True)
    md = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert "| Support (mean) | Range | vs baseline | Wins |" in md
    assert "replayed on 3 seeds" in md
    header = next(line for line in md.splitlines() if line.startswith("| Rank"))
    for line in md.split("## By segment")[0].splitlines():
        if line.startswith("|"):
            assert line.count("|") == header.count("|")
    assert (tmp_path / "baseline" / "replicates.json").is_file()


def test_compare_table_without_seeds_keeps_its_columns(tmp_path):
    sc = small()
    results = run(compare(sc, MockLLM(), tmp_path))
    md = table(sc, results)
    assert "| Rank | Variant | Support | Δ | Oppose | Exposure | Polarization | Premise |" in md
    assert "seeds" not in md


def test_cli_run_and_compare_accept_seeds(tmp_path, capsys):
    assert main(["run", str(EXAMPLE), "--mock", "--rounds", "3", "--seeds", "2", "--out", str(tmp_path / "a")]) == 0
    assert "Across 2 seeds" in capsys.readouterr().out
    run_folder = next((tmp_path / "a").iterdir())
    assert (run_folder / "replicates.json").is_file()
    assert main(["compare", str(EXAMPLE), "--mock", "--rounds", "3", "--seeds", "2", "--out", str(tmp_path / "b")]) == 0
    assert "Wins" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["0", "-2", "1.5", str(MAX_SEEDS + 1)])
def test_cli_rejects_bad_seed_counts(bad, tmp_path):
    with pytest.raises(SystemExit):
        main(["run", str(EXAMPLE), "--mock", f"--seeds={bad}", "--out", str(tmp_path)])
