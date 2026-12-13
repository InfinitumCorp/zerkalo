import asyncio
import json
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.config import load_scenario
from zerkalo.llm import MockLLM
from zerkalo.resume import load_result
from zerkalo.sweep import MAX_VALUES, check_sweep, parse_values, pick_premise, point, sweep

EXAMPLE = Path(__file__).parents[1] / "examples" / "weekend-pedestrian" / "scenario.yaml"


def small():
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 80, 6, 5
    return sc


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("param,text,expected", [
    ("reach", "0.05,0.1,0.2", [0.05, 0.1, 0.2]),
    ("reach", " 0.2 , 0.1 ,0.2,", [0.2, 0.1]),
    ("reach", "0:0.3:0.1", [0.0, 0.1, 0.2, 0.3]),
    ("reach", "0:0.25:0.1,1", [0.0, 0.1, 0.2, 1.0]),
    ("stance", "-1:1:0.5", [-1.0, -0.5, 0.0, 0.5, 1.0]),
    ("stance", "-0.0,0", [0.0]),
    ("inject_round", "1:5:2", [1, 3, 5]),
    ("inject_round", "4", [4]),
    ("reach", "0.1,0.10000000001", [0.1]),  # would be two runs writing one folder
    ("reach", "0.30000000000000004,0.3", [0.3]),
])
def test_parse_values(param, text, expected):
    assert parse_values(param, text) == expected


@pytest.mark.parametrize("param,text,message", [
    ("reach", "1.5", "within 0 to 1"),
    ("reach", "-0.1", "within 0 to 1"),
    ("stance", "2", "within -1 to 1"),
    ("stance", "nan", "expected a number"),
    ("reach", "inf", "expected a number"),
    ("reach", "lots", "expected a number"),
    ("inject_round", "0", "1 or more"),
    ("inject_round", "2.5", "whole number"),
    ("reach", "", "no sweep values"),
    ("reach", ",,", "no sweep values"),
    ("reach", "0:1", "start:stop:step"),
    ("reach", "0:1:0", "step must be above 0"),
    ("reach", "1:0:0.1", "stop is below start"),
    ("reach", "0:1:0.001", "too many values"),
    ("reach", "0:1:1e-320", "too many values"),
    ("inject_round", "1:1000000000:1", "too many values"),
    ("inject_round", "1:40:1,41:80:1", "too many sweep values"),
    ("volume", "1", "unknown sweep parameter"),
])
def test_parse_values_rejects(param, text, message):
    with pytest.raises(ValueError, match=message):
        parse_values(param, text)


def test_parse_values_allows_exactly_the_cap():
    assert len(parse_values("inject_round", f"1:{MAX_VALUES}:1")) == MAX_VALUES


def test_pick_premise_by_label_ignoring_case():
    sc = small()
    assert pick_premise(sc).label == "A"
    assert pick_premise(sc, "b").label == "B"
    with pytest.raises(ValueError, match="have: A, B, C"):
        pick_premise(sc, "Z")
    sc.premise, sc.variants = None, []
    with pytest.raises(ValueError, match="no premise"):
        pick_premise(sc)


def test_point_changes_only_the_swept_setting():
    p = pick_premise(small())
    q = point(p, "reach", 0.4)
    assert q.label == "reach-0.4" and q.reach == 0.4
    assert q.model_dump(exclude={"label", "reach"}) == p.model_dump(exclude={"label", "reach"})
    assert p.label == "A"


def test_late_injection_is_refused():
    sc = small()
    with pytest.raises(ValueError, match="after the last round"):
        check_sweep(sc, "inject_round", [2, 6])
    sc.premise.inject_round = 9
    with pytest.raises(ValueError, match="same result"):
        check_sweep(sc, "reach", [0.1])
    check_sweep(sc, "inject_round", [2])  # sweeping the injection round itself overrides it


def test_sweep_writes_a_paired_response_curve(tmp_path):
    sc = small()
    result = run(sweep(sc, MockLLM(), tmp_path, "reach", [0.0, 0.5]))
    assert [p["value"] for p in result["points"]] == [0.0, 0.5]
    none, wide = result["points"]
    # Reach 0: nobody follows the source and an unengaged premise never trends.
    assert none["exposure"] == 0 and wide["exposure"] > 0
    assert none["vs_baseline"] == pytest.approx(none["support_mean"] - result["baseline_support_mean"], abs=1e-4)
    assert result["best_value"] in (0.0, 0.5)
    assert json.loads((tmp_path / "sweep.json").read_text(encoding="utf-8")) == result
    md = (tmp_path / "sweep.md").read_text(encoding="utf-8")
    assert "| reach | Support | vs baseline (points) | Oppose | Exposure |" in md
    for name in ("baseline", "reach-0", "reach-0.5"):
        assert (tmp_path / name / "summary.json").is_file()


def test_best_value_follows_the_goal_and_ties_go_to_the_first(tmp_path):
    sc = small()
    up = run(sweep(sc, MockLLM(), tmp_path / "up", "stance", [-1.0, 1.0]))
    sc.goal = "decrease"
    down = run(sweep(sc, MockLLM(), tmp_path / "down", "stance", [-1.0, 1.0]))
    means = [p["support_mean"] for p in up["points"]]
    assert means == [p["support_mean"] for p in down["points"]]
    if means[0] != means[1]:
        assert {up["best_value"], down["best_value"]} == {-1.0, 1.0}
    sc.premise.reach = 0.0  # no one sees it: every stance gives the same outcome
    flat = run(sweep(sc, MockLLM(), tmp_path / "flat", "stance", [-1.0, 1.0]))
    assert flat["points"][0]["support_mean"] == flat["points"][1]["support_mean"]
    assert flat["best_value"] == -1.0


def test_sweep_with_seeds_shows_range_and_wins(tmp_path):
    result = run(sweep(small(), MockLLM(), tmp_path, "reach", [0.3], seeds=3))
    p = result["points"][0]
    assert result["seeds"] == p["seeds"] == 3
    assert p["support_min"] <= p["support_mean"] <= p["support_max"]
    md = (tmp_path / "sweep.md").read_text(encoding="utf-8")
    assert "| Range |" in md and f"| {p['wins']}/3 |" in md


def test_cli_sweep_negative_values_without_equals_sign(tmp_path, capsys):
    assert main(["sweep", str(EXAMPLE), "--mock", "--rounds", "3", "--param", "stance",
                 "--values", "-0.5,0.5", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Best stance:" in out and "stance--0.5" in out


@pytest.mark.parametrize("extra,message", [
    (["--param", "reach", "--values", "7"], "within 0 to 1"),
    (["--param", "reach", "--values", "0.1", "--premise", "Z"], "no premise labelled"),
    (["--param", "inject_round", "--values", "9", "--rounds", "3"], "after the last round"),
])
def test_cli_sweep_errors_before_writing_anything(extra, message, tmp_path, capsys):
    out = tmp_path / "runs"
    assert main(["sweep", str(EXAMPLE), "--mock", "--out", str(out), *extra]) == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_report_on_a_sweep_folder_points_at_its_runs(tmp_path, capsys):
    assert main(["sweep", str(EXAMPLE), "--mock", "--rounds", "3", "--param", "reach", "--values", "0.2",
                 "--out", str(tmp_path)]) == 0
    folder = next(tmp_path.glob("*-sweep"))
    capsys.readouterr()
    assert main(["report", str(folder), "--mock"]) == 2
    assert "is a sweep folder" in capsys.readouterr().err
    assert main(["report", str(folder / "reach-0.2"), "--mock"]) == 0


def test_sweep_reports_how_many_passed_the_message_on(tmp_path):
    sc = small()
    sc.n_agents, sc.rounds = 300, 8
    sc.all_premises()[0].stance = 0.3  # close enough to the public that people repost it
    result = run(sweep(sc, MockLLM(), tmp_path, "reach", [0.0, 0.8]))
    nobody, many = result["points"]
    assert nobody["sharers"] == nobody["shares"] == nobody["depth"] == 0
    assert many["sharers"] > 0 and many["shares"] >= many["sharers"] and many["depth"] >= 1
    text = (tmp_path / "sweep.md").read_text(encoding="utf-8")
    assert "| Exposure | Sharers |" in text


@pytest.mark.parametrize("name", ["baseline", "reach-0.2"])
def test_finished_run_with_more_seeds_than_asked_is_refused_before_running(name, tmp_path):
    sc = small()
    run(sweep(sc, MockLLM(), tmp_path / "first", "reach", [0.2], seeds=2))
    done = {name: load_result(sc, tmp_path / "first" / name)}
    calls = []

    class Counting(MockLLM):
        async def structured(self, *a, **k):
            calls.append(1)
            return await super().structured(*a, **k)

        async def text(self, *a, **k):
            calls.append(1)
            return await super().text(*a, **k)

    with pytest.raises(ValueError, match="more than 1"):
        run(sweep(sc, Counting(), tmp_path / "second", "reach", [0.2], seeds=1, done=done))
    assert not calls and not (tmp_path / "second").exists()
    # A saved run this sweep does not use is no reason to refuse it.
    result = run(sweep(sc, MockLLM(), tmp_path / "third", "reach", [0.4], seeds=1,
                       done={"reach-0.2": load_result(sc, tmp_path / "first" / "reach-0.2")}))
    assert [p["seeds"] for p in result["points"]] == [1]
