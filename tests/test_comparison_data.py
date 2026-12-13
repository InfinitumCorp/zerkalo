"""comparison.json and the per-segment table."""

import asyncio
import json

import pytest

from zerkalo.compare import compare, segment_shifts, segment_table, table
from zerkalo.config import Premise, load_scenario
from zerkalo.llm import MockLLM

EXAMPLE = "examples/weekend-pedestrian/scenario.yaml"


def _scenario(goal="increase"):
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds, sc.goal = 40, 4, 4, goal
    return sc


@pytest.fixture(scope="module")
def compared(tmp_path_factory):
    out = tmp_path_factory.mktemp("cmp")
    sc = _scenario()
    results = asyncio.run(compare(sc, MockLLM(), out, seeds=2))
    return sc, results, out


def test_comparison_json_matches_the_runs(compared):
    sc, results, out = compared
    data = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert data["seeds"] == 2 and data["best"] == data["variants"][0]["label"]
    assert [v["rank"] for v in data["variants"]] == list(range(1, len(results) + 1))
    means = [v["support_mean"] for v in data["variants"]]
    assert means == sorted(means, reverse=True)
    by_label = {v["label"]: v for v in data["variants"]}
    base = by_label["baseline"]
    assert base["premise"] is None and "vs_baseline" not in base and "spread" not in base
    other = next(v for k, v in by_label.items() if k != "baseline")
    assert {"vs_baseline", "wins", "spread", "segment_shifts"} <= other.keys()


def test_segment_shifts_average_every_seed(compared):
    _, results, _ = compared
    r = results[1]
    summaries = [r.summary(), *r.replicates]
    for name, shift in segment_shifts(r).items():
        expected = sum(s["segments"][name]["final"] - s["segments"][name]["initial"] for s in summaries) / 2
        assert shift == pytest.approx(expected, abs=1e-4)


def test_segment_table_has_a_row_per_segment_and_a_column_per_variant(compared):
    sc, results, out = compared
    md = (out / "comparison.md").read_text(encoding="utf-8")
    section = md.split("## By segment")[1]
    rows = [l for l in section.splitlines() if l.startswith("|")]
    assert len(rows) == 2 + len(segment_shifts(results[0]))
    assert all(l.count("|") == len(results) + 2 for l in rows)


def test_star_follows_the_goal_and_skips_ties(compared, monkeypatch):
    _, results, _ = compared
    import zerkalo.compare as c

    shifts = {id(r): {"up": 0.1 * i, "tie": 0.5} for i, r in enumerate(results)}
    monkeypatch.setattr(c, "segment_shifts", lambda r: shifts[id(r)])
    for goal, best in (("increase", f"+{0.1 * (len(results) - 1):.2f}"), ("decrease", "+0.00")):
        md = segment_table(_scenario(goal), results)
        up = next(l for l in md.splitlines() if l.startswith("| up"))
        assert f"{best} ★" in up and up.count("★") == 1
        assert "★" not in next(l for l in md.splitlines() if l.startswith("| tie"))


def test_single_result_has_no_segment_table(compared):
    sc, results, _ = compared
    assert "By segment" not in table(sc, results[:1])


def test_label_comparison_json_is_reserved(tmp_path):
    sc = _scenario()
    sc.premise = Premise(label="comparison.JSON", text="one")
    with pytest.raises(ValueError, match="reserved"):
        asyncio.run(compare(sc, MockLLM(), tmp_path))


def test_finished_variant_with_more_seeds_than_asked_is_refused_before_running(compared, tmp_path):
    sc, results, _ = compared
    done = {("baseline" if r.premise is None else r.premise.label): r for r in results}
    calls = []

    class Counting(MockLLM):
        async def structured(self, *a, **k):
            calls.append(1)
            return await super().structured(*a, **k)

        async def text(self, *a, **k):
            calls.append(1)
            return await super().text(*a, **k)

    with pytest.raises(ValueError, match="more than 1"):
        asyncio.run(compare(sc, Counting(), tmp_path, seeds=1, done=done))
    assert not calls and not any(tmp_path.iterdir())
