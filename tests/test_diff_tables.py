"""zerkalo diff on two compare folders or two sweep folders."""

import json
import shutil

import pytest

from zerkalo.cli import main
from zerkalo.diff import diff_tables, load_table

YAML = """name: x
proposition: Close the ring road
n_agents: 60
n_llm_agents: 6
rounds: 3
segments:
  - {name: Students, share: 0.5}
  - {name: Pensioners, share: 0.5}
premise: {label: a, text: first message, inject_round: 1, reach: 0.3}
variants:
  - {label: b, text: second message, inject_round: 1, reach: 0.9, stance: -0.9}
"""


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("difftables")
    f = tmp / "s.yaml"
    f.write_text(YAML, encoding="utf-8")
    assert main(["compare", str(f), "--mock", "--out", str(tmp / "c")]) == 0
    assert main(["sweep", str(f), "--mock", "--param", "reach", "--values", "0.1,0.5", "--out", str(tmp / "s")]) == 0
    (comparison,) = (tmp / "c").iterdir()
    (swept,) = (tmp / "s").iterdir()
    return comparison, swept


def edit(folder, name, change):
    path = folder / name
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_a_comparison_against_itself_differs_nowhere(made, capsys):
    comparison, _ = made
    assert main(["diff", str(comparison), str(comparison)]) == 0
    out = capsys.readouterr().out
    assert "| Variant | A | B | B − A | Rank A | Rank B |" in out
    assert "+0.0 points" in out and "warning" not in out
    assert "Best variant in both:" in out


def test_variants_match_by_label_and_changes_are_b_minus_a(made, tmp_path, capsys):
    comparison, _ = made
    other = tmp_path / "other"
    shutil.copytree(comparison, other)

    def change(d):
        d["variants"][0]["support_mean"] += 0.1
        d["variants"].append({"label": "new", "rank": 9, "support_mean": 0.5})
        d["best"] = "new"
        d["seeds"] = 3
    edit(other, "comparison.json", change)
    a, b = load_table(comparison), load_table(other)
    result = diff_tables(a, b)
    first = result["rows"][0]
    assert first["difference"] == pytest.approx(0.1)
    new = next(r for r in result["rows"] if r["name"] == "new")
    assert new["a"] is None and new["b"] == 0.5 and new["difference"] is None and new["rank_a"] is None
    assert any("seeds" in w for w in result["warnings"])
    assert main(["diff", str(comparison), str(other)]) == 0
    out = capsys.readouterr().out
    assert "+10.0 points" in out and "| new | — | 50% | — | — | 9 |" in out
    assert "in A, new in B" in out


def test_different_people_and_mock_are_warned(made, tmp_path):
    comparison, _ = made
    other = tmp_path / "other"
    shutil.copytree(comparison, other)
    for d in other.iterdir():
        if (d / "agents.json").is_file():
            agents = json.loads((d / "agents.json").read_text(encoding="utf-8"))
            agents[0]["initial_stance"] = agents[0]["initial_stance"] + 0.5
            (d / "agents.json").write_text(json.dumps(agents), encoding="utf-8")
            edit(d, "summary.json", lambda s: s.pop("mock", None))
    warnings = diff_tables(load_table(comparison), load_table(other))["warnings"]
    assert any("different people" in w for w in warnings)
    assert any("A was made with --mock" in w for w in warnings)


def test_sweeps_match_by_value(made, capsys):
    _, swept = made
    assert main(["diff", str(swept), str(swept), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "sweep" and result["param"] == "reach"
    assert [r["name"] for r in result["rows"]] == ["0.1", "0.5"]
    assert main(["diff", str(swept), str(swept)]) == 0
    out = capsys.readouterr().out
    assert "| baseline (no premise) |" in out and "Best reach value in both:" in out


def test_mixed_kinds_and_settings_are_refused(made, tmp_path, capsys):
    comparison, swept = made
    assert main(["diff", str(comparison), str(swept)]) == 2
    assert "cannot diff a compare folder with a sweep folder" in capsys.readouterr().err
    variant = next(d for d in comparison.iterdir() if (d / "summary.json").is_file())
    assert main(["diff", str(variant), str(comparison)]) == 2
    err = capsys.readouterr().err
    assert "cannot diff a single run with a compare folder" in err and "hint:" in err
    other = tmp_path / "other"
    shutil.copytree(swept, other)
    edit(other, "sweep.json", lambda d: d.update(param="stance"))
    assert main(["diff", str(swept), str(other)]) == 2
    assert "different settings" in capsys.readouterr().err


def test_a_stopped_or_damaged_table(made, tmp_path, capsys):
    comparison, _ = made
    other = tmp_path / "other"
    shutil.copytree(comparison, other)
    edit(other, "comparison.json", lambda d: d.update(missing=["zz"]))
    assert main(["diff", str(comparison), str(other)]) == 0
    assert "B was stopped before it finished zz" in capsys.readouterr().out
    edit(other, "comparison.json", lambda d: d.update(variants={"no": 1}))
    assert main(["diff", str(comparison), str(other)]) == 2
    assert "variants must be a list" in capsys.readouterr().err


def test_segment_shifts_are_lined_up_per_variant(made, tmp_path, capsys):
    comparison, _ = made
    other = tmp_path / "other"
    shutil.copytree(comparison, other)
    first = json.loads((comparison / "comparison.json").read_text(encoding="utf-8"))["variants"][0]
    assert set(first["segment_shifts"]) == {"Students", "Pensioners"}

    def change(d):
        d["variants"][0]["segment_shifts"]["Students"] += 0.25
        d["variants"][0]["segment_shifts"]["New"] = 0.1
        d["variants"][1]["segment_shifts"] = "damaged"
    edit(other, "comparison.json", change)
    result = diff_tables(load_table(comparison), load_table(other))
    row = result["rows"][0]
    students = next(s for s in row["segment_shifts"] if s["segment"] == "Students")
    assert students["difference"] == pytest.approx(0.25)
    new = next(s for s in row["segment_shifts"] if s["segment"] == "New")
    assert new["a"] is None and new["difference"] is None
    second = result["rows"][1]
    assert all(s["b"] is None for s in second["segment_shifts"])
    assert main(["diff", str(comparison), str(other)]) == 0
    out = capsys.readouterr().out
    assert "## By segment" in out and "| Variant | Segment | A | B | B − A |" in out
    assert f"| {first['label']} | Students |" in out and "+0.25 |" in out
    assert f"| {first['label']} | New | — | +0.10 | — |" in out


def test_sweep_diff_has_no_segment_section(made, capsys):
    _, swept = made
    assert main(["diff", str(swept), str(swept)]) == 0
    assert "By segment" not in capsys.readouterr().out
