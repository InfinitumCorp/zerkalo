"""sweep --param audience: which segment should the message be aimed at?"""

import json

import pytest

from zerkalo.cli import main
from zerkalo.compare import variant_dir
from zerkalo.config import Premise
from zerkalo.sweep import parse_values, point, resolve_audiences

YAML = """name: x
proposition: Close the ring road
n_agents: 80
n_llm_agents: 6
rounds: 3
segments:
  - {name: Students, share: 0.5}
  - {name: Drivers / commuters, share: 0.5}
premise: {label: a, text: first message, inject_round: 1, reach: 0.4}
"""
SEGMENTS = ["Students", "Drivers / commuters"]


def test_each_expands_to_everyone_then_every_segment():
    assert resolve_audiences(parse_values("audience", "each"), SEGMENTS) == ["all", *SEGMENTS]


def test_names_are_matched_loosely_and_not_repeated():
    got = resolve_audiences(parse_values("audience", " students ,STUDENTS, All,drivers  /  commuters"), SEGMENTS)
    assert got == ["Students", "all", "Drivers / commuters"]


def test_a_segment_called_all_is_that_segment():
    assert resolve_audiences(["all"], ["All", "Others"]) == ["All"]


def test_each_with_a_segment_called_all_does_not_plan_two_runs_in_one_folder():
    # "audience-all" (whole public) and "audience-All" (the segment) are one folder on Windows and macOS.
    got = resolve_audiences(["each"], ["All", "Others"])
    assert got == ["All", "Others"]
    base = Premise(label="a", text="t")
    assert len({point(base, "audience", v).label.casefold() for v in got}) == len(got)


def test_a_segment_spelled_all_is_refused_rather_than_run_as_the_whole_public():
    # point() reads the text "all" as the whole public, so this segment's run would have targeted everyone.
    for values in (["all"], ["each"], ["Others", "ALL"]):
        with pytest.raises(ValueError, match="named exactly 'all'.*rename"):
            resolve_audiences(values, ["all", "Others"])
    assert resolve_audiences(["Others"], ["all", "Others"]) == ["Others"]


def test_unknown_segment_and_no_segments():
    with pytest.raises(ValueError, match="no segment named 'Cyclists'.*Students"):
        resolve_audiences(["Cyclists"], SEGMENTS)
    with pytest.raises(ValueError, match="needs `segments`"):
        resolve_audiences(["each"], [])


def test_every_segment_name_gets_its_own_portable_folder(tmp_path):
    base = Premise(label="a", text="t")
    names = ["A/B", "A\\B", "A:B", "A-B", "x" * 80, "x" * 80 + "y", "dots...", "CON"]
    labels = [point(base, "audience", n).label for n in names]
    assert len({x.casefold() for x in labels}) == len(names)
    for label in labels:
        variant_dir(tmp_path, label)  # raises for a name Windows would refuse
    assert point(base, "audience", "all").audience == []
    assert point(base, "audience", "A/B").audience == ["A/B"]


def run_sweep(tmp_path, *extra, text=YAML, out="o"):
    f = tmp_path / "s.yaml"
    f.write_text(text, encoding="utf-8")
    code = main(["sweep", str(f), "--param", "audience", "--values", "each", "--mock", "--out", str(tmp_path / out),
                 *extra])
    return code, tmp_path / out


def test_audience_sweep_end_to_end_and_resume(tmp_path, capsys):
    code, out = run_sweep(tmp_path)
    assert code == 0
    (folder,) = out.iterdir()
    data = json.loads((folder / "sweep.json").read_text(encoding="utf-8"))
    assert [p["value"] for p in data["points"]] == ["all", *SEGMENTS]
    assert data["best_value"] in ["all", *SEGMENTS]
    for p in data["points"]:
        summary = json.loads((folder / p["run"] / "summary.json").read_text(encoding="utf-8"))
        assert summary["premise"]["audience"] == ([] if p["value"] == "all" else [p["value"]])
    text = (folder / "sweep.md").read_text(encoding="utf-8")
    assert "`reach` is a share of the audience" in text and "| Students" in text
    capsys.readouterr()
    f = tmp_path / "s.yaml"
    assert main(["sweep", str(f), "--param", "audience", "--values", "each", "--mock", "--resume", str(folder)]) == 0
    assert "nothing left to run" in capsys.readouterr().out


def test_a_reused_public_brings_its_own_segments(tmp_path):
    code, out = run_sweep(tmp_path)
    assert code == 0
    (first,) = out.iterdir()
    bare = YAML.split("segments:")[0] + "premise: {label: a, text: other message, inject_round: 1}\n"
    for source, name in ((["--public", str(first / "baseline")], "p"),):
        code, again = run_sweep(tmp_path, *source, text=bare, out=name)
        assert code == 0
        (folder,) = again.iterdir()
        data = json.loads((folder / "sweep.json").read_text(encoding="utf-8"))
        assert sorted(p["value"] for p in data["points"]) == sorted(["all", *SEGMENTS])
        # and resuming it still knows the segments, without them in the scenario
        f = tmp_path / "s.yaml"
        assert main(["sweep", str(f), "--param", "audience", "--values", "each", "--mock",
                     "--resume", str(folder)]) == 0


def test_without_segments_it_stops_before_writing(tmp_path, capsys):
    code, out = run_sweep(tmp_path, text=YAML.split("segments:")[0] + "premise: {text: m}\n")
    assert code == 2 and not out.exists()
    assert "needs `segments`" in capsys.readouterr().err
