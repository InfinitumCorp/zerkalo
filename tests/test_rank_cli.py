"""`zerkalo rank`: drafts from a file, scored with the published For You value model."""

import json

import pytest

from zerkalo.cli import main
from zerkalo.feed_rank import FOR_YOU_WEIGHTS, load_drafts, score_candidates

DRAFTS = [
    {"id": "calm", "author": "city", "text": "We fix the crossing before term starts.",
     "predictions": {"favorite": 0.12, "reply": 0.02, "dwell": 0.4}},
    {"id": "angry", "author": "city", "predictions": {"favorite": 0.2, "reply": 0.08, "report": 0.004}},
    {"label": "oon", "author": "other", "in_network": False, "predictions": {"favorite": 0.1, "retweet": 0.05}},
]


def _write(tmp_path, data, name="drafts.json"):
    f = tmp_path / name
    f.write_text(json.dumps(data), encoding="utf-8")
    return f


def test_json_ranking_matches_the_library(tmp_path, capsys):
    f = _write(tmp_path, DRAFTS)
    assert main(["rank", str(f), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    expected = score_candidates(json.loads(json.dumps(DRAFTS)))
    assert [d.get("id") or d.get("label") for d in out["drafts"]] == [d.get("id") or d.get("label") for d in expected]
    assert [d["score"] for d in out["drafts"]] == [d["score"] for d in expected]
    assert [d["rank"] for d in out["drafts"]] == [1, 2, 3]
    assert {d["draft"] for d in out["drafts"]} == {1, 2, 3}  # input position, not leaked internals
    assert out["weights_overridden"] == []
    angry = next(d for d in out["drafts"] if d.get("id") == "angry")
    assert angry["top_terms"][0]["name"] == "report"  # the head that moved the score most


def test_text_output_names_drafts_and_terms(tmp_path, capsys):
    f = _write(tmp_path, DRAFTS)
    assert main(["rank", str(f), "--author-diversity"]) == 0
    out = capsys.readouterr().out
    assert "3 draft(s) ranked" in out
    assert "calm — We fix the crossing" in out and "oon" in out
    assert "after diversity" in out  # the second draft by "city" is damped


def test_yaml_with_weight_overrides(tmp_path, capsys):
    f = tmp_path / "drafts.yaml"
    f.write_text("weights:\n  favorite: 10\ndrafts:\n  - id: a\n    predictions: {favorite: 0.5}\n"
                 "  - id: b\n    predictions: {reply: 0.5}\n", encoding="utf-8")
    drafts, weights, overridden = load_drafts(f)
    assert overridden == ["favorite"] and weights["favorite"] == 10 and weights["reply"] == FOR_YOU_WEIGHTS["reply"]
    assert main(["rank", str(f), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [d["id"] for d in out["drafts"]] == ["a", "b"]  # 5.0 beats 2.5 only with the override
    assert out["weights_overridden"] == ["favorite"]


@pytest.mark.parametrize("data, message", [
    ([], "no drafts"),
    ({"posts": []}, "unknown top-level name"),
    ([{"predictions": {"favourite": 0.1}}], "draft 1: unknown prediction name: favourite"),
    ([{"predictions": {}}], "needs `predictions`"),
    ([{"predictions": {"favorite": "lots"}}], "must be a number"),
    ([{"predictions": {"favorite": True}}], "must be a number"),
    ([{"in_network": None, "predictions": {"favorite": 0.1}}], "in_network must be true or false"),
    ([{"in_network": "no", "predictions": {"favorite": 0.1}}], "in_network must be true or false"),
    ({"drafts": [{"predictions": {"favorite": 0.1}}], "weights": {"likes": 1}}, "unknown weight name: likes"),
    ({"drafts": [{"predictions": {"favorite": 0.1}}], "weights": [1]}, "weights must be a mapping"),
    ("just text", "must hold a list of drafts"),
    ([{"predictions": {"favorite": 30}}], "favorite is a probability and must be between 0 and 1, got 30 (write 30% as 0.3)"),
    ([{"predictions": {"report": -0.01}}], "report is a probability and must be between 0 and 1"),
    ([{"predictions": {"dwell_time": -4}}], "dwell_time is seconds and must be >= 0"),
    ([{"predictions": {"favorite": 0.1, "quoted_vqv_eligible": "false"}}], "quoted_vqv_eligible must be true or false"),
    ({"drafts": [{"predictions": {"favorite": 0.1}}], "weights": {"unexplored_out_of_network": "no"}},
     "unexplored_out_of_network must be true or false"),
])
def test_malformed_drafts_are_refused(tmp_path, capsys, data, message):
    f = _write(tmp_path, data)
    assert main(["rank", str(f)]) == 2
    captured = capsys.readouterr()
    assert message in captured.err and captured.out == ""


def test_zero_and_one_read_as_flags(tmp_path, capsys):
    f = _write(tmp_path, [{"in_network": 0, "predictions": {"favorite": 0.1}}])
    assert main(["rank", str(f), "--json", "--oon-weight", "0.5"]) == 0
    d = json.loads(capsys.readouterr().out)["drafts"][0]
    assert d["score"] == pytest.approx(d["weighted"] * 0.5)


def test_missing_file_and_folder(tmp_path, capsys):
    assert main(["rank", str(tmp_path / "nope.json")]) == 2
    assert "drafts file not found" in capsys.readouterr().err
    assert main(["rank", str(tmp_path)]) == 2
    assert "it is a folder" in capsys.readouterr().err


def test_bad_yaml_is_a_clear_error(tmp_path, capsys):
    f = tmp_path / "d.yaml"
    f.write_text("drafts: [unclosed", encoding="utf-8")
    assert main(["rank", str(f)]) == 2
    assert "not valid JSON or YAML" in capsys.readouterr().err


@pytest.mark.parametrize("flag, value", [("--diversity-floor", "1.5"), ("--diversity-decay", "-0.1"),
                                         ("--oon-weight", "nan"), ("--oon-weight", "inf")])
def test_out_of_range_settings_are_refused(tmp_path, flag, value):
    f = _write(tmp_path, DRAFTS)
    with pytest.raises(SystemExit) as e:
        main(["rank", str(f), flag, value])
    assert e.value.code == 2


def test_durations_may_exceed_one_and_bounds_are_inclusive(tmp_path, capsys):
    f = _write(tmp_path, [{"predictions": {"favorite": 1, "report": 0, "dwell_time": 42.5,
                                           "quoted_vqv_eligible": 1}}],)
    assert main(["rank", str(f), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["drafts"][0]["score"] > 0
