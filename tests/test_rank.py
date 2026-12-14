"""`zerkalo rank`: drafts file in, ordered scores out."""

import json
from pathlib import Path

import pytest

from zerkalo.cli import main
from zerkalo.feed_rank import score_candidates
from zerkalo.rank import MAX_BYTES, load_drafts

EXAMPLE = Path(__file__).parent.parent / "examples" / "drafts.yaml"


def test_example_ranks_like_the_library(capsys):
    assert main(["rank", str(EXAMPLE), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    drafts, weights = load_drafts(EXAMPLE)
    expected = score_candidates(drafts, weights)
    assert [r["id"] for r in rows] == [d["id"] for d in expected]
    assert [r["score"] for r in rows] == [d["score"] for d in expected]
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert rows[-1]["id"] == "outrage"


def test_file_weights_override_only_the_named_actions(tmp_path, capsys):
    f = tmp_path / "d.json"
    f.write_text(json.dumps({
        "weights": {"favorite": 100},
        "candidates": [
            {"id": "reply", "predictions": {"reply": 0.1}},
            {"id": "like", "predictions": {"favorite": 0.1}},
        ],
    }, indent="\t"), encoding="utf-8")
    assert main(["rank", str(f), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["id"] for r in rows] == ["like", "reply"]
    assert rows[1]["terms"] == {"reply": pytest.approx(0.5)}  # the published reply weight still applies


def test_table_output_and_flags(tmp_path, capsys):
    f = tmp_path / "d.yaml"
    f.write_text(
        '- {text: "a\\nb \\e[2J", author: x, predictions: {reply: 0.1, report: 0.001}}\n'
        "- {author: x, in_network: false, predictions: {reply: 0.1}}\n",
        encoding="utf-8",
    )
    assert main(["rank", str(f), "--oon-weight", "0.5", "--author-diversity"]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "helps most: reply +0.5000" in out
    assert "hurts most: report -0.2340" in out


@pytest.mark.parametrize("body, message", [
    ("", "expected a list"),
    ("candidates: []", "non-empty list"),
    ("candidate: [{predictions: {reply: 1}}]", "unknown field"),
    ("- {prediction: {reply: 1}}", "unknown field"),
    ("- {id: a}", "'predictions' must map"),
    ("- {predictions: {like: 1}}", "did you mean"),
    ("- {predictions: {reply: .nan}}", "must be finite"),
    ("- {predictions: {reply: 1}, in_network: 'false'}", "must be true or false"),
    ("- {predictions: {reply: 1}, id: [1]}", "id must be"),
    ("- {predictions: {reply: 1}, id: 2}\n- {predictions: {reply: 1}}", "used twice"),
    ("{weights: {reply: null}, candidates: [{predictions: {reply: 1}}]}", "has no value"),
    ("{weights: {reply: 1.0e+308}, candidates: [{predictions: {reply: 1.0e+308}}]}", "overflows"),
    ("a: &a [*a]", "contains itself"),
    ("- [", "invalid YAML"),
])
def test_bad_files_are_refused_with_a_message(tmp_path, capsys, body, message):
    f = tmp_path / "d.yaml"
    f.write_text(body, encoding="utf-8")
    assert main(["rank", str(f)]) == 2
    assert message in capsys.readouterr().err


def test_unreadable_files_are_refused(tmp_path, capsys):
    big = tmp_path / "big.yaml"
    big.write_bytes(b" " * (MAX_BYTES + 1))
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 100_000, encoding="utf-8")
    for path, message in ((big, "larger than"), (deep, "invalid JSON"), (tmp_path, "folder"),
                          (tmp_path / "missing.yaml", "not found")):
        assert main(["rank", str(path)]) == 2
        assert message in capsys.readouterr().err
