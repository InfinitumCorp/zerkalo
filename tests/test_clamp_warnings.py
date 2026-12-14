"""A number outside its range is still clamped, but the scenario's author is told."""

import pytest

from zerkalo.config import load_scenario

BASE = "name: t\nproposition: p\n"


def _load(tmp_path, body):
    path = tmp_path / "scenario.yaml"
    path.write_text(BASE + body, encoding="utf-8")
    return load_scenario(path)


@pytest.mark.parametrize("body, field, used", [
    ("premise: {text: hi, reach: 15}\n", "premise.reach", "1"),
    ("premise: {text: hi, reach: -0.2}\n", "premise.reach", "0"),
    ("premise: {text: hi, stance: '-3'}\n", "premise.stance", "-1"),
    ("variants: [{label: B, text: hi, reach: 20}]\n", "variants[0].reach", "1"),
    ("segments: [{name: s, share: 1, susceptibility: 30}]\n", "segments[0].susceptibility", "1"),
    ("segments: [{name: s, share: 1, baseline_stance: -45}]\n", "segments[0].baseline_stance", "-1"),
])
def test_out_of_range_value_is_reported(tmp_path, capsys, body, field, used):
    _load(tmp_path, body)
    err = capsys.readouterr().err
    assert f"warning: " in err
    assert f"{field} is outside" in err
    assert err.rstrip().endswith(f"{used} is used")


def test_values_on_the_bounds_are_not_reported(tmp_path, capsys):
    _load(tmp_path, "premise: {text: hi, reach: 1, stance: -1}\n"
                    "variants: [{label: B, text: hi, reach: 0, stance: 1}]\n"
                    "segments: [{name: s, share: 35, susceptibility: 0, baseline_stance: 1}]\n")
    assert capsys.readouterr().err == ""
