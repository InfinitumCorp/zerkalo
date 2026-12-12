"""The HTML report must stay black, white and grey only (Infinitum product UI rule)."""
import re

from zerkalo.report import to_html
from zerkalo.schemas import ForecastReport

_SUMMARY = {
    "scenario": "s", "proposition": "p", "premise": None, "final_support": 0.4, "baseline_support": 0.3,
    "support_delta": 0.1, "final_oppose": 0.3, "exposure": 0.8, "agents": 10, "rounds": 2,
    "segments": {"a": {"n": 5, "initial": 0.1, "final": 0.3}, "b": {"n": 5, "initial": 0.2, "final": -0.1}},
    "top_posts": [{"author": "x", "round": 1, "engagement": 3, "stance": 0.5, "text": "t"}],
}
_TIMELINE = [{"round": 0, "support": 0.3, "oppose": 0.3, "exposed": 0.1},
             {"round": 1, "support": 0.4, "oppose": 0.3, "exposed": 0.8}]


def _html():
    fc = ForecastReport(headline="h", predicted_outcome="o", confidence="low", key_drivers=["d"],
                        resistant_groups=[], tipping_points=[], risks=[], recommended_adjustments=[], narrative="n")
    return to_html(_SUMMARY, fc, _TIMELINE)


def _channels(hexcode):
    h = hexcode[1:]
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def test_report_html_uses_only_neutral_greys():
    out = _html()
    colours = re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", out)
    assert colours, "expected a palette in the report CSS"
    for c in colours:
        r, g, b = _channels(c)
        assert r == g == b, f"non-grey colour {c} in report.html"
    assert not re.search(r"\b(rgb|hsl)a?\(", out)
    assert not re.search(r"(?<![\w-])(red|green|blue|orange|yellow|purple)(?![\w-])", out.split("<body>")[0])


def test_report_shift_column_still_distinguishes_up_and_down():
    out = _html()
    assert "class='up'>+0.20" in out and "class='dn'>-0.30" in out
