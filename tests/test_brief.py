import pytest
import re
from zerkalo.brief import BriefInput, render_brief_markdown, render_brief_html

@pytest.fixture
def sample_brief():
    return BriefInput(
        scenario_name="Test Scenario",
        premise="Testing premise",
        support=0.55,
        opposition=0.30,
        exposure=0.90,
        polarization=0.15,
        tipping_round=3,
        top_drivers=["Driver A", "Driver B"],
        risks=["Risk X"],
        recommendations=["Rec Y"]
    )

def test_markdown_output(sample_brief):
    md = render_brief_markdown(sample_brief)
    assert "# Executive Brief: Test Scenario" in md
    assert "- Support: 55.0%" in md

def test_html_palette(sample_brief):
    html_out = render_brief_html(sample_brief)
    colors = re.findall(r"#[0-9a-fA-F]{3,6}", html_out)
    for c in colors:
        hex_val = c.lstrip('#')
        if len(hex_val) == 3: hex_val = "".join(x*2 for x in hex_val)
        r, g, b = [int(hex_val[i:i+2], 16) for i in (0, 2, 4)]
        assert r == g == b, f"Color {c} is not neutral grey"

def test_html_security(sample_brief):
    sample_brief.scenario_name = "<script>alert(1)</script>"
    html_out = render_brief_html(sample_brief)
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert 'http-equiv="Content-Security-Policy"' in html_out
    assert "default-src 'none'" in html_out
