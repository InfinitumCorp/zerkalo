"""Model- and file-written text must not put live HTML or images into a Markdown report."""

import asyncio
import re

import pytest

from zerkalo.config import Scenario
from zerkalo.llm import MockLLM
from zerkalo.report import md_cell, md_safe, one_line, to_markdown
from zerkalo.schemas import ForecastReport
from zerkalo.simulation import Simulation

HOSTILE = '<img src="https://tracker.invalid/a.png"> ![x](https://tracker.invalid/b.png) <!-- hidden'
# "<" or "![" that no odd run of backslashes escapes
LIVE = re.compile(r"(?<!\\)(?:\\\\)*<(?=[A-Za-z/!?])|!\[")


@pytest.mark.parametrize("text", [HOSTILE, "\\<b>", "\\\\<b>", "</div>", "<?php", "<http://tracker.invalid>"])
def test_markup_is_escaped(text):
    for clean in (md_safe(text), one_line(text), md_cell(text)):
        assert not LIVE.search(clean), clean


def test_ordinary_text_is_left_alone():
    text = "Support < 50%, up <5 points; a -> b! [note]"
    assert md_safe(text) == text
    assert md_safe(md_safe(HOSTILE)) == md_safe(HOSTILE)


def test_report_carries_no_live_markup_from_the_model():
    sc = Scenario(name=HOSTILE, proposition=HOSTILE, n_agents=20, n_llm_agents=4, rounds=2,
                  premise={"label": "A", "text": HOSTILE})
    res = asyncio.run(Simulation(sc, MockLLM()).run())
    fc = asyncio.run(MockLLM().structured("s", "p", ForecastReport, role="analyst", hint={"metrics": res.summary()}))
    fc.headline = fc.predicted_outcome = fc.narrative = HOSTILE
    fc.key_drivers = fc.risks = [HOSTILE]
    md = to_markdown(res.summary(), fc)
    assert "tracker.invalid" in md
    assert not LIVE.search(md)
