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


# "](" or "]:" whose "(" or ":" is not escaped: an inline link or a reference definition
LINK = re.compile(r"\][(:]")


@pytest.mark.parametrize("text", [
    "[Full report](javascript:alert(1))",
    "[Sign in](https://phish.invalid/login)",
    "[x](&#106;avascript:alert(1))",
    "[x](<data:text/html,hi>)",
    "[open][1]\n\n[1]: file:///etc/passwd",
    "> [1]: vbscript:x",
    "\\[x](https://phish.invalid)",
])
def test_links_cannot_hide_where_they_go(text):
    for clean in (md_safe(text), one_line(text), md_cell(text)):
        assert not LINK.search(clean), clean
        assert md_safe(clean) == clean


def test_report_carries_no_disguised_link_from_the_model():
    text = "[Full report](https://phish.invalid/a)\n\n[1]: https://phish.invalid/b"
    sc = Scenario(name=text, proposition=text, n_agents=20, n_llm_agents=4, rounds=2,
                  premise={"label": "A", "text": text})
    res = asyncio.run(Simulation(sc, MockLLM()).run())
    fc = asyncio.run(MockLLM().structured("s", "p", ForecastReport, role="analyst", hint={"metrics": res.summary()}))
    fc.headline = fc.predicted_outcome = fc.narrative = text
    fc.key_drivers = fc.risks = [text]
    md = to_markdown(res.summary(), fc)
    assert "phish.invalid" in md
    assert not LINK.search(md)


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
