"""report.html tells the browser to run nothing and fetch nothing, and needs nothing it forbids."""

import asyncio
from html.parser import HTMLParser

from zerkalo.config import Scenario
from zerkalo.llm import MockLLM
from zerkalo.report import to_html
from zerkalo.schemas import ForecastReport
from zerkalo.simulation import Simulation

HOSTILE = '</title></style><script src="https://tracker.invalid/x.js"></script><img src=x onerror=alert(1)>'


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.css = ""
        self._in_style = False

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        self._in_style = tag == "style"

    def handle_endtag(self, tag):
        self._in_style = False

    def handle_data(self, data):
        if self._in_style:
            self.css += data


def _page(text: str) -> _Page:
    sc = Scenario(name=text, proposition=text, n_agents=20, n_llm_agents=4, rounds=2,
                  premise={"label": "A", "text": text})
    res = asyncio.run(Simulation(sc, MockLLM()).run())
    fc = asyncio.run(MockLLM().structured("s", "p", ForecastReport, role="analyst", hint={"metrics": res.summary()}))
    fc.headline = fc.predicted_outcome = fc.narrative = text
    fc.key_drivers = fc.risks = [text]
    page = _Page()
    page.feed(to_html(res.summary(), fc, res.timeline))
    return page


def test_report_carries_a_policy_that_blocks_scripts_and_requests():
    page = _page("A new tram line")
    metas = [(i, a) for i, (t, a) in enumerate(page.tags)
             if t == "meta" and a.get("http-equiv") == "Content-Security-Policy"]
    assert len(metas) == 1
    position, meta = metas[0]
    policy = dict(part.strip().split(" ", 1) for part in meta["content"].split(";"))
    assert policy == {"default-src": "'none'", "style-src": "'unsafe-inline'",
                      "base-uri": "'none'", "form-action": "'none'"}
    # A meta policy only governs what comes after it.
    assert position < next(i for i, (t, _) in enumerate(page.tags) if t in ("style", "body"))


def test_report_needs_nothing_the_policy_forbids():
    page = _page(HOSTILE)
    for tag, attrs in page.tags:
        assert tag not in ("script", "link", "img", "iframe", "object", "embed", "form", "base"), tag
        assert not {"src", "href", "action"} & set(attrs), (tag, attrs)
        assert not [a for a in attrs if a.startswith("on")], (tag, attrs)
    assert "url(" not in page.css and "@import" not in page.css
