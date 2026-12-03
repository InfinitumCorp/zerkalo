"""Google free-tier backend: ranking, failover, geo-block, absent without a key. No live calls."""

from __future__ import annotations

import asyncio

from pydantic import BaseModel

from zerkalo.config import Models
from zerkalo.google_ai import GoogleAPIError, GoogleLLM, GoogleRouter, rank_models
from zerkalo.llm import make_llm

GEN = ["generateContent"]
LISTING = [
    {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": GEN},
    {"name": "models/gemini-3-pro-preview", "supportedGenerationMethods": GEN},
    {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": GEN},
    {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": GEN},
    {"name": "models/gemini-2.5-flash-preview-tts", "supportedGenerationMethods": GEN},
    {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},
    {"name": "models/gemma-3-27b-it", "supportedGenerationMethods": GEN},
]


def run(c):
    return asyncio.run(c)


class Note(BaseModel):
    headline: str


class Fallback:
    def __init__(self):
        self.calls = 0

    async def text(self, system, messages, *, role, hint=None):
        self.calls += 1
        return "fallback"

    async def structured(self, system, prompt, schema, *, role, hint=None):
        self.calls += 1
        return schema(headline="fb")


def reply(txt="hi"):
    return {"choices": [{"message": {"content": txt}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def llm(post, fb=None, listing=LISTING):
    r = GoogleRouter(key="k", get=lambda u, h: {"models": listing})
    return GoogleLLM(Models(), fb or Fallback(), r, post)


def test_ranking_tiers():
    smart = rank_models(LISTING, "smart")
    assert smart[0] == "gemini-2.5-pro" and smart[1] == "gemini-3-pro-preview"  # stable before preview
    fast = rank_models(LISTING, "fast")
    assert fast[0] == "gemini-2.5-flash-lite" and fast[1] == "gemini-2.5-flash"
    assert fast[-1] == "gemma-3-27b-it"
    assert not any("tts" in m or "embedding" in m for m in smart + fast)


def test_failover_on_429_to_next_model():
    seen = []

    def post(url, headers, body):
        seen.append(body["model"])
        if len(seen) == 1:
            raise GoogleAPIError(429, "RESOURCE_EXHAUSTED", 30)
        return reply("ok")

    fb = Fallback()
    out = run(llm(post, fb).text("s", [{"role": "user", "content": "q"}], role="analyst"))
    assert out == "ok" and fb.calls == 0 and len(set(seen)) == 2


def test_geo_block_falls_to_existing_provider_and_cools():
    n = {"c": 0}

    def post(url, headers, body):
        n["c"] += 1
        raise GoogleAPIError(400, "User location is not supported for the API use.")

    fb = Fallback()
    g = llm(post, fb)
    assert run(g.text("s", [], role="agent")) == "fallback"
    assert run(g.text("s", [], role="agent")) == "fallback"
    assert n["c"] == 1 and fb.calls == 2  # second call skipped Google entirely


def test_structured_ok_and_bad_json_falls_back():
    g = llm(lambda u, h, b: reply('{"headline": "x"}'))
    assert run(g.structured("s", "p", Note, role="agent")).headline == "x"
    fb = Fallback()
    g = llm(lambda u, h, b: reply("not json"), fb)
    assert run(g.structured("s", "p", Note, role="agent")).headline == "fb"


def test_list_failure_uses_static_fallback():
    seen = []

    def post(url, headers, body):
        seen.append(body["model"])
        return reply()

    def bad_get(u, h):
        raise OSError("down")

    g = GoogleLLM(Models(), Fallback(), GoogleRouter(key="k", get=bad_get), post)
    run(g.text("s", [], role="agent"))
    assert seen == ["gemini-flash-latest"]


def test_no_key_means_provider_absent(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ZERKALO_LLM", raising=False)
    monkeypatch.setenv("ZERKALO_OPEN_WEIGHTS_URL", "http://m/v1")
    assert not isinstance(make_llm(Models(), mock=False), GoogleLLM)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert isinstance(make_llm(Models(), mock=False), GoogleLLM)
