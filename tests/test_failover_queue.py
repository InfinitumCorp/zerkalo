"""Calls queued behind the concurrency limit must not repeat a request the API already turned down."""

import asyncio
import json
import time

import pytest

from zerkalo.config import Models
from zerkalo.google_ai import GoogleAPIError, GoogleLLM, GoogleRouter
from zerkalo.provider_config import load_specs
from zerkalo.providers import ConfiguredLLM

CALLS, CONCURRENCY = 20, 2


class Fallback:
    async def text(self, *a, **k):
        return "fallback"


def failing_post(log, status):
    def post(url, headers, body):
        time.sleep(0.01)  # like a network call: gives the other calls time to queue up
        log.append(body["model"])
        raise GoogleAPIError(status, "no")

    return post


def configured(monkeypatch, post):
    monkeypatch.setenv("AI_PROVIDERS_JSON", json.dumps(
        [{"name": "x", "kind": "openai", "baseUrl": "http://localhost:1/v1", "fast": ["a", "b"]}]))
    return ConfiguredLLM(load_specs()[0], Models(concurrency=CONCURRENCY), Fallback(), post=post)


def google(monkeypatch, post):
    monkeypatch.delenv("GEMINI_FAST_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_MODELS_JSON", '["a", "b"]')
    router = GoogleRouter(key="k", get=lambda url, headers: {})
    return GoogleLLM(Models(concurrency=CONCURRENCY), Fallback(), router, post=post)


def ask_many(llm):
    async def go():
        one = lambda: llm.text("s", [{"role": "user", "content": "q"}], role="agent")
        return await asyncio.gather(*(one() for _ in range(CALLS)))

    return asyncio.run(go())


@pytest.mark.parametrize("build", [configured, google])
@pytest.mark.parametrize("status", [401, 403, 404, 429])
def test_rejected_model_is_not_retried_by_queued_calls(build, status, monkeypatch):
    log = []
    assert ask_many(build(monkeypatch, failing_post(log, status))) == ["fallback"] * CALLS
    # At most the requests already in flight when the first rejection came back, per model.
    assert len(log) <= 2 * CONCURRENCY


@pytest.mark.parametrize("build", [configured, google])
def test_a_server_error_does_not_bench_queued_calls(build, monkeypatch):
    log = []
    ask_many(build(monkeypatch, failing_post(log, 500)))
    assert len(log) >= CALLS  # transient: every call still gets its own attempt
