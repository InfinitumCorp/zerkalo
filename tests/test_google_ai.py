"""Google free-tier backend: ranking, failover, geo-block, absent without a key. No live calls."""

from __future__ import annotations

import asyncio

from pydantic import BaseModel

from zerkalo.config import Models
from zerkalo.google_ai import GoogleAPIError, GoogleLLM, GoogleRouter, ThoughtStream, rank_models, strip_thoughts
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


BAD = ["gemini-3-tts", "gemini-3-image", "nano-banana-pro", "lyria-3", "gemini-omni-flash", "gemini-3-transcribe",
       "gemini-robotics-er", "gemini-3-computer-use", "gemini-antigravity", "deep-research-pro", "gemini-3-customtools",
       "gemini-embedding-001", "gemini-3-live", "gemini-3-native-audio"]
LISTING4 = [{"name": f"models/{n}", "supportedGenerationMethods": GEN} for n in [
    "gemini-pro-latest", "gemini-3.1-pro-preview", "gemini-flash-latest", "gemini-3.8-flash", "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest", "gemma-4-31b-it", "gemma-4-26b-a4b-it", "gemini-4-hydrogen", "gemini-4-neon", *BAD]]


def test_filter_excludes_non_chat_models():
    ids = rank_models(LISTING4, "smart") + rank_models(LISTING4, "fast")
    assert not set(ids) & set(BAD)
    assert "gemma-4-31b-it" in ids and "gemini-4-neon" in ids


def test_new_order_smart_and_fast():
    smart = rank_models(LISTING4, "smart")
    assert smart[:2] == ["gemini-4-neon", "gemini-4-hydrogen"] or smart[:2] == ["gemini-4-hydrogen", "gemini-4-neon"]
    assert smart[2:] == ["gemini-3.8-flash", "gemini-flash-latest", "gemini-pro-latest", "gemini-3.1-pro-preview",
                         "gemma-4-31b-it", "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemma-4-26b-a4b-it"]
    fast = rank_models(LISTING4, "fast")
    assert fast == ["gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemma-4-26b-a4b-it", "gemma-4-31b-it",
                    "gemini-3.8-flash", "gemini-flash-latest"]


def test_ranking_tiers():
    smart = rank_models(LISTING, "smart")
    assert smart[0] == "gemini-2.5-flash" and "gemini-2.5-pro" in smart  # Flash before Pro now
    fast = rank_models(LISTING, "fast")
    assert fast[0] == "gemini-2.5-flash-lite" and fast[-1] == "gemini-2.5-flash"
    assert not any("tts" in m or "embedding" in m for m in smart + fast)


def test_zero_quota_429_cools_24h_and_503_about_a_minute():
    assert GoogleAPIError(429, "quota exceeded, limit: 0").cooldown == 86400
    assert GoogleAPIError(429, "Please check your plan and billing details", 5).cooldown == 86400
    assert GoogleAPIError(429, "rate", 30).cooldown == 30
    assert GoogleAPIError(503, "high demand").cooldown == 60
    now = [0.0]
    r = GoogleRouter(key="k", get=lambda u, h: {"models": LISTING}, clock=lambda: now[0])
    first = r.candidates("smart")[0]
    r.cool(first, GoogleAPIError(429, "limit: 0").cooldown)
    now[0] = 3600 * 23
    assert first not in r.candidates("smart")
    now[0] = 3600 * 25
    assert first in r.candidates("smart")


def test_503_fails_over_to_next_model_then_answers():
    seen = []

    def post(url, headers, body):
        seen.append(body["model"])
        if len(seen) < 3:
            raise GoogleAPIError(503, "model is overloaded: high demand")
        return reply("ok")

    fb = Fallback()
    assert run(llm(post, fb, LISTING4).text("s", [], role="agent")) == "ok"
    assert fb.calls == 0 and len(set(seen)) == 3


def test_all_google_fail_ends_on_fallback():
    fb = Fallback()
    g = llm(lambda u, h, b: (_ for _ in ()).throw(GoogleAPIError(503, "high demand")), fb, LISTING4)
    assert run(g.text("s", [], role="analyst")) == "fallback" and fb.calls == 1


def test_gemma_thought_stripped_plain_and_streaming():
    assert strip_thoughts("<thought>plan\nmore</thought>\nAnswer") == "Answer"
    assert strip_thoughts("<think>x</think><thought>y</thought>Hi") == "Hi"
    assert strip_thoughts("Yes <THINK>aside</Think> sure") == "Yes  sure"  # a mid-text block in any case
    g = llm(lambda u, h, b: reply("<thought>hmm</thought>{\"headline\": \"z\"}"))
    assert run(g.structured("s", "p", Note, role="agent")).headline == "z"
    s = ThoughtStream()
    out = "".join(s.feed(c) for c in ["<tho", "ught>hid", "den</thou", "ght>Hel", "lo ", "world"]) + s.flush()
    assert out == "Hello world"
    s = ThoughtStream()
    assert "".join(s.feed(c) for c in ["Plain ", "text"]) + s.flush() == "Plain text"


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


def test_malformed_200_bodies_fall_back_instead_of_crashing():
    """A 200 response with no usable choices (filtered completion, gateway quirk)
    must fail over to the product backend, never raise IndexError."""
    for body in ({"choices": []}, {}, {"choices": ["oops"]}, {"choices": [{"message": {}}]}):
        fb = Fallback()
        g = llm(lambda u, h, b: body, fb)
        assert run(g.text("s", [], role="agent")) == "fallback"
        assert run(g.structured("s", "p", Note, role="agent")).headline == "fb"
        assert fb.calls == 2
        assert g.usage.calls == 2  # tokens were consumed even though the body was unusable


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


def test_retry_after_is_bounded():
    from zerkalo.google_ai import DEFAULT_COOLDOWN, NO_QUOTA_COOLDOWN, GoogleAPIError

    for bad in (float("nan"), float("inf"), -5.0, 0.0, None):
        assert GoogleAPIError(503, "", bad).cooldown == DEFAULT_COOLDOWN
    assert GoogleAPIError(503, "", 1e12).cooldown == NO_QUOTA_COOLDOWN
    assert GoogleAPIError(429, "", 7.0).cooldown == 7.0


def test_non_object_200_body_fails_over_not_crash():
    for body in ([1], "ok", None):
        fb = Fallback()
        g = llm(lambda u, h, b: body, fb)
        assert run(g.text("s", [], role="agent")) == "fallback"
        assert run(g.structured("s", "p", Note, role="agent")).headline == "fb"
        assert fb.calls == 2


def test_off_schema_or_empty_answer_tries_the_next_google_model_first():
    seen = []

    def post(url, headers, body):
        seen.append(body["model"])
        return reply(['{"wrong": 1}', "", '{"headline": "good"}'][min(len(seen), 3) - 1])

    fb = Fallback()
    g = llm(post, fb, LISTING4)
    assert run(g.structured("s", "p", Note, role="agent")).headline == "good"
    assert fb.calls == 0 and len(set(seen)) == 3 and g.usage.calls == 3
    first, second = seen[0], seen[1]
    assert first not in g.router.candidates("fast") and second not in g.router.candidates("fast")  # both cooled


def test_model_pins_and_static_list_are_whitespace_stripped(monkeypatch):
    def bad_get(u, h):
        raise OSError("down")

    monkeypatch.setenv("GEMINI_MODELS_JSON", r'["  m-one\n", "", "m-two"]')
    monkeypatch.setenv("GEMINI_FAST_MODEL", "m-pinned\r\n")
    router = GoogleRouter(key="k", get=bad_get)
    assert router.candidates("fast") == ["m-pinned", "m-one", "m-two"]
    monkeypatch.setenv("GEMINI_FAST_MODEL", "   ")
    monkeypatch.setenv("GEMINI_MODELS_JSON", '["", " "]')  # nothing usable: built-in list
    assert router.candidates("fast") and "" not in router.candidates("fast")
    monkeypatch.setenv("GEMINI_MODELS_JSON", "[" * 20_000)  # nested thousands deep: RecursionError, built-in list
    assert router.candidates("fast") and "" not in router.candidates("fast")


def test_failed_listing_is_cached_for_a_minute_and_bad_key_benches_an_hour():
    """Where Google is unreachable each call used to repeat the blocking model-list GET."""
    now = [1000.0]
    gets = []

    def bad_get(u, h):
        gets.append(u)
        raise OSError("down")

    router = GoogleRouter(key="k", get=bad_get, clock=lambda: now[0])
    g = GoogleLLM(Models(), Fallback(), router, lambda url, h, b: reply())
    for _ in range(5):
        run(g.text("s", [], role="agent"))
    assert len(gets) == 1
    now[0] += 61
    run(g.text("s", [], role="agent"))
    assert len(gets) == 2

    def denied(url, h, b):
        raise GoogleAPIError(403, "API key not valid", None)

    g = GoogleLLM(Models(), Fallback(), GoogleRouter(key="k", get=lambda u, h: {"models": LISTING}, clock=lambda: now[0]), denied)
    first = g.router.candidates("fast")[0]
    run(g.text("s", [], role="agent"))
    assert g.router._cool[first] >= now[0] + 3600


def test_unclosed_thought_is_no_answer_not_the_thinking():
    # A model that hits its token limit mid-thought never answered: its private reasoning must not
    # be shown as the interview reply or parsed as the answer.
    assert strip_thoughts("<think>step 1, step 2 and then") == ""
    assert strip_thoughts("  <THOUGHT>plan</thought><think>still going") == ""
    assert strip_thoughts("Answer <think>aside") == "Answer <think>aside"  # not a leading block
    s = ThoughtStream()
    assert "".join(s.feed(c) for c in ["<think>", "half a thought"]) + s.flush() == ""


def test_odd_model_listing_and_content_parts():
    r = GoogleRouter(key="k", get=lambda u, h: {"models": ["gemini-x", None, {"name": "models/gemini-2.5-flash",
                                                                               "supportedGenerationMethods": ["generateContent"]}]})
    assert r.candidates("fast") == ["gemini-2.5-flash"]  # strays in the list used to crash ranking
    r = GoogleRouter(key="k", get=lambda u, h: {"models": [{"name": "models/gemini-odd", "supportedGenerationMethods": 5},
                                                           {"name": "models/gemini-2.5-flash",
                                                            "supportedGenerationMethods": ["generateContent"]}]})
    assert r.candidates("fast") == ["gemini-2.5-flash"]  # a non-list methods field raised TypeError
    r = GoogleRouter(key="k", get=lambda u, h: ["not", "an", "object"])
    assert r.candidates("fast")  # falls back to the static list
    parts = {"choices": [{"message": {"content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]}}]}
    assert GoogleLLM._content(parts) == "hi there"  # not the Python repr of the list


def _many_models(n):
    return [{"name": f"models/gemini-2.{i}-flash", "supportedGenerationMethods": GEN} for i in range(n)]


def test_one_call_fails_over_through_a_bounded_number_of_models():
    """~20 listed models each failing used to be tried one by one before the fallback answered."""
    from zerkalo.google_ai import MAX_MODELS_PER_CALL

    tried = []

    def post(url, h, body):
        tried.append(body["model"])
        raise GoogleAPIError(503, "high demand")

    fb = Fallback()
    g = GoogleLLM(Models(), fb, GoogleRouter(key="k", get=lambda u, h: {"models": _many_models(20)}), post)
    assert run(g.text("s", [{"role": "user", "content": "q"}], role="analyst")) == "fallback"
    assert len(tried) == MAX_MODELS_PER_CALL and fb.calls == 1


def test_one_call_stops_failing_over_once_its_request_time_budget_is_spent():
    """A stalling endpoint (each request timing out after minutes) held one call for hours."""
    from zerkalo.google_ai import CALL_BUDGET_SECONDS

    now, tried = [0.0], []

    def post(url, h, body):
        tried.append(body["model"])
        now[0] += CALL_BUDGET_SECONDS / 2 + 1  # a slow transport failure
        raise OSError("timed out")

    fb = Fallback()
    router = GoogleRouter(key="k", get=lambda u, h: {"models": _many_models(20)}, clock=lambda: now[0])
    assert run(GoogleLLM(Models(), fb, router, post).text("s", [{"role": "user", "content": "q"}], role="analyst")) == "fallback"
    assert len(tried) == 2 and fb.calls == 1


def test_time_queued_for_the_semaphore_does_not_count_against_the_budget():
    """Hundreds of agent calls wait their turn; that wait must not push them to the paid fallback."""
    from zerkalo.google_ai import CALL_BUDGET_SECONDS

    now = [0.0]

    class SlowSem:
        async def __aenter__(self):
            now[0] += CALL_BUDGET_SECONDS * 10  # a long queue
        async def __aexit__(self, *a):
            return False

    calls = []

    def post(url, h, body):
        calls.append(body["model"])
        if len(calls) < 3:
            raise GoogleAPIError(503, "busy")
        return {"choices": [{"message": {"content": "google"}}]}

    fb = Fallback()
    router = GoogleRouter(key="k", get=lambda u, h: {"models": _many_models(5)}, clock=lambda: now[0])
    g = GoogleLLM(Models(), fb, router, post)
    g.sem = SlowSem()
    assert run(g.text("s", [{"role": "user", "content": "q"}], role="agent")) == "google"
    assert len(calls) == 3 and fb.calls == 0


def test_built_in_poster_gets_the_remaining_budget_as_its_timeout(monkeypatch):
    import zerkalo.google_ai as gai

    now, timeouts = [0.0], []

    def fake_http_post(url, headers, body, timeout=gai.REQUEST_TIMEOUT):
        timeouts.append(timeout)
        now[0] += 200
        raise OSError("timed out")

    monkeypatch.setattr(gai, "_http_post", fake_http_post)
    router = GoogleRouter(key="k", get=lambda u, h: {"models": _many_models(5)}, clock=lambda: now[0])
    fb = Fallback()
    assert run(GoogleLLM(Models(), fb, router).text("s", [{"role": "user", "content": "q"}], role="analyst")) == "fallback"
    assert timeouts == [gai.REQUEST_TIMEOUT, gai.CALL_BUDGET_SECONDS - 200] and fb.calls == 1
