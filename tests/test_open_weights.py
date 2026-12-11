"""OpenWeightsLLM: keyless open-weight models, against a fake post()."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel

from zerkalo.config import Models
from zerkalo.llm import OpenWeightsLLM, ZerkaloLLMError, make_llm
from zerkalo.schemas import AgentAction


def run(coro):
    return asyncio.run(coro)


class Note(BaseModel):
    headline: str


def make(calls, reply):
    def post(path, body):
        calls.append({"path": path, "body": body})
        return reply(calls[-1]["body"])

    models = Models(agent="qwen3:8b", analyst="qwen3:32b")
    return OpenWeightsLLM(models, url="http://m/v1", post=post)


def test_text_sends_system_and_user_with_no_key():
    calls = []
    llm = make(calls, lambda b: {"choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    out = run(llm.text("sys", [{"role": "user", "content": "hi"}], role="analyst"))
    assert out == "hello"
    assert calls[0]["path"] == "/chat/completions"
    assert calls[0]["body"]["model"] == "qwen3:32b"  # analyst role
    assert calls[0]["body"]["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert "api_key" not in json.dumps(calls[0]["body"])
    assert llm.usage.input_tokens == 3 and llm.usage.output_tokens == 2


def test_structured_parses_schema_json_and_strips_think():
    calls = []
    llm = make(calls, lambda b: {"choices": [{"message": {"content": "<think>x</think>{\"headline\": \"ok\"}"}}]})
    note = run(llm.structured("s", "p", Note, role="agent"))
    assert isinstance(note, Note)
    assert note.headline == "ok"
    assert calls[0]["body"]["response_format"]["type"] == "json_schema"
    assert calls[0]["body"]["model"] == "qwen3:8b"  # agent role


def test_structured_raises_on_garbage():
    llm = make([], lambda b: {"choices": [{"message": {"content": "not json"}}]})
    with pytest.raises(ZerkaloLLMError):
        run(llm.structured("s", "p", Note, role="agent"))


@pytest.mark.parametrize("body", [
    {"choices": []},            # content-filtered completion
    {},                         # gateway stripped the body
    {"choices": ["oops"]},      # non-dict choice
    {"choices": [{"delta": {"role": "assistant"}}]},  # no message object
    {"choices": [{"message": {"content": None}}]},
])
def test_malformed_200_bodies_raise_zerkalo_error(body):
    """A 200 response with no usable choices must surface as ZerkaloLLMError
    (rule fallback / chain failover), never an IndexError that crashes a run."""
    llm = make([], lambda b: body)
    with pytest.raises(ZerkaloLLMError):
        run(llm.text("s", [{"role": "user", "content": "go"}], role="agent"))
    with pytest.raises(ZerkaloLLMError):
        run(llm.structured("s", "p", Note, role="agent"))


@pytest.mark.parametrize("content", ["", "  \n", "<think>all budget spent here</think>"])
def test_empty_answer_is_an_error_not_a_blank_reply(content):
    # A blank reply was printed as an empty interview answer and kept as an empty assistant turn;
    # ClaudeLLM.text already raises on it, so the interview says "ask again".
    llm = make([], lambda b: {"choices": [{"message": {"content": content}}]})
    with pytest.raises(ZerkaloLLMError, match="empty"):
        run(llm.text("s", [], role="agent"))
    with pytest.raises(ZerkaloLLMError):  # structured cannot validate ""
        run(llm.structured("s", "p", Note, role="agent"))


def test_agent_action_schema_round_trip():
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps({"action": "comment", "target_post_id": 7, "text": "hm", "new_stance": 0.1, "reasoning": "r"})}}]})
    act = run(llm.structured("s", "p", AgentAction, role="agent"))
    assert act.action == "comment" and act.target_post_id == 7


def test_make_llm_selects_open_weights_from_env(monkeypatch):
    monkeypatch.delenv("ZERKALO_OPEN_WEIGHTS_URL", raising=False)
    monkeypatch.delenv("ZERKALO_LLM", raising=False)
    from zerkalo.llm import MockLLM

    assert isinstance(make_llm(Models(), True), MockLLM)
    monkeypatch.setenv("ZERKALO_OPEN_WEIGHTS_URL", "http://m:11434/v1")
    assert isinstance(make_llm(Models(), False), OpenWeightsLLM)
    monkeypatch.delenv("ZERKALO_OPEN_WEIGHTS_URL", raising=False)
    monkeypatch.setenv("ZERKALO_LLM", "open-weights")
    assert isinstance(make_llm(Models(), False), OpenWeightsLLM)


def test_transport_failure_becomes_zerkalo_error():
    def post(path, body):
        raise OSError("connection refused")

    llm = OpenWeightsLLM(Models(), url="http://m/v1", post=post)
    with pytest.raises(ZerkaloLLMError):
        run(llm.text("s", [{"role": "user", "content": "go"}], role="agent"))


@pytest.mark.parametrize("body", [[1, 2], "text", None])
def test_non_object_bodies_raise_zerkalo_error(body):
    llm = make([], lambda b: body)
    with pytest.raises(ZerkaloLLMError):
        run(llm.text("s", [], role="agent"))


@pytest.mark.parametrize("usage", [None, "n/a", {"prompt_tokens": None, "completion_tokens": "7"},
                                   {"prompt_tokens": 2.5, "completion_tokens": -3}, {"prompt_tokens": True}])
def test_odd_usage_blocks_never_crash(usage):
    llm = make([], lambda b: {"choices": [{"message": {"content": "ok"}}], "usage": usage})
    assert run(llm.text("s", [], role="agent")) == "ok"
    assert llm.usage.calls == 1 and llm.usage.input_tokens == 0 and llm.usage.output_tokens == 0


@pytest.mark.parametrize("url", ["file:///C:/Windows", "ftp://example.invalid/v1", "notaurl"])
def test_non_http_server_url_is_refused_before_any_request(url):
    llm = OpenWeightsLLM(Models(), url=url)
    with pytest.raises(ZerkaloLLMError, match="must start with http"):
        run(llm.text("s", [{"role": "user", "content": "q"}], role="agent"))


def test_read_capped_refuses_oversized_bodies():
    import io

    from zerkalo.llm import read_capped

    assert read_capped(io.BytesIO(b"12345"), limit=5) == b"12345"
    with pytest.raises(ValueError, match="larger than 5 bytes"):
        read_capped(io.BytesIO(b"123456"), limit=5)


def test_endless_server_body_is_refused_not_read_whole(monkeypatch):
    from zerkalo.llm import MAX_RESPONSE_BYTES

    asked = []

    class Endless:
        def read(self, n=-1):
            assert n != -1, "unbounded read of a server body"
            asked.append(n)
            return b" " * n

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    import zerkalo.llm as zl
    monkeypatch.setattr(zl, "urlopen", lambda req, timeout=None: Endless())
    llm = OpenWeightsLLM(Models(), url="http://m/v1")
    with pytest.raises(ZerkaloLLMError, match="larger than"):
        run(llm.text("s", [{"role": "user", "content": "q"}], role="agent"))
    assert asked == [MAX_RESPONSE_BYTES + 1]


def test_zerkalo_llm_is_normalised_and_unknown_values_refused(monkeypatch):
    from zerkalo.llm import ClaudeLLM

    monkeypatch.delenv("ZERKALO_OPEN_WEIGHTS_URL", raising=False)
    for value in ("Open-Weights", "open-weights\r\n", "  OPEN-WEIGHTS "):
        monkeypatch.setenv("ZERKALO_LLM", value)
        assert isinstance(make_llm(Models(), False), OpenWeightsLLM), value
    monkeypatch.setenv("ZERKALO_LLM", "ollama")  # a typo used to fall through to paid Claude
    with pytest.raises(ZerkaloLLMError, match="ZERKALO_LLM must be"):
        make_llm(Models(), False)
    monkeypatch.setenv("ZERKALO_OPEN_WEIGHTS_URL", "http://m:11434/v1")
    monkeypatch.setenv("ZERKALO_LLM", "Claude")
    assert isinstance(make_llm(Models(), False), ClaudeLLM)


def test_zerkalo_llm_google_without_a_key_is_refused_not_paid_claude(monkeypatch):
    """Pinned to Google's free tier with no usable key: an error, not a silent switch to Claude."""
    from zerkalo.google_ai import GoogleLLM
    from zerkalo.llm import MockLLM

    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ZERKALO_OPEN_WEIGHTS_URL", "AI_PROVIDERS_JSON", "AI_PROVIDERS_FILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ZERKALO_LLM", "Google")
    with pytest.raises(ZerkaloLLMError, match="ZERKALO_LLM=google needs GEMINI_API_KEY"):
        make_llm(Models(), False)
    monkeypatch.setenv("GEMINI_API_KEY", "key\u201d")  # a pasted smart quote: no header can carry it
    with pytest.raises(ZerkaloLLMError, match="ZERKALO_LLM=google needs"):
        make_llm(Models(), False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert isinstance(make_llm(Models(), False), GoogleLLM)
    assert isinstance(make_llm(Models(), True), MockLLM)  # --mock never needs a key


def test_redirect_to_another_origin_drops_the_api_key():
    """urllib copies every header, the bearer key included, to wherever a 302 points."""
    import http.server
    import json as _json
    import threading
    import urllib.request

    from zerkalo.llm import urlopen

    seen = {}

    class B(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen["b"] = {k.lower(): v for k, v in self.headers.items()}
            body = _json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        do_POST = do_GET

        def log_message(self, *a):
            pass

    b = http.server.ThreadingHTTPServer(("127.0.0.1", 0), B)

    class A(B):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            target = "/same" if self.path == "/same-origin" else f"http://127.0.0.1:{b.server_port}/x"
            if self.path == "/same":
                return B.do_GET(self)
            self.send_response(302)
            self.send_header("location", target)
            self.send_header("content-length", "0")
            self.end_headers()

        def do_GET(self):
            seen["a"] = {k.lower(): v for k, v in self.headers.items()}
            return B.do_GET(self)

    a = http.server.ThreadingHTTPServer(("127.0.0.1", 0), A)
    for s in (a, b):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        def post(path):
            req = urllib.request.Request(f"http://127.0.0.1:{a.server_port}{path}", data=b"{}", method="POST",
                                         headers={"authorization": "Bearer SECRET", "x-goog-api-key": "K"})
            with urlopen(req, timeout=10) as res:
                return _json.loads(res.read())

        assert post("/elsewhere") == {"ok": True}
        assert "authorization" not in seen["b"] and "x-goog-api-key" not in seen["b"]
        assert post("/same-origin") == {"ok": True}  # same server: the key still goes along
        assert seen["a"]["authorization"] == "Bearer SECRET"
    finally:
        for s in (a, b):
            s.shutdown()
            s.server_close()


def test_content_parts_reply_is_joined_text_not_a_list_repr():
    # Some OpenAI-compatible servers answer in content-parts form; str() of the list was
    # shown as the interview reply ("[{'type': 'text', ...}]") and broke structured parsing.
    parts = [{"type": "text", "text": "{\"headline\": "}, {"type": "image_url"}, {"type": "text", "text": "\"ok\"}"}]
    llm = make([], lambda b: {"choices": [{"message": {"content": parts}}]})
    assert run(llm.text("s", [], role="agent")) == "{\"headline\": \"ok\"}"
    assert run(llm.structured("s", "p", Note, role="agent")).headline == "ok"
    llm = make([], lambda b: {"choices": [{"message": {"content": [{"type": "image_url"}]}}]})
    with pytest.raises(ZerkaloLLMError, match="empty"):
        run(llm.text("s", [], role="agent"))


@pytest.mark.parametrize("patch, want", [
    ({"action": "Like"}, ("like", 7)),
    ({"action": " comment. "}, ("comment", 7)),
    ({"target_post_id": "[7]"}, ("comment", 7)),
    ({"target_post_id": "#7"}, ("comment", 7)),
    ({"action": "post", "target_post_id": "null"}, ("post", None)),
    ({"action": "post", "target_post_id": ""}, ("post", None)),
    ({"reasoning": None}, ("comment", 7)),
])
def test_agent_action_accepts_common_model_slips(patch, want):
    # Each of these failed validation, so the whole decision counted as an LLM failure and the
    # agent fell back to the rule crowd. The feed shows ids as "[7]", which models echo back.
    raw = {"action": "comment", "target_post_id": 7, "text": "hm", "new_stance": 0.1, "reasoning": "r", **patch}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps(raw)}}]})
    act = run(llm.structured("s", "p", AgentAction, role="agent"))
    assert (act.action, act.target_post_id) == want
    assert isinstance(act.reasoning, str)


@pytest.mark.parametrize("bad", [{"action": "shout"}, {"target_post_id": "[seven]"}, {"new_stance": None}])
def test_agent_action_still_refuses_real_garbage(bad):
    raw = {"action": "comment", "target_post_id": 7, "text": "hm", "new_stance": 0.1, "reasoning": "r", **bad}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps(raw)}}]})
    with pytest.raises(ZerkaloLLMError):
        run(llm.structured("s", "p", AgentAction, role="agent"))


@pytest.mark.parametrize("conf", ["Medium", " HIGH. ", "low", "Moderate"])
def test_forecast_confidence_case_slip_is_accepted(conf):
    from zerkalo.schemas import ForecastReport

    raw = {"headline": "h", "predicted_outcome": "p", "confidence": conf, "key_drivers": [], "resistant_groups": [],
           "tipping_points": [], "risks": [], "recommended_adjustments": [], "narrative": "n"}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps(raw)}}]})
    want = conf.strip(" .").lower().replace("moderate", "medium")
    assert run(llm.structured("s", "p", ForecastReport, role="analyst")).confidence == want


@pytest.mark.parametrize("patch, check", [
    ({"age": 34.5}, lambda p: p.age == 34 or p.age == 35),
    ({"values": "family"}, lambda p: p.values == ["family"]),
    ({"media_diet": None}, lambda p: p.media_diet == []),
    ({"city": None, "bio": None, "voice": None}, lambda p: (p.city, p.bio, p.voice) == ("", "", "")),
    ({"name": None, "occupation": None}, lambda p: (p.name, p.occupation) == ("", "")),
    ({"stance": "-40%", "certainty": " 75 %"}, lambda p: (p.stance, p.certainty) == (-0.4, 0.75)),
    ({"city": 2024, "occupation": 7}, lambda p: (p.city, p.occupation) == ("2024", "7")),
    ({"age": None}, lambda p: p.age == 0),  # build_population replaces it with a plausible age
    ({"values": ["x", None, 3]}, lambda p: p.values == ["x", "3"]),
    ({"age": "34 years"}, lambda p: p.age == 34),
    ({"age": " 41 years old"}, lambda p: p.age == 41),
    ({"age": "29yo"}, lambda p: p.age == 29),
    ({"age": "52 yrs."}, lambda p: p.age == 52),
])
def test_persona_draft_slips_do_not_fail_the_batch(patch, check):
    from zerkalo.schemas import PersonaBatch

    ok = {"name": "a", "age": 30, "occupation": "o", "city": "c", "bio": "b", "values": ["x"], "media_diet": ["y"],
          "stance": 0.1, "certainty": 0.5, "voice": "v"}
    raw = {"personas": [ok, {**ok, **patch}]}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps(raw)}}]})
    batch = run(llm.structured("s", "p", PersonaBatch, role="analyst"))
    assert len(batch.personas) == 2 and check(batch.personas[1])


@pytest.mark.parametrize("bad", [{"age": "thirty"}, {"age": "unknown"}, {"age": "34 years 5 months"}, {"values": 5}, {"city": True}, {"city": ["x"]},
                                 {"values": [True]}, {"stance": None}])
def test_persona_draft_still_refuses_garbage(bad):
    from zerkalo.schemas import PersonaBatch

    ok = {"name": "a", "age": 30, "occupation": "o", "city": "c", "bio": "b", "values": ["x"], "media_diet": ["y"],
          "stance": 0.1, "certainty": 0.5, "voice": "v"}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps({"personas": [{**ok, **bad}]})}}]})
    with pytest.raises(ZerkaloLLMError):
        run(llm.structured("s", "p", PersonaBatch, role="analyst"))


_SEG = {"name": "a", "share": 0.5, "description": "d", "baseline_stance": 0.1, "susceptibility": 0.5}


@pytest.mark.parametrize("patch, check", [
    ({"share": "35%"}, lambda s: abs(s.share - 0.35) < 1e-9),
    ({"share": " 12.5 % "}, lambda s: abs(s.share - 0.125) < 1e-9),
    ({"description": None}, lambda s: s.description == ""),
    ({"susceptibility": "60%"}, lambda s: abs(s.susceptibility - 0.6) < 1e-9),
    ({"baseline_stance": "-20%"}, lambda s: abs(s.baseline_stance + 0.2) < 1e-9),
])
def test_segment_slips_do_not_fail_the_world(patch, check):
    from zerkalo.schemas import Segment

    assert check(Segment(**{**_SEG, **patch}))


@pytest.mark.parametrize("bad", [{"share": "lots"}, {"share": "%"}, {"baseline_stance": None},
                                 {"susceptibility": "high"}])
def test_segment_still_refuses_garbage(bad):
    from pydantic import ValidationError

    from zerkalo.schemas import Segment

    with pytest.raises(ValidationError):
        Segment(**{**_SEG, **bad})


def test_world_and_report_text_lists_given_as_string_or_null_are_accepted():
    from zerkalo.schemas import ForecastReport, WorldModel

    w = WorldModel(summary="s", key_facts="one fact", stakeholders=[], fault_lines=None, segments=[_SEG])
    assert w.key_facts == ["one fact"] and w.fault_lines == []
    w = WorldModel(summary=None, key_facts=[], stakeholders=None, fault_lines=[], segments=[_SEG])
    assert w.summary == "" and w.stakeholders == []
    with pytest.raises(Exception):
        WorldModel(summary="s", key_facts=[], stakeholders=[], fault_lines=[], segments=None)
    r = ForecastReport(headline="h", predicted_outcome="p", confidence="Low", key_drivers="price",
                       resistant_groups=None, tipping_points=[], risks="r", recommended_adjustments=None, narrative="n")
    assert (r.key_drivers, r.resistant_groups, r.risks, r.recommended_adjustments) == (["price"], [], ["r"], [])
    with pytest.raises(Exception):
        ForecastReport(headline="h", predicted_outcome="p", confidence="low", key_drivers=5, resistant_groups=[],
                       tipping_points=[], risks=[], recommended_adjustments=[], narrative="n")


def test_null_or_numeric_items_inside_text_lists_are_accepted():
    from zerkalo.schemas import ForecastReport, WorldModel

    w = WorldModel(summary="s", key_facts=["a", None, 3, 2.5], stakeholders=[], fault_lines=[None], segments=[_SEG])
    assert w.key_facts == ["a", "3", "2.5"] and w.fault_lines == []
    r = ForecastReport(headline="h", predicted_outcome="p", confidence="low", key_drivers=["price", None],
                       resistant_groups=[18], tipping_points=[], risks=[], recommended_adjustments=[], narrative="n")
    assert r.key_drivers == ["price"] and r.resistant_groups == ["18"]
    with pytest.raises(Exception):
        WorldModel(summary="s", key_facts=[{"a": 1}], stakeholders=[], fault_lines=[], segments=[_SEG])
    with pytest.raises(Exception):
        WorldModel(summary="s", key_facts=[False], stakeholders=[], fault_lines=[], segments=[_SEG])


def test_stakeholder_with_null_role_or_position_is_accepted():
    from zerkalo.schemas import Stakeholder

    st = Stakeholder(name="Mayor", role=None, likely_position=None)
    assert (st.role, st.likely_position) == ("", "")
    with pytest.raises(Exception):
        Stakeholder(name=None, role="r", likely_position="p")


def test_forecast_null_text_fields_are_accepted():
    from zerkalo.schemas import ForecastReport

    raw = {"headline": None, "predicted_outcome": None, "confidence": "low", "key_drivers": [], "resistant_groups": [],
           "tipping_points": [], "risks": [], "recommended_adjustments": [], "narrative": None}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps(raw)}}]})
    fc = run(llm.structured("s", "p", ForecastReport, role="analyst"))
    assert (fc.headline, fc.predicted_outcome, fc.narrative) == ("", "", "")


@pytest.mark.parametrize("stance, want", [("30%", 0.3), ("-12.5 %", -0.125)])
def test_agent_action_percent_stance_is_accepted(stance, want):
    raw = {"action": "like", "target_post_id": 2, "text": None, "new_stance": stance, "reasoning": "r"}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps(raw)}}]})
    assert run(llm.structured("s", "p", AgentAction, role="agent")).new_stance == want


def test_agent_action_word_stance_still_refused():
    raw = {"action": "like", "target_post_id": 2, "text": None, "new_stance": "somewhat", "reasoning": "r"}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps(raw)}}]})
    with pytest.raises(ZerkaloLLMError):
        run(llm.structured("s", "p", AgentAction, role="agent"))


def test_agent_action_missing_optional_keys_are_filled():
    """A "like" with no text/reasoning keys is a complete decision; the schema still lists them as required."""
    raw = {"action": "like", "target_post_id": 2, "new_stance": 0.1}
    llm = make([], lambda b: {"choices": [{"message": {"content": json.dumps(raw)}}]})
    act = run(llm.structured("s", "p", AgentAction, role="agent"))
    assert (act.target_post_id, act.text, act.reasoning) == (2, None, "")
    assert {"target_post_id", "text", "reasoning"} <= set(AgentAction.model_json_schema()["required"])


def test_agent_action_numeric_text_and_names_become_text():
    from zerkalo.schemas import Segment, Stakeholder

    assert AgentAction.model_validate({"action": "post", "text": 42, "new_stance": 0}).text == "42"
    assert Stakeholder.model_validate({"name": 2024, "role": "", "likely_position": ""}).name == "2024"
    seg = {"name": 18, "share": 0.5, "description": "", "baseline_stance": 0, "susceptibility": 0.5}
    assert Segment.model_validate(seg).name == "18"


@pytest.mark.parametrize("raw", [{"action": "post", "text": True, "new_stance": 0},
                                 {"action": "like", "target_post_id": 2},
                                 {"name": True, "role": "", "likely_position": ""}])
def test_missing_stance_and_boolean_text_still_refused(raw):
    from zerkalo.schemas import Stakeholder

    with pytest.raises(Exception):
        (Stakeholder if "name" in raw else AgentAction).model_validate(raw)


def test_open_weights_key_a_header_cannot_carry_is_named(monkeypatch):
    import pytest

    from zerkalo.config import Models
    from zerkalo.llm import OpenWeightsLLM

    monkeypatch.setenv("ZERKALO_OPEN_WEIGHTS_KEY", "abc”")
    llm = OpenWeightsLLM(Models(), url="http://127.0.0.1:9/v1")
    with pytest.raises(ValueError, match="ZERKALO_OPEN_WEIGHTS_KEY has characters an HTTP header cannot carry"):
        llm._post_json("/chat/completions", {})
