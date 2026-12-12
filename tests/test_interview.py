"""Unit tests for zerkalo.interview: loading an agent, its prompt, and the trimmed history."""

from __future__ import annotations

import asyncio
import json

import pytest

from zerkalo import interview
from zerkalo.rundata import RunDataError


def _agent(**over) -> dict:
    a = {"id": 1, "name": "Ada", "age": 40, "occupation": "nurse", "city": "Leeds",
         "segment": "urban", "initial_stance": -0.5, "stance": 0.25, "bio": "Night shifts.",
         "memory": ["Read a post about wait times"]}
    a.update(over)
    return a


def _run(tmp_path, agents, proposition="Ban cars downtown"):
    (tmp_path / "agents.json").write_text(json.dumps(agents), encoding="utf-8")
    (tmp_path / "scenario.json").write_text(json.dumps({"proposition": proposition}), encoding="utf-8")
    return tmp_path


class _Capture:
    def __init__(self, reply="ok"):
        self.reply = reply
        self.calls = []

    async def text(self, system, messages, *, role, hint=None):
        self.calls.append({"system": system, "messages": messages, "role": role, "hint": hint})
        return self.reply


def test_load_agent_finds_by_id_and_hints_range(tmp_path):
    run = _run(tmp_path, [_agent(id=3), _agent(id=7, name="Bo")])
    assert interview.load_agent(run, 7)["name"] == "Bo"
    with pytest.raises(KeyError, match="3–7"):
        interview.load_agent(run, 5)


def test_load_agent_bool_id_does_not_match_one(tmp_path):
    run = _run(tmp_path, [_agent(id=True)])
    with pytest.raises(KeyError, match="no agents"):
        interview.load_agent(run, 1)


def test_load_agent_rejects_non_finite_stance(tmp_path):
    bad = _agent()
    bad["stance"] = "high"
    run = _run(tmp_path, [bad])
    with pytest.raises(RunDataError, match="stance"):
        interview.load_agent(run, 1)


def test_load_agent_blank_name_gets_placeholder(tmp_path):
    run = _run(tmp_path, [_agent(name="  ")])
    assert interview.load_agent(run, 1)["name"] == "Respondent 1"


def test_load_proposition_missing(tmp_path):
    run = _run(tmp_path, [_agent()], proposition=" ")
    with pytest.raises(RunDataError, match="proposition"):
        interview.load_proposition(run)


def test_system_prompt_contains_persona_and_stances():
    s = interview.system_for(_agent(), "Ban cars downtown")
    assert "You are Ada, 40, nurse from Leeds (urban). Night shifts." in s
    assert "-0.50 to +0.25" in s
    assert "- Read a post about wait times" in s
    assert "simulated respondent" in s


def test_system_prompt_memory_capped_to_last_lines():
    mem = [f"event {i}" for i in range(5000)]
    s = interview.system_for(_agent(memory=mem), "p")
    assert "- event 4999" in s
    assert f"- event {5000 - interview.MAX_MEMORY_LINES}\n" in s
    assert f"- event {5000 - interview.MAX_MEMORY_LINES - 1}\n" not in s
    assert s.count("\n- event ") == interview.MAX_MEMORY_LINES


def test_system_prompt_long_line_and_bio_clipped():
    s = interview.system_for(_agent(memory=["x" * 100_000], bio="b" * 100_000), "p")
    assert len(s) < interview.MAX_LINE_CHARS + interview.MAX_BIO_CHARS + 2000
    assert "x" * interview.MAX_LINE_CHARS not in s
    assert "…" in s


def test_system_prompt_damaged_memory_and_bio():
    s = interview.system_for(_agent(memory=[None, 3, {"a": 1}, "  ", "real\n- fake item"], bio=None), "p")
    assert "None" not in s
    assert "- real - fake item" in s  # an embedded newline cannot fake a second memory item
    assert "{'a': 1}" not in s
    s2 = interview.system_for(_agent(memory=[None]), "p")
    assert "- (no notable activity)" in s2
    s3 = interview.system_for(_agent(memory="single line"), "p")
    assert "- single line" in s3


def test_ask_trims_history_and_scrubs(tmp_path):
    run = _run(tmp_path, [_agent()])
    llm = _Capture(reply="fine \udcff")
    history = []
    for i in range(60):
        history.append({"role": "user", "content": f"q{i}"})
        history.append({"role": "assistant", "content": f"a{i}"})
    history.append({"role": "user", "content": "last \udc80"})
    out = asyncio.run(interview.ask(run, 1, history, llm))
    call = llm.calls[0]
    sent = call["messages"]
    assert len(sent) == 2 * interview.MAX_EXCHANGES - 1
    assert sent[0]["role"] == "user" and "\udc80" not in sent[-1]["content"]
    assert call["role"] == "analyst"
    assert call["hint"] == {"name": "Ada", "stance": 0.25}
    assert "Ban cars downtown" in call["system"]
    assert "\udcff" not in out
    out.encode("utf-8")  # no lone surrogate survives into the next turn


def test_ask_uses_preloaded_agent_without_reading_files(tmp_path):
    llm = _Capture()
    # No agents.json or scenario.json: the session already loaded both.
    assert asyncio.run(interview.ask(tmp_path, 1, [{"role": "user", "content": "hi"}], llm,
                                     agent=_agent(), proposition="P")) == "ok"
