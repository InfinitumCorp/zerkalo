"""What ClaudeLLM sends depends on the model: some refuse `effort` or have no server-side fallback."""

import asyncio
from types import SimpleNamespace

import pytest

from zerkalo.config import Models
from zerkalo.llm import FALLBACK_BETA, ClaudeLLM
from zerkalo.schemas import PersonaBatch


class Recorder:
    def __init__(self):
        self.sent = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self.parse, create=self.create))

    async def parse(self, **kw):
        self.sent.append(kw)
        return SimpleNamespace(usage=None, stop_reason="end_turn", parsed_output=PersonaBatch(personas=[]))

    async def create(self, **kw):
        self.sent.append(kw)
        return SimpleNamespace(usage=None, stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text="hi")])


@pytest.mark.parametrize("model,effort,fallback", [
    ("claude-opus-5-5", True, True),
    ("claude-sonnet-5-5", True, True),
    ("claude-haiku-5-5", True, False),
    ("claude-haiku-4-5", False, False),
    ("claude-sonnet-4-5", False, False),
    ("claude-sonnet-4-6", True, False),
    ("claude-fable-5-2", True, True),
])
def test_both_kinds_of_call_send_only_what_the_model_takes(model, effort, fallback):
    client = Recorder()
    llm = ClaudeLLM(Models(agent=model, analyst=model, agent_effort="low", analyst_effort="low"), client=client)
    asyncio.run(llm.structured("s", "p", PersonaBatch, role="agent"))
    asyncio.run(llm.text("s", [{"role": "user", "content": "q"}], role="analyst"))
    assert len(client.sent) == 2
    for kw in client.sent:
        assert kw["model"] == model
        assert kw.get("output_config") == ({"effort": "low"} if effort else None)
        assert kw.get("fallbacks") == ("default" if fallback else None)
        assert kw.get("betas") == ([FALLBACK_BETA] if fallback else None)
