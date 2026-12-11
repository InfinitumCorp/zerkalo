"""interview --agent 3,7,12: the same questions to several people, each in their own conversation."""

import pytest

from zerkalo import cli
from zerkalo.cli import main
from zerkalo.llm import ZerkaloLLMError


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("panel")
    f = tmp / "s.yaml"
    f.write_text("name: x\nproposition: p\nn_agents: 40\nn_llm_agents: 4\nrounds: 2\n"
                 "premise: {text: m, inject_round: 1}\n", encoding="utf-8")
    assert main(["run", str(f), "--mock", "--out", str(tmp / "r")]) == 0
    (run,) = (tmp / "r").iterdir()
    return str(run)


def test_everyone_asked_answers_in_the_order_given(saved, capsys):
    capsys.readouterr()
    assert main(["interview", saved, "--agent", "3, 1,3", "--ask", "why?", "--mock"]) == 0
    out = capsys.readouterr().out
    assert out.count("[mock ") == 2  # 3 is asked once
    assert out.index("(#3) ›") < out.index("(#1) ›")


def test_each_person_keeps_their_own_conversation(saved, monkeypatch, capsys):
    questions = iter(["first?", "second?", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(questions))
    seen = []

    async def spy(path, agent_id, history, llm, agent=None, proposition=None):
        seen.append((agent_id, [m["content"] for m in history]))
        if agent_id == 2 and history[-1]["content"] == "first?":
            raise ZerkaloLLMError("rate limited")
        return f"answer from {agent_id}"

    monkeypatch.setattr(cli, "ask", spy)
    assert main(["interview", saved, "--agent", "1,2", "--mock"]) == 0
    assert (1, ["first?", "answer from 1", "second?"]) in seen
    assert (2, ["second?"]) in seen  # the unanswered turn is not replayed, nobody sees another's answers
    out, err = capsys.readouterr()
    assert "(#2): no answer" in out and "rate limited" in err


def test_one_failed_answer_fails_a_scripted_panel_but_prints_the_rest(saved, monkeypatch, capsys):
    async def half(path, agent_id, history, llm, agent=None, proposition=None):
        if agent_id == 2:
            raise ZerkaloLLMError("down")
        return "fine"

    monkeypatch.setattr(cli, "ask", half)
    assert main(["interview", saved, "--agent", "1,2", "--ask", "hi", "--mock"]) == 1
    out, err = capsys.readouterr()
    assert "› fine" in out and "down" in err


def test_unknown_member_is_refused_before_anyone_is_asked(saved, capsys):
    assert main(["interview", saved, "--agent", "1,999", "--ask", "hi", "--mock"]) == 2
    out, err = capsys.readouterr()
    assert "no agent 999" in err and "›" not in out


@pytest.mark.parametrize("bad,message", [("x", "not an agent id"), (",", "needs an agent id"),
                                         (",".join(map(str, range(21))), "at most 20")])
def test_bad_lists(saved, bad, message, capsys):
    with pytest.raises(SystemExit):
        main(["interview", saved, "--agent", bad, "--ask", "hi", "--mock"])
    assert message in capsys.readouterr().err
