"""Interview answers are kept in the run's interviews.jsonl, and export writes them as interviews.csv."""

import json
import os

import pytest

from zerkalo import cli
from zerkalo.cli import main
from zerkalo.interview import record
from zerkalo.llm import ZerkaloLLMError


@pytest.fixture()
def run(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("name: x\nproposition: p\nn_agents: 30\nn_llm_agents: 3\nrounds: 2\n"
                 "premise: {text: m, inject_round: 1}\n", encoding="utf-8")
    assert main(["run", str(f), "--mock", "--out", str(tmp_path / "r")]) == 0
    (path,) = (tmp_path / "r").iterdir()
    return path


def lines(path):
    return [json.loads(x) for x in (path / "interviews.jsonl").read_text(encoding="utf-8").splitlines()]


def test_each_answer_is_appended_with_who_answered_what(run, capsys):
    assert main(["interview", str(run), "--agent", "1,2", "--ask", "why?", "--mock"]) == 0
    assert main(["interview", str(run), "--agent", "2", "--ask", "and now?", "--mock"]) == 0
    got = lines(run)
    assert [(e["agent"], e["question"]) for e in got] == [(1, "why?"), (2, "why?"), (2, "and now?")]
    assert all(e["mock"] is True and e["answer"].startswith("[mock ") for e in got)
    assert got[0]["session"] == got[1]["session"]
    agents = {a["id"]: a for a in json.loads((run / "agents.json").read_text(encoding="utf-8"))}
    assert got[0]["name"] == agents[1]["name"] and got[0]["segment"] == agents[1]["segment"]
    out, err = capsys.readouterr()
    assert "answers saved to" in err and "interviews.jsonl" not in out  # stdout stays the answers alone


def test_no_save_writes_nothing(run):
    assert main(["interview", str(run), "--agent", "1", "--ask", "why?", "--mock", "--no-save"]) == 0
    assert not (run / "interviews.jsonl").exists()


def test_an_unanswered_question_is_not_recorded_but_the_answers_are(run, monkeypatch):
    async def half(path, agent_id, history, llm, agent=None, proposition=None):
        if agent_id == 2:
            raise ZerkaloLLMError("down")
        return "fine"

    monkeypatch.setattr(cli, "ask", half)
    assert main(["interview", str(run), "--agent", "1,2", "--ask", "hi", "--mock"]) == 1
    assert [(e["agent"], e["answer"]) for e in lines(run)] == [(1, "fine")]


def test_interactive_answers_are_saved_as_they_come(run, monkeypatch):
    questions = iter(["first?", "second?"])

    def ask_then_stop(*_):
        try:
            return next(questions)
        except StopIteration:
            raise KeyboardInterrupt from None  # Ctrl+C at the third prompt

    monkeypatch.setattr("builtins.input", ask_then_stop)
    assert main(["interview", str(run), "--agent", "1", "--mock"]) == 130  # main turns Ctrl+C into 130
    assert [e["question"] for e in lines(run)] == ["first?", "second?"]


def test_a_read_only_folder_warns_once_and_the_interview_goes_on(run, monkeypatch, capsys):
    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(cli, "record", refuse)
    questions = iter(["first?", "second?", ""])
    monkeypatch.setattr("builtins.input", lambda *_: next(questions))
    assert main(["interview", str(run), "--agent", "1", "--mock"]) == 0
    out, err = capsys.readouterr()
    assert out.count("[mock ") == 2 and err.count("could not save") == 1 and len(calls) == 1
    assert "answers saved" not in err


def test_record_starts_a_new_line_after_a_torn_one(tmp_path):
    (tmp_path / "interviews.jsonl").write_bytes(b'{"agent": 1, "ans')
    record(tmp_path, [{"agent": 2, "answer": "ok"}])
    last = (tmp_path / "interviews.jsonl").read_text(encoding="utf-8").split("\n")[-2]
    assert json.loads(last) == {"agent": 2, "answer": "ok"}


def test_export_writes_interviews_csv_and_skips_damaged_lines(run, capsys):
    assert main(["export", str(run)]) == 0
    assert not (run / "interviews.csv").exists()  # nobody interviewed yet: no empty file
    assert main(["interview", str(run), "--agent", "1", "--ask", "=SUM(A1)", "--mock"]) == 0
    with open(run / "interviews.jsonl", "a", encoding="utf-8") as f:
        f.write("not json\n[1, 2]\n")
    capsys.readouterr()
    assert main(["export", str(run)]) == 0
    out, err = capsys.readouterr()
    assert "interviews.csv" in out and "left out 2 damaged line(s)" in err and "line 2, 3" in err
    csv = (run / "interviews.csv").read_text(encoding="utf-8-sig").splitlines()
    assert csv[0].startswith("at,session,agent,name,segment,stance,question,answer")
    assert len(csv) == 2 and ",'=SUM(A1)," in csv[1]


def test_export_needs_no_interviews_file_to_be_readable(run, tmp_path):
    (run / "interviews.jsonl").mkdir()  # a folder where the log should be: not a file, so not exported
    assert main(["export", str(run), "--out", str(tmp_path / "x")]) == 0
    assert sorted(os.listdir(tmp_path / "x")) == ["agents.csv", "posts.csv", "timeline.csv"]


def capture(monkeypatch):
    seen = {}

    async def fake(path, agent_id, history, llm, agent=None, proposition=None):
        seen[agent_id] = [dict(t) for t in history]
        return f"answer {len(history) // 2 + 1}"

    monkeypatch.setattr(cli, "ask", fake)
    return seen


def test_continue_carries_on_each_persons_own_conversation(run, monkeypatch, capsys):
    seen = capture(monkeypatch)
    assert main(["interview", str(run), "--agent", "1,2", "--ask", "first?"]) == 0
    assert main(["interview", str(run), "--agent", "2", "--ask", "only you?"]) == 0
    assert main(["interview", str(run), "--agent", "1,2", "--ask", "now?", "--continue"]) == 0
    assert [t["content"] for t in seen[1]] == ["first?", "answer 1", "now?"]
    assert [t["content"] for t in seen[2]] == ["first?", "answer 1", "only you?", "answer 1", "now?"]
    err = capsys.readouterr().err
    assert "1 earlier answer\n" in err and "2 earlier answers" in err


def test_without_continue_a_new_session_starts_afresh(run, monkeypatch):
    seen = capture(monkeypatch)
    assert main(["interview", str(run), "--agent", "1", "--ask", "first?"]) == 0
    assert main(["interview", str(run), "--agent", "1", "--ask", "again?"]) == 0
    assert [t["content"] for t in seen[1]] == ["again?"]


def test_continue_never_mixes_mock_and_real_answers(run, monkeypatch, capsys):
    seen = capture(monkeypatch)
    assert main(["interview", str(run), "--agent", "1", "--ask", "mocked?", "--mock"]) == 0
    assert main(["interview", str(run), "--agent", "1", "--ask", "real?", "--continue"]) == 0
    assert [t["content"] for t in seen[1]] == ["real?"]
    assert "no earlier answers from" in capsys.readouterr().err
    assert main(["interview", str(run), "--agent", "1", "--ask", "mock again?", "--mock", "--continue"]) == 0
    assert [t["content"] for t in seen[1]] == ["mocked?", "answer 1", "mock again?"]


def test_continue_skips_damaged_and_foreign_lines(run, monkeypatch, capsys):
    seen = capture(monkeypatch)
    with open(run / "interviews.jsonl", "w", encoding="utf-8") as f:
        f.write('{"agent": 1, "question": "kept?", "answer": "yes"}\n'
                'torn {"agent\n'
                '{"agent": true, "question": "bool id", "answer": "no"}\n'
                '{"agent": 1, "question": "", "answer": "no question"}\n'
                '{"agent": 1, "question": "no answer", "answer": null}\n'
                '{"agent": 3, "question": "someone else", "answer": "no"}\n')
    assert main(["interview", str(run), "--agent", "1", "--ask", "next?", "--continue", "--no-save"]) == 0
    assert [t["content"] for t in seen[1]] == ["kept?", "yes", "next?"]
    assert "left out 1 damaged line(s)" in capsys.readouterr().err
