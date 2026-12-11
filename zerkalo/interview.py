"""Talk to any agent after a run — ask a simulated person why they think what they think."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .llm import LLM
from .rundata import AGENT_KEYS, RunDataError, _is_number, read_json, require_keys
from .schemas import scrub


def load_agent(run_path: Path, agent_id: int) -> dict:
    path = run_path / "agents.json"
    agents = read_json(path, list)
    for a in agents:
        # A damaged file's "id": true would otherwise match --agent 1 (True == 1 in Python).
        if isinstance(a, dict) and not isinstance(a.get("id"), bool) and a.get("id") == agent_id:
            where = f"{path} agent {agent_id}"
            require_keys(a, AGENT_KEYS, where)
            for k in ("initial_stance", "stance"):
                if not _is_number(a[k]):
                    raise RunDataError(f"{where}: {k} must be a number")
            if not isinstance(a["name"], str) or not a["name"].strip():
                a["name"] = f"Respondent {agent_id}"
            return a
    ids = sorted({a["id"] for a in agents if isinstance(a, dict) and type(a.get("id")) is int})
    hint = f" (agent ids run {ids[0]}–{ids[-1]})" if ids else " (the run has no agents)"
    raise KeyError(f"no agent {agent_id} in {run_path}{hint}")


def system_for(agent: dict, proposition: str) -> str:
    mem = agent.get("memory")
    mem = [mem] if isinstance(mem, str) else mem if isinstance(mem, list) else []  # damaged run files
    memory = "\n".join(f"- {m}" for m in mem) or "- (no notable activity)"
    return (
        f"You are {agent['name']}, {agent['age']}, {agent['occupation']} from {agent['city']} "
        f"({agent['segment']}). {agent.get('bio', '')}\n"
        f"You have just lived through a public debate about: \"{proposition}\".\n"
        f"Your stance moved from {agent['initial_stance']:+.2f} to {agent['stance']:+.2f} (-1 against … +1 for).\n"
        f"What happened to you during the debate:\n{memory}\n\n"
        "Answer an interviewer in character, briefly and honestly, as this person would. If asked "
        "what would change your mind, give a concrete answer. You are a simulated persona; if asked "
        "directly whether you are real, say you are a simulated respondent."
    )


MAX_EXCHANGES = 20


def load_proposition(run_path: Path) -> str:
    """The debated proposition from the run's scenario.json (needed for every answer)."""
    path = run_path / "scenario.json"
    sc = read_json(path, dict)
    if not isinstance(sc.get("proposition"), str) or not sc["proposition"].strip():
        raise RunDataError(f"{path} is missing: proposition")
    return sc["proposition"]


async def ask(run_path: Path, agent_id: int, history: list[dict], llm: LLM, agent: dict | None = None,
              proposition: str | None = None) -> str:
    # An interactive session passes the agent it already loaded: agents.json for a large
    # public is tens of MB and would otherwise be parsed again for every question.
    if agent is None:
        agent = load_agent(run_path, agent_id)
    if proposition is None:
        proposition = load_proposition(run_path)
    # A long interactive session would resend every earlier exchange each turn; keep the
    # last MAX_EXCHANGES. History alternates user/assistant and ends on the new question,
    # so an odd-length tail still starts with a user turn.
    # Scrubbed: a terminal that could not decode a pasted byte hands input() a lone surrogate
    # (surrogateescape), which no UTF-8 request body can carry; every later turn would fail too.
    recent = scrub(history[-(2 * MAX_EXCHANGES - 1):])
    reply = await llm.text(scrub(system_for(agent, proposition)), recent, role="analyst",
                           hint={"name": agent["name"], "stance": agent["stance"]})
    # Free text skips the schemas' scrub; a lone surrogate would break the next turn's request.
    return scrub(reply)


TRANSCRIPT = "interviews.jsonl"


def record(run_path: Path, entries: list[dict]) -> Path:
    """Append answered questions to the run's interviews.jsonl. Every answer is a paid model call
    that was otherwise gone once the terminal closed. Appended (one JSON object per line) and
    flushed to disk at once, so a session stopped later keeps everything answered so far."""
    path = Path(run_path) / TRANSCRIPT
    if not entries:
        return path
    text = "".join(json.dumps(scrub(e), ensure_ascii=False) + "\n" for e in entries)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        if f.tell() > 0:
            # A line torn by a crash mid-write would otherwise swallow the first new entry.
            with open(path, "rb") as r:
                r.seek(-1, os.SEEK_END)
                if r.read(1) != b"\n":
                    text = "\n" + text
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    return path


def read_log(run_path: Path) -> tuple[list[dict], list[int]]:
    """The entries of a run's interviews.jsonl and the numbers of the lines that are not one (a line
    torn by a crash, a hand edit). Damaged lines are skipped rather than costing the whole log.
    No file: no entries."""
    path = Path(run_path) / TRANSCRIPT
    if not path.exists():
        return [], []
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").split("\n")
    except OSError as e:
        raise RunDataError(f"{path} cannot be read: {e.strerror or e}") from e
    rows, skipped = [], []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            row = None
        if isinstance(row, dict):
            rows.append(scrub(row))
        else:
            skipped.append(n)
    return rows, skipped


def earlier(run_path: Path, agent_ids, mock: bool) -> tuple[dict[int, list[dict]], list[int]]:
    """Each agent's earlier conversation from interviews.jsonl, oldest first, as the alternating
    user/assistant turns ``ask`` takes. Mock answers are placeholders: they are only carried on in a
    mock interview, and a mock interview never carries on a real one. Also returns the damaged lines."""
    wanted = set(agent_ids)
    turns: dict[int, list[dict]] = {i: [] for i in agent_ids}
    rows, skipped = read_log(run_path)
    for e in rows:
        i, q, r = e.get("agent"), e.get("question"), e.get("answer")
        if type(i) is not int or i not in wanted or bool(e.get("mock")) != mock:
            continue
        if not (isinstance(q, str) and q.strip() and isinstance(r, str) and r.strip()):
            continue
        turns[i] += [{"role": "user", "content": q}, {"role": "assistant", "content": r}]
    return turns, skipped
