"""Talk to any agent after a run — ask a simulated person why they think what they think."""

from __future__ import annotations

from pathlib import Path

from . import inf5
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


# A run keeps each agent's last 10 memory lines (Agent.remember). A hand-edited or damaged
# agents.json can hold thousands, or a multi-megabyte line, and the whole system prompt is
# resent with every question: keep the same last 10 and cut each line and the bio short.
MAX_MEMORY_LINES = 10
MAX_LINE_CHARS = 500
MAX_BIO_CHARS = 2000


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())  # a newline inside a memory line would fake a new list item
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def system_for(agent: dict, proposition: str) -> str:
    mem = agent.get("memory")
    mem = [mem] if isinstance(mem, str) else mem if isinstance(mem, list) else []  # damaged run files
    # Only text lines: a damaged file's null/number/object entries are not things that happened.
    lines = [_clip(m, MAX_LINE_CHARS) for m in mem if isinstance(m, str) and m.strip()]
    memory = "\n".join(f"- {m}" for m in lines[-MAX_MEMORY_LINES:]) or "- (no notable activity)"
    bio = agent.get("bio")
    bio = _clip(bio, MAX_BIO_CHARS) if isinstance(bio, str) else ""  # "bio": null printed "None"
    return (
        f"You are {agent['name']}, {agent['age']}, {agent['occupation']} from {agent['city']} "
        f"({agent['segment']}). {bio}\n"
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
