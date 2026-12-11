"""Talk to any agent after a run — ask a simulated person why they think what they think."""

from __future__ import annotations

from pathlib import Path

from .llm import LLM
from .personas import MAX_BIO, MAX_SHORT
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


MEMORY_KEEP, MAX_MEMORY_LINE = 10, 1000


def _clip(text, n: int) -> str:
    text = str(text)
    return text if len(text) <= n else text[:n].rstrip() + "…"


def system_for(agent: dict, proposition: str) -> str:
    mem = agent.get("memory")
    mem = [mem] if isinstance(mem, str) else mem if isinstance(mem, list) else []  # damaged run files
    # A run keeps the last MEMORY_KEEP lines, each a short sentence; a hand-edited or damaged
    # agents.json could hold thousands, or a whole document as one line, and every interview
    # question would resend (and bill) all of it.
    memory = "\n".join(f"- {_clip(m, MAX_MEMORY_LINE)}" for m in mem[-MEMORY_KEEP:]) or "- (no notable activity)"
    bio = _clip(agent.get("bio") or "", MAX_BIO)
    name, age, job, city, seg = (_clip(agent[k], MAX_SHORT) for k in ("name", "age", "occupation", "city", "segment"))
    return (
        f"You are {name}, {age}, {job} from {city} ({seg}). {bio}\n"
        f"You have just lived through a public debate about: \"{proposition}\".\n"
        f"Your stance moved from {agent['initial_stance']:+.2f} to {agent['stance']:+.2f} (-1 against … +1 for).\n"
        f"What happened to you during the debate:\n{memory}\n\n"
        "Answer an interviewer in character, briefly and honestly, as this person would. If asked "
        "what would change your mind, give a concrete answer. You are a simulated persona; if asked "
        "directly whether you are real, say you are a simulated respondent."
    )


MAX_EXCHANGES = 20
# One question is resent with every later turn (up to MAX_EXCHANGES); a pasted document
# would be billed again on each of them. Generous for any spoken-style question.
MAX_QUESTION = 4000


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
