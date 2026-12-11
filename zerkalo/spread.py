"""How the premise travelled: who passed it on, who argued against it, which segments it reached."""

from __future__ import annotations

from typing import Iterable

# How many people each list names.
TOP = 5
# A comment counts as resistance when its author stands at least this far on the other side.
AGAINST = 0.2


def premise_spread(posts: list, agents: Iterable, exposed: set[int], graph, premise_stance: float) -> dict:
    """Read the cascade that started from the premise post(s).

    ``shares`` and ``sharers`` count reposts of the message itself; ``comments`` everything said in
    its threads; ``depth`` the longest chain of people passing it on from one another.
    An amplifier's ``passed_on`` is how many further shares followed from theirs.
    """
    agents = list(agents)
    by_id = {a.id: a for a in agents}
    roots = {p.id for p in posts if p.kind == "premise"}
    thread = [p for p in posts if p.root in roots and p.kind != "premise"]
    shares = [p for p in thread if p.kind == "repost" and p.premise]
    comments = [p for p in thread if p.kind == "comment"]

    depth: dict[int, int] = {i: 0 for i in roots}
    for p in shares:  # posts are in creation order, so a parent is always seen before its child
        depth[p.id] = depth.get(p.parent, 0) + 1
    below: dict[int, int] = {}
    for p in reversed(shares):
        below[p.parent] = below.get(p.parent, 0) + 1 + below.get(p.id, 0)

    def person(agent_id: int, **extra) -> dict:
        a = by_id[agent_id]
        return {"id": a.id, "name": a.name, "segment": a.segment, **extra}

    passed_on: dict[int, int] = {}
    for p in shares:
        passed_on[p.author] = passed_on.get(p.author, 0) + below.get(p.id, 0)
    followers = {i: graph.in_degree(i) for i in passed_on}
    amplifiers = sorted(passed_on, key=lambda i: (-passed_on[i], -followers[i], i))[:TOP]

    sign = (premise_stance > 0) - (premise_stance < 0)
    critics: dict[int, dict] = {}
    for p in comments:
        if sign and p.stance * sign <= -AGAINST:
            c = critics.setdefault(p.author, {"engagement": -1, "comments": 0, "text": ""})
            c["comments"] += 1
            if p.engagement > c["engagement"]:
                c["engagement"], c["text"] = p.engagement, p.text
    loudest = sorted(critics, key=lambda i: (-critics[i]["engagement"], -critics[i]["comments"], i))[:TOP]

    segments: dict[str, dict] = {}
    for a in agents:
        s = segments.setdefault(a.segment, {"n": 0, "exposed": 0, "shared": 0})
        s["n"] += 1
        s["exposed"] += a.id in exposed
        s["shared"] += a.id in passed_on

    return {
        "shares": len(shares),
        "sharers": len(passed_on),
        "comments": len(comments),
        "likes": sum(p.likes for p in posts if p.kind == "premise" or (p.kind == "repost" and p.premise)),
        "depth": max(depth.values(), default=0),
        "amplifiers": [person(i, followers=followers[i], passed_on=passed_on[i]) for i in amplifiers],
        "critics": [person(i, comments=critics[i]["comments"], text=critics[i]["text"]) for i in loudest],
        "segments": {k: {"exposed": round(v["exposed"] / v["n"], 4), "shared": round(v["shared"] / v["n"], 4)}
                     for k, v in segments.items()},
    }


def format_spread(spread: dict) -> str:
    """A few lines for the terminal, with agent ids to hand to `zerkalo interview`."""
    clean = lambda v: " ".join(str(v).split())
    people = lambda n: f"{n:,} {'person' if n == 1 else 'people'}"
    lines = [f"Premise shared by {people(spread['sharers'])} (longest chain {spread['depth']}), "
             f"{spread['comments']:,} comment(s) in its threads"]
    if spread["amplifiers"]:
        lines.append("  amplifiers: " + ", ".join(f"{clean(p['name'])} (#{p['id']})" for p in spread["amplifiers"][:3]))
    if spread["critics"]:
        lines.append("  critics:    " + ", ".join(f"{clean(p['name'])} (#{p['id']})" for p in spread["critics"][:3]))
    return "\n".join(lines)
