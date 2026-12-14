"""Step 3 — rehearse the scenario.

Each round, a share of the public comes online, reads a feed built from the accounts it
follows plus what is trending, and acts (post / repost / comment / like / ignore) while its
stance toward the proposition shifts. Decisions within a round are made on the same snapshot
and applied together, so agent order never matters.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import networkx as nx

from .config import Premise, Scenario, segment_key
from .geo import maybe_annotate
from .llm import LLM, MockLLM, ZerkaloLLMError, gather_or_cancel, premise_strength
from .network import build_graph
from .personas import Agent, build_population
from .public import Public
from .rundata import ensure_dir, write_artifact
from .schemas import AgentAction, WorldModel, clamp
from .spread import premise_spread
from .world import build_world

SOURCE_ID = -1
SUPPORT, OPPOSE = 0.2, -0.2
# Prompt asks for 280 characters; leave room for scripts that run long, but never let one post flood every feed.
MAX_TEXT, MAX_REASONING = 600, 300
# This many agent decisions failing without one ever succeeding means the model is unreachable or
# misnamed: carrying on would produce a rule-model run that reads like a forecast.
DEAD_MODEL_CALLS = 25

AGENT_SYSTEM = (
    "You are role-playing one ordinary member of the public inside Zerkalo, a social simulation used "
    "to forecast how opinion forms. Stay in character: react the way this specific person plausibly "
    "would, given their background, values, certainty and what they have just seen. Most people "
    "change their minds slowly, ignore most content and rarely post. Do not be persuaded just "
    "because something is repeated, and do push back when a post conflicts with your values."
)


@dataclass
class Post:
    id: int
    round: int
    author: int
    author_name: str
    kind: str  # post | repost | comment | premise
    text: str
    stance: float
    parent: int | None = None
    root: int | None = None
    premise: bool = False
    likes: int = 0
    reposts: int = 0
    comments: int = 0

    @property
    def engagement(self) -> int:
        return self.likes + 2 * self.reposts + 2 * self.comments


@dataclass
class AgentCalls:
    """Outcome of the agent LLM calls, shared by a simulation and all its forks."""
    answered: int = 0
    failed: int = 0
    last_error: str = ""

    def check(self) -> None:
        if not self.answered and self.failed >= DEAD_MODEL_CALLS:
            raise ZerkaloLLMError(
                f"stopping: all {self.failed} agent decisions so far failed, so the result would come from "
                f"the rule model alone. Check models.agent and your credentials (or set n_llm_agents: 0 "
                f"for a rule-only rehearsal). Last error: {self.last_error}")


@dataclass
class RunResult:
    scenario: Scenario
    premise: Premise | None
    world: WorldModel
    agents: list[Agent]
    posts: list[Post]
    timeline: list[dict]
    usage: dict = field(default_factory=dict)
    failures: int = 0
    decisions: int = 0  # agent decisions the LLM was asked for; ``failures`` of them fell back to the rule model
    last_error: str = ""  # what the latest of those failures said (not saved: it is for the console)
    seed: int = 0
    replicates: list[dict] = field(default_factory=list)  # summaries of the same run on further seeds
    spread: dict | None = None  # how the premise travelled; None for a no-premise baseline
    graph_seed: int | None = None  # what the follow graph was built from, when not the scenario's random_seed
    mock: bool = False  # made with the offline mock: the numbers are synthetic, whatever they look like
    answered_by: dict[str, int] = field(default_factory=dict)  # model calls per backend, like ``usage``
    planned_rounds: int | None = None  # set when the run was stopped: ``timeline`` holds fewer rounds than this

    # ---- analysis -------------------------------------------------------------
    def summary(self) -> dict:
        tl = self.timeline
        base, final = tl[0], tl[-1]
        sign = 1 if self.scenario.goal == "increase" else -1
        deltas = [(tl[i]["support"] - tl[i - 1]["support"]) * sign for i in range(1, len(tl))]
        tip = (deltas.index(max(deltas)) + 1) if deltas and max(deltas) > 0 else None
        segs = {}
        for a in self.agents:
            s = segs.setdefault(a.segment, {"n": 0, "initial": 0.0, "final": 0.0})
            s["n"] += 1
            s["initial"] += a.initial_stance
            s["final"] += a.stance
        for s in segs.values():
            s["initial"] = round(s["initial"] / s["n"], 3)
            s["final"] = round(s["final"] / s["n"], 3)
        movers = sorted(self.agents, key=lambda a: abs(a.stance - a.initial_stance), reverse=True)[:5]
        top = sorted((p for p in self.posts if p.kind != "repost"), key=lambda p: p.engagement, reverse=True)[:8]
        return {
            "scenario": self.scenario.name,
            "proposition": self.scenario.proposition,
            "goal": self.scenario.goal,
            "premise": self.premise.model_dump() if self.premise else None,
            "agents": len(self.agents),
            "llm_agents": sum(a.is_llm for a in self.agents),
            "rounds": len(tl) - 1,
            "run_seed": self.seed,
            "baseline_support": base["support"],
            "final_support": final["support"],
            "final_oppose": final["oppose"],
            "support_delta": round(final["support"] - base["support"], 4),
            "mean_stance_delta": round(final["mean"] - base["mean"], 4),
            "final_polarization": final["polarization"],
            "exposure": final["exposed"],
            "tipping_round": tip,
            "segments": segs,
            "top_posts": [{"id": p.id, "round": p.round, "author": p.author_name, "kind": p.kind, "text": p.text,
                           "stance": round(p.stance, 2), "engagement": p.engagement} for p in top],
            "biggest_movers": [{"id": a.id, "name": a.name, "segment": a.segment,
                                "from": round(a.initial_stance, 2), "to": round(a.stance, 2)} for a in movers],
            "llm_decisions": self.decisions,
            "llm_failures": self.failures,
            "usage": self.usage,
            **({"mock": True} if self.mock else {}),
            **({"stopped_early": {"planned_rounds": self.planned_rounds}} if self.planned_rounds else {}),
            **({"answered_by": self.answered_by} if self.answered_by else {}),
            **({"spread": self.spread} if self.spread else {}),
            **({"ensemble": self.ensemble()} if self.replicates else {}),
        }

    def ensemble(self) -> dict:
        """Spread of the final outcome over this run and its replays on further seeds
        (empty without replays)."""
        if not self.replicates:
            return {}
        runs = [{"seed": self.seed, "final_support": self.timeline[-1]["support"],
                 "final_oppose": self.timeline[-1]["oppose"], "llm_failures": self.failures}]
        runs += [{"seed": s["run_seed"], **{k: s[k] for k in ("final_support", "final_oppose", "llm_failures")}}
                 for s in self.replicates]
        sup = [r["final_support"] for r in runs]
        return {
            "seeds": len(runs),
            "final_support_mean": round(statistics.fmean(sup), 4),
            "final_support_min": min(sup),
            "final_support_max": max(sup),
            "final_support_stdev": round(statistics.stdev(sup), 4),
            "final_oppose_mean": round(statistics.fmean(r["final_oppose"] for r in runs), 4),
            "runs": runs,
        }

    # ---- persistence ----------------------------------------------------------
    def save(self, out_dir: str | Path) -> Path:
        d = ensure_dir(Path(out_dir))
        # Each file is swapped in whole: an interrupted save must not leave a truncated summary.json
        # (or agents.json) that `report` and `interview` later refuse as damaged JSON.
        # inf512-v1 encryption at rest when INF512_MASTER_KEY is set; plaintext otherwise.
        dump = lambda name, obj: write_artifact(d / name, json.dumps(obj, ensure_ascii=False, indent=2))
        saved = json.loads(self.scenario.model_dump_json(exclude={"base_dir", "geo_routing"}))
        if self.graph_seed is not None and self.graph_seed != self.scenario.random_seed:
            saved["graph_seed"] = self.graph_seed  # a reused public keeps its own graph; `--public` needs it back
        dump("scenario.json", saved)
        dump("world.json", self.world.model_dump())
        dump("agents.json", [a.to_dict() for a in self.agents])
        dump("timeline.json", self.timeline)
        summary = self.summary()
        # Before summary.json, which says whether to look for it: a save over an earlier one (seeds
        # added on --resume) that is interrupted between the two must stay readable.
        if self.replicates:
            first = {k: v for k, v in summary.items() if k != "ensemble"}
            write_artifact(d / "replicates.json", json.dumps([first, *self.replicates], ensure_ascii=False, indent=2))
        dump("summary.json", summary)
        write_artifact(d / "posts.jsonl", "".join(json.dumps(_post_dict(p), ensure_ascii=False) + "\n" for p in self.posts))
        maybe_annotate(d, self.scenario, self.posts)
        return d


class Simulation:
    _DEFAULT = object()

    def __init__(self, scenario: Scenario, llm: LLM, premise: "Premise | None | object" = _DEFAULT):
        """premise: omit to use the scenario's premise; pass None for a no-premise baseline."""
        self.sc = scenario
        self.llm = llm
        self.premise = scenario.premise if premise is Simulation._DEFAULT else premise
        self.world: WorldModel | None = None
        self.agents: list[Agent] = []
        self.graph: nx.DiGraph | None = None
        self.graph_seed: int | None = None
        # Tokens the world and persona calls cost; counted in this simulation's own run, not in forks
        # (compare's variants share one setup, which would otherwise be counted once per variant).
        self.setup_usage: dict[str, int] = {}
        self.setup_answers: dict[str, int] = {}
        self.calls = AgentCalls()

    async def setup(self) -> None:
        before, answers = chain_usage(self.llm), chain_answers(self.llm)
        self.world = await build_world(self.sc, self.llm)
        self.agents = await build_population(self.sc, self.world, self.llm)
        self.graph_seed = self.sc.random_seed
        self.graph = build_graph(self.agents, self.graph_seed)
        self.setup_usage = {k: v - before.get(k, 0) for k, v in chain_usage(self.llm).items()}
        self.setup_answers = {k: v - answers.get(k, 0) for k, v in chain_answers(self.llm).items()}

    async def prepare(self, public: "Public | None" = None) -> None:
        """Build the world and the people, or take over those of an earlier run (no model calls)."""
        if public is None:
            await self.setup()
            return
        self.world, self.agents = public.world, [a.copy() for a in public.agents]
        self.graph_seed = public.graph_seed
        self.graph = build_graph(self.agents, self.graph_seed)

    def fork(self, premise: Premise | None) -> "Simulation":
        """Same world, same public, same graph, different premise (for A/B tests)."""
        s = Simulation(self.sc, self.llm, premise)
        # Each variant needs its own agents (stances and memory change as it runs). Agent.copy is
        # copy.deepcopy for an agent (every field a plain value or a list of strings) at a fraction of
        # its cost, which was ~1/8 of a large public's compare run.
        s.world, s.graph, s.agents = self.world, self.graph, [a.copy() for a in self.agents]
        s.graph_seed = self.graph_seed
        s.calls = self.calls  # a model that has answered for one variant is not dead for the next
        return s

    # ---------------------------------------------------------------------------
    async def run(self, progress: Callable[[dict], None] | None = None, run_seed: int | None = None,
                  on_stop: Callable[[RunResult], None] | None = None) -> RunResult:
        """on_stop: called with the rounds that did finish when a later one is stopped (Ctrl+C, an
        error) or ``progress`` raises, so that paid-for rounds can be saved. Not called before the
        first round finishes. Its ``planned_rounds`` is None when every round had finished.

        run_seed: seed for this run's randomness (who is online, whom the source reaches, the
        crowd's choices); the scenario's random_seed by default. World, public and graph are not
        affected by it."""
        if self.world is None:
            await self.setup()
        # This run's tokens (plus its own setup's): compare forks share one LLM, whose counters keep running.
        before, answers = chain_usage(self.llm), chain_answers(self.llm)
        sc, g = self.sc, self.graph
        seed = sc.random_seed if run_seed is None else run_seed
        rng = random.Random(seed * 7919 + 1)
        posts: list[Post] = []
        source_followers: set[int] = set()
        exposed: set[int] = set()
        done: set[tuple[int, str, int]] = set()  # likes and reposts already made: (agent, action, post)
        failures = decisions_asked = 0
        last_error = ""
        timeline = [self._snapshot(0, posts, exposed)]
        if progress:
            progress(timeline[-1])

        pr = self.premise
        if pr:
            public = self.agents
            if pr.audience:  # a targeted source: `reach` is a share of the segments it is aimed at
                wanted = {segment_key(x) for x in pr.audience}
                public = [a for a in self.agents if segment_key(a.segment) in wanted]
            n = round(pr.reach * len(public))
            ranked = sorted(public, key=lambda a: a.influence, reverse=True)
            top = [a.id for a in ranked[: n // 2]]
            rest = [a.id for a in ranked[n // 2:]]
            # separate stream, so variants keep the same activity/decision randomness (common random numbers)
            frng = random.Random(seed * 31 + 5)
            source_followers = set(top) | set(frng.sample(rest, min(len(rest), n - len(top))))
        strength = premise_strength(pr.text) if pr else 0.0

        def result(posts: list[Post], exposed: set[int], failed: int, asked: int,
                   planned: int | None = None) -> RunResult:
            after = chain_usage(self.llm)
            usage = {k: v - before.get(k, 0) + self.setup_usage.get(k, 0) for k, v in after.items()}
            answered = {k: v - answers.get(k, 0) + self.setup_answers.get(k, 0)
                        for k, v in chain_answers(self.llm).items()}
            spread = premise_spread(posts, self.agents, exposed, g, pr.stance) if pr else None
            return RunResult(self.sc, pr, self.world, self.agents, posts, timeline, usage=usage, failures=failed,
                             decisions=asked, last_error=last_error, seed=seed, spread=spread,
                             graph_seed=self.graph_seed, mock=isinstance(self.llm, MockLLM),
                             answered_by={k: v for k, v in answered.items() if v}, planned_rounds=planned)

        def hand_over(*finished, planned: int | None) -> None:
            if on_stop:
                try:
                    on_stop(result(*finished, planned=planned))
                except OSError:
                    pass  # the error that stopped the run is the one to report

        for r in range(1, sc.rounds + 1):
            # What the finished rounds left behind, in case this one is stopped part-way.
            kept = (len(posts), set(exposed), failures, decisions_asked)
            if pr and r == pr.inject_round:
                posts.append(Post(id=len(posts), round=r, author=SOURCE_ID, author_name=pr.source, kind="premise",
                                  text=pr.text, stance=pr.stance, root=len(posts), premise=True))
                posts[-1].root = posts[-1].id

            active = [a for a in self.agents if rng.random() < sc.active_fraction * a.activity]
            # Every feed this round reads the same posts: window and rank them once, not per agent.
            recent = [p for p in posts if p.round >= r - 3]
            hot = sorted(recent, key=lambda p: p.engagement, reverse=True)
            by_author = _by_author(recent)
            feeds = {a.id: self._feed(a, recent, source_followers, g, hot, by_author) for a in active}
            for a in active:
                if any(p.premise for p in feeds[a.id]):
                    exposed.add(a.id)

            async def decide(a: Agent):
                feed = feeds[a.id]
                if a.is_llm:
                    nonlocal failures, decisions_asked, last_error
                    decisions_asked += 1
                    try:
                        act = await self._llm_decide(a, feed, pr, strength)
                    except ZerkaloLLMError as e:
                        failures += 1
                        self.calls.failed += 1
                        last_error = self.calls.last_error = " ".join(str(e).split())[:300]
                    else:
                        self.calls.answered += 1
                        return a, self._sanitise(act, feed)
                # Per-agent, per-round stream: a fallback after a failed LLM call runs in network-completion
                # order, so drawing from the shared rng would make the run irreproducible and shift later rounds.
                return a, self._rule_decide(a, feed, random.Random(f"{seed}:{r}:{a.id}"))

            try:
                decisions = await gather_or_cancel(*(decide(a) for a in active))
            except BaseException:  # includes Ctrl+C. Nothing of this round has been applied to anyone yet
                if r > 1:
                    n_posts, seen, failed, asked = kept
                    hand_over(posts[:n_posts], seen, failed, asked, planned=sc.rounds)
                raise
            self.calls.check()
            for a, act in decisions:
                self._apply(a, act, posts, r, done)

            snap = self._snapshot(r, posts, exposed)
            timeline.append(snap)
            if progress:
                try:
                    progress(snap)
                except BaseException:  # e.g. a closed pipe under `| head`: this round is finished and paid for
                    hand_over(posts, exposed, failures, decisions_asked,
                              planned=sc.rounds if r < sc.rounds else None)
                    raise

        return result(posts, exposed, failures, decisions_asked)

    # ---------------------------------------------------------------------------
    def _feed(self, a: Agent, recent: list[Post], src: set[int], g: nx.DiGraph, hot: list[Post],
              by_author: dict[int, list[Post]] | None = None) -> list[Post]:
        """``recent``: this round's window of posts; ``hot``: the same posts by engagement (stable sort);
        ``by_author``: the same posts grouped by author (built from ``recent`` when not given)."""
        if by_author is None:
            by_author = _by_author(recent)
        sees_source = a.id in src
        # Only the accounts this agent follows (plus the source, if it follows it): scanning every
        # recent post for every active agent made a large public's rounds quadratic. Sorted by id,
        # this is the order a scan of ``recent`` gave, so the stable sort below picks the same posts.
        authors = set(g.successors(a.id)) | ({SOURCE_ID} if sees_source else set())
        authors.discard(a.id)
        mine = sorted((p for au in authors for p in by_author.get(au, ())), key=lambda p: p.id)
        # Dropping one's own posts from a stable sort keeps the order sorting the rest would give.
        # The source's post trends only once someone has engaged with it. Otherwise, in a round with
        # few posts (inject_round 1), the unengaged premise filled everyone's trending slot and the
        # premise's `reach` stopped mattering: every reach gave the same exposure.
        trending = []
        for p in hot:
            if p.author != a.id and (p.author != SOURCE_ID or p.engagement > 0 or sees_source):
                trending.append(p)
                if len(trending) == 2:
                    break
        seen, feed = set(), []
        for p in sorted(mine, key=lambda p: (p.round, p.engagement), reverse=True)[:6] + trending:
            if p.id not in seen:
                seen.add(p.id)
                feed.append(p)
        return feed

    def _feed_mean(self, feed: list[Post], by_author: dict[int, float] | None = None) -> float:
        if not feed:
            return 0.0
        w = [1.0 + (2.0 if p.premise else 0.0) + 0.1 * p.engagement for p in feed]
        return sum(p.stance * wi for p, wi in zip(feed, w)) / sum(w)

    async def _llm_decide(self, a: Agent, feed: list[Post], pr: Premise | None, strength: float) -> AgentAction:
        lines = "\n".join(
            f"[{p.id}] {p.author_name}{' (reposted)' if p.kind == 'repost' else ''}: {p.text}  "
            f"({p.likes} likes, {p.reposts} reposts)" for p in feed
        ) or "(your feed is quiet)"
        memory = "\n".join(f"- {m}" for m in a.memory[-6:]) or "- (nothing yet)"
        prompt = f"""You are {a.name}, {a.age}, {a.occupation} from {a.city}. Segment: {a.segment}.
About you: {a.bio}
Values: {', '.join(a.values) or 'n/a'}. You get news from: {', '.join(a.media_diet) or 'n/a'}. You write like: {a.voice}.

The public debate is about: "{self.sc.proposition}"
Your current stance is {a.stance:+.2f} on a scale from -1 (strongly against) to +1 (strongly for); your certainty is {a.certainty:.2f} (0-1).

What you remember recently:
{memory}

Your feed right now:
{lines}

Decide what you do next. action is one of post, repost, comment, like, ignore.
- target_post_id: the [id] you repost/comment/like, else null.
- text: your post or comment written in {self.sc.language} in your own voice (max 280 chars), else null.
- new_stance: your stance after this moment, in [-1, 1]. Small moves are normal; big swings need a strong reason.
- reasoning: one short sentence on why."""
        hint = {"stance": a.stance, "certainty": a.certainty, "feed_mean": self._feed_mean(feed),
                "feed_ids": [p.id for p in feed], "premise_in_feed": any(p.premise for p in feed),
                "premise_strength": strength, "premise_stance": pr.stance if pr else 0.0}
        return await self.llm.structured(AGENT_SYSTEM, prompt, AgentAction, role="agent", hint=hint)

    @staticmethod
    def _sanitise(act: AgentAction, feed: list[Post]) -> AgentAction:
        """A model can only act on posts it was shown, and its text feeds every later prompt:
        an id outside the feed is dropped and over-long text is cut."""
        ids = {p.id for p in feed}
        target = act.target_post_id if act.target_post_id in ids else None
        text = act.text.strip()[:MAX_TEXT] if isinstance(act.text, str) else None
        return act.model_copy(update={"target_post_id": target, "text": text or None,
                                      "reasoning": (act.reasoning or "").strip()[:MAX_REASONING]})

    def _rule_decide(self, a: Agent, feed: list[Post], rng: random.Random) -> AgentAction:
        """Bounded-confidence update for the procedural crowd."""
        s = a.stance
        if feed:
            fm = self._feed_mean(feed)
            d = fm - s
            eps = 0.45 + 0.9 * (1 - a.certainty)
            if abs(d) < eps:
                s += 0.3 * a.susceptibility * (1 - 0.5 * a.certainty) * d
            else:  # too far from my view: mild backfire
                s -= 0.04 * a.certainty * (1 if d > 0 else -1)
        s = clamp(s + rng.gauss(0, 0.01))
        aligned = [p for p in feed if abs(p.stance - s) < 0.35]
        roll = rng.random()
        if aligned and roll < 0.35:
            return _rule_action("like", rng.choice(aligned).id, None, s)
        if aligned and roll < 0.35 + 0.12 * (1 + a.influence):
            return _rule_action("repost", max(aligned, key=lambda p: p.engagement).id, None, s)
        if roll > 0.93:
            word = "support" if s > SUPPORT else "oppose" if s < OPPOSE else "am unsure about"
            return _rule_action("post", None, f"I {word} this.", s)
        return _rule_action("ignore", None, None, s)

    def _apply(self, a: Agent, act: AgentAction, posts: list[Post], r: int,
               done: set[tuple[int, str, int]] | None = None) -> None:
        """done: the likes and reposts made so far in this run, updated here."""
        old = a.stance
        # A non-finite stance from a model is noise, not a signal: keep the current view.
        a.stance = clamp(act.new_stance) if math.isfinite(act.new_stance) else old
        target = posts[act.target_post_id] if act.target_post_id is not None and 0 <= act.target_post_id < len(posts) else None
        action = act.action
        if target and action in ("like", "repost"):
            # A post stays in feeds for several rounds, but one account likes or shares a message once:
            # counting every repeat inflated engagement, which decides what trends and what tops the report.
            original = self._original(target, posts)
            key = (a.id, action, original.id)
            if (done is not None and key in done) or (action == "repost" and original.author == a.id):
                action = "ignore"
            elif done is not None:
                done.add(key)
        # An action with nothing to act on (a repost of a post outside the feed, a comment with no words)
        # did not happen; remembering it as done would tell the agent it did something it never did.
        if (action == "post" and not act.text) or (action in ("repost", "like") and not target) \
                or (action == "comment" and not (target and act.text)):
            action = "ignore"
        if action == "post" and act.text:
            posts.append(Post(len(posts), r, a.id, a.name, "post", act.text, a.stance))
            posts[-1].root = posts[-1].id
        elif action == "repost" and target:
            target.reposts += 1
            root = posts[target.root] if target.root is not None else target
            posts.append(Post(len(posts), r, a.id, a.name, "repost", target.text, target.stance,
                              parent=target.id, root=root.id, premise=target.premise))
        elif action == "comment" and target and act.text:
            target.comments += 1
            posts.append(Post(len(posts), r, a.id, a.name, "comment", act.text, a.stance, parent=target.id,
                              root=target.root))
        elif action == "like" and target:
            target.likes += 1
        else:
            # Nothing happened (a post with no text, a like/repost/comment whose target was not in
            # the feed, or a repeat like/repost): remembering "you like" would tell the model, and the
            # interview, it did.
            action = "ignore"
        if action != "ignore" or abs(a.stance - old) > 0.05:
            # Only actions that act on a post name it: a `post` or `ignore` carrying a stray
            # target_post_id must not be remembered (and replayed to the model) as "you post post [3]".
            on_target = target is not None and action in ("repost", "comment", "like")
            what = f"you {action}" + (f" post [{target.id}] by {target.author_name}" if on_target else "")
            a.remember(f"round {r}: {what}; stance {old:+.2f} → {a.stance:+.2f}" + (f" ({act.reasoning})" if act.reasoning else ""))

    @staticmethod
    def _original(post: Post, posts: list[Post]) -> Post:
        """The post whose words a repost (or a repost of a repost) carries."""
        while post.kind == "repost" and post.parent is not None:
            post = posts[post.parent]
        return post

    def _snapshot(self, r: int, posts: list[Post], exposed: set[int]) -> dict:
        st = [a.stance for a in self.agents]
        n = len(st)
        segs: dict[str, list[float]] = {}
        for a in self.agents:
            segs.setdefault(a.segment, []).append(a.stance)
        this = [p for p in posts if p.round == r]
        return {
            "round": r,
            "mean": round(statistics.fmean(st), 4),
            "support": round(sum(s > SUPPORT for s in st) / n, 4),
            "oppose": round(sum(s < OPPOSE for s in st) / n, 4),
            "neutral": round(sum(OPPOSE <= s <= SUPPORT for s in st) / n, 4),
            "polarization": round(statistics.pstdev(st), 4),
            "posts": sum(p.kind in ("post", "comment") for p in this),
            "reposts": sum(p.kind == "repost" for p in this),
            "exposed": round(len(exposed) / n, 4),
            "segments": {k: round(statistics.fmean(v), 4) for k, v in segs.items()},
        }


def _rule_action(action: str, target: int | None, text: str | None, stance: float) -> AgentAction:
    """A procedural agent's decision. Built without validation: every field is already a clean value
    from this module (validating each one cost ~40% of a large public's mock run), never model output."""
    return AgentAction.model_construct(action=action, target_post_id=target, text=text,
                                       new_stance=float(stance), reasoning="")


_POST_FIELDS = tuple(f.name for f in fields(Post))


def _post_dict(p: Post) -> dict:
    """dataclasses.asdict for a Post (every field is a plain value), without its per-field deep copy."""
    return {k: getattr(p, k) for k in _POST_FIELDS}


def _by_author(posts: list[Post]) -> dict[int, list[Post]]:
    out: dict[int, list[Post]] = {}
    for p in posts:
        out.setdefault(p.author, []).append(p)
    return out


def chain_usage(llm) -> dict[str, int]:
    """Token counts summed over a provider chain (Google -> configured providers -> base):
    a call that failed over was paid for by the provider that finally answered it."""
    total: dict[str, int] = {}
    seen: set[int] = set()
    while llm is not None and id(llm) not in seen:
        seen.add(id(llm))
        u = getattr(llm, "usage", None)
        for k, v in (asdict(u).items() if is_dataclass(u) and not isinstance(u, type) else ()):
            if isinstance(v, int):
                total[k] = total.get(k, 0) + v
        llm = getattr(llm, "fallback", None)
    return total


def chain_answers(llm) -> dict[str, int]:
    """Calls answered per backend of a provider chain. The scenario names the models for the backend
    at the end of the chain; Google or a configured provider ahead of it answers with its own."""
    counts: dict[str, int] = {}
    seen: set[int] = set()
    while llm is not None and id(llm) not in seen:
        seen.add(id(llm))
        calls = getattr(getattr(llm, "usage", None), "calls", 0)
        if calls:
            name = backend_name(llm)
            counts[name] = counts.get(name, 0) + calls
        llm = getattr(llm, "fallback", None)
    return counts


def backend_name(llm) -> str:
    spec = getattr(llm, "spec", None)  # a provider from AI_PROVIDERS_JSON goes by its configured name
    if spec is not None:
        return str(spec.name)
    kinds = {"ClaudeLLM": "claude", "OpenWeightsLLM": "open-weights", "GoogleLLM": "google", "MockLLM": "mock"}
    return kinds.get(type(llm).__name__, type(llm).__name__)


def run_dir(base: str | Path, scenario: Scenario, label: str = "") -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = "-".join("".join(c if c.isalnum() else " " for c in scenario.name.lower()).split())
    # Long names would push run files past Windows path limits; blank ones leave a bare stamp.
    slug = slug[:60].strip("-") or "run"
    stem = f"{stamp}-{slug}{'-' + label if label else ''}"
    # Two runs of one scenario in the same second must not overwrite each other. The folder is
    # claimed by creating it (mkdir fails if it exists), so two processes that both saw the name
    # free cannot end up writing into one folder.
    ensure_dir(Path(base))
    path, k = Path(base) / stem, 2
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            path, k = Path(base) / f"{stem}-{k}", k + 1
