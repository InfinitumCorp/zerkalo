"""One account likes or shares a message once, however long it stays in the feed."""

import asyncio

from zerkalo.config import load_scenario
from zerkalo.llm import MockLLM
from zerkalo.simulation import Post, Simulation

from zerkalo.schemas import AgentAction

EXAMPLE = "examples/weekend-pedestrian/scenario.yaml"


def _setup():
    sc = load_scenario(EXAMPLE)
    sc.n_agents, sc.n_llm_agents, sc.rounds = 40, 4, 6
    sim = Simulation(sc, MockLLM())
    asyncio.run(sim.setup())
    return sim


def _act(action, target):
    return AgentAction(action=action, target_post_id=target, text=None, new_stance=0.0, reasoning="")


def test_repeat_like_and_repost_count_once():
    sim = _setup()
    a, b = sim.agents[0], sim.agents[1]
    a.stance = b.stance = 0.0
    posts = [Post(0, 1, -1, "Source", "premise", "hello", 0.8, root=0, premise=True)]
    done: set = set()
    for r in (2, 3, 4):
        sim._apply(a, _act("like", 0), posts, r, done)
        sim._apply(a, _act("repost", 0), posts, r, done)
    assert (posts[0].likes, posts[0].reposts) == (1, 1)
    assert [p.kind for p in posts] == ["premise", "repost"]
    assert len(a.memory) == 2  # the ignored repeats are not remembered as actions
    # someone else's like and repost still count
    sim._apply(b, _act("like", 0), posts, 4, done)
    sim._apply(b, _act("repost", 0), posts, 4, done)
    assert (posts[0].likes, posts[0].reposts) == (2, 2)


def test_repost_of_a_repost_is_the_same_message():
    sim = _setup()
    a, b = sim.agents[0], sim.agents[1]
    posts = [Post(0, 1, -1, "Source", "premise", "hello", 0.8, root=0, premise=True)]
    done: set = set()
    sim._apply(b, _act("repost", 0), posts, 2, done)  # post 1
    sim._apply(a, _act("repost", 0), posts, 2, done)  # post 2
    sim._apply(a, _act("repost", 1), posts, 3, done)  # same message through b: nothing new
    assert len(posts) == 3 and posts[1].reposts == 0


def test_own_message_is_not_reposted_back():
    sim = _setup()
    a, b = sim.agents[0], sim.agents[1]
    posts = [Post(0, 1, a.id, a.name, "post", "mine", 0.1, root=0)]
    done: set = set()
    sim._apply(b, _act("repost", 0), posts, 2, done)
    sim._apply(a, _act("repost", 1), posts, 3, done)
    assert len(posts) == 2


def test_whole_run_never_repeats_a_share():
    sim = _setup()
    res = asyncio.run(sim.run())
    shared = []
    for p in res.posts:
        if p.kind == "repost":
            shared.append((p.author, Simulation._original(p, res.posts).id))
    assert shared and len(shared) == len(set(shared))


def test_an_action_with_nothing_to_act_on_is_not_remembered_as_done():
    sim = _setup()
    a = sim.agents[0]
    a.stance = 0.0
    posts: list = []
    sim._apply(a, AgentAction(action="repost", target_post_id=None, text=None, new_stance=0.0, reasoning=""), posts, 2, set())
    sim._apply(a, AgentAction(action="comment", target_post_id=None, text="hi", new_stance=0.0, reasoning=""), posts, 2, set())
    sim._apply(a, AgentAction(action="post", target_post_id=None, text=None, new_stance=0.0, reasoning=""), posts, 2, set())
    assert posts == [] and a.memory == []
    # the same slips with a stance move are remembered as what they were: nothing done
    sim._apply(a, AgentAction(action="repost", target_post_id=None, text=None, new_stance=0.3, reasoning=""), posts, 3, set())
    assert a.memory == ["round 3: you ignore; stance +0.00 → +0.30"]
