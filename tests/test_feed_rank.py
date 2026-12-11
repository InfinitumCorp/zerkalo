"""Parity with the hand-computed test in xai-org/x-algorithm scoring.rs."""

import pytest

from zerkalo.feed_rank import FOR_YOU_WEIGHTS, score_candidates

WEIGHTS = {
    "favorite": 2.0,
    "reply": 4.0,
    "retweet": 1.0,
    "dwell": 0.5,
    "vqv": 3.0,
    "dwell_time": 0.1,
    "click_dwell_time": 0.2,
    "post_unexplored": 1.5,
    "post_video": 2.5,
    "report": -100.0,
    "not_interested": -10.0,
    "reply_boost": 1.0,
    "dwell_boost": 0.5,
}


def test_hand_computed_parity():
    offset = 0.001
    mutual = 2.0 * 0.5 + 5.0 * 0.1 + 1.0 * 0.4 + 0.1 * 10.0 + 1.5 * 0.2 + 2.5 * 0.04 + offset
    out_of_network = 2.0 * 0.2 + 0.2 * 5.0 + offset
    same_author = 2.0 * 0.05 + 3.0 * 0.5 + 0.2 * 5.0 + offset
    net_report = 2.0 * 0.01 - 100.0 * 0.05
    reported = (net_report + 110.0) / (14.5 + 110.0) * offset
    second = (1.0 - 0.25) * 0.5 + 0.25

    ranked = score_candidates(
        [
            {"id": "mutual", "author": 1, "in_network": True, "mutual": True,
             "predictions": {"favorite": 0.5, "reply": 0.1, "dwell": 0.4, "dwell_time": 10.0,
                             "post_unexplored": 0.2, "post_video": 0.04}},
            {"id": "oon", "author": 2, "in_network": False, "vqv_eligible": False,
             "predictions": {"favorite": 0.2, "vqv": 0.9, "click_dwell_time": 5.0, "post_unexplored": 0.2}},
            {"id": "video", "author": 1, "in_network": True, "vqv_eligible": True,
             "predictions": {"favorite": 0.05, "vqv": 0.5, "click_dwell_time": 5.0}},
            {"id": "report", "author": 3, "in_network": True, "reply": True, "mutual": True,
             "predictions": {"favorite": 0.01, "report": 0.05}},
        ],
        WEIGHTS,
        oon_weight=0.75,
        rescore_in_network_replies=True,
        author_diversity=True,
    )
    by_id = {item["id"]: item for item in ranked}
    assert abs(by_id["mutual"]["weighted"] - mutual) < 1e-12
    assert abs(by_id["oon"]["weighted"] - out_of_network) < 1e-12
    assert abs(by_id["video"]["weighted"] - same_author) < 1e-12
    assert abs(by_id["report"]["weighted"] - reported) < 1e-12
    assert abs(by_id["mutual"]["score"] - mutual) < 1e-12
    assert abs(by_id["oon"]["score"] - out_of_network * 0.75) < 1e-12
    assert abs(by_id["video"]["score"] - same_author * second) < 1e-12
    assert abs(by_id["report"]["score"] - reported * 0.75) < 1e-12
    assert [item["id"] for item in ranked] == ["mutual", "video", "oon", "report"]


def test_published_weights_penalise_a_likely_report():
    liked = score_candidates([{"author": "a", "predictions": {"favorite": 0.2, "dwell": 0.5}}])
    reported = score_candidates([{"author": "a", "predictions": {"favorite": 0.2, "dwell": 0.5, "report": 0.05}}])
    assert reported[0]["score"] < liked[0]["score"]
    assert FOR_YOU_WEIGHTS["report"] == -234.0
    assert FOR_YOU_WEIGHTS["share_via_copy_link"] == 20.0


def test_bad_numbers_fail_clearly():
    import math

    import pytest

    for bad in ("abc", math.nan, math.inf, True, [1]):
        with pytest.raises(ValueError, match="favorite"):
            score_candidates([{"author": "a", "predictions": {"favorite": bad}}])
    with pytest.raises(ValueError, match="reply"):
        score_candidates([{"author": "a", "predictions": {"reply": 0.1}}], {"reply": "lots"})
    with pytest.raises(ValueError, match="predictions"):
        score_candidates([{"author": "a", "predictions": [0.1]}])
    with pytest.raises(ValueError, match="candidate"):
        score_candidates(["draft"])
    # Numeric strings and a falsy-zero weight still work as before.
    ranked = score_candidates([{"author": "a", "predictions": {"favorite": "0.5"}}], {"favorite": 0})
    assert ranked[0]["score"] == 0.0


def test_candidate_edge_inputs():
    from zerkalo.feed_rank import score_candidates

    # Unknown authors are not one prolific author: no diversity penalty between them.
    anon = [{"id": i, "predictions": {"favorite": 0.5}} for i in range(3)]
    scores = [c["score"] for c in score_candidates(anon, author_diversity=True)]
    assert scores[0] == scores[1] == scores[2]
    # 1 / 0 mean the same as True / False for both the unexplored bonus and the OON weight.
    w = {"post_unexplored": 1}
    p = {"post_unexplored": 1}
    one = score_candidates([{"in_network": 1, "predictions": p}], w, oon_weight=0.5)[0]["score"]
    yes = score_candidates([{"in_network": True, "predictions": p}], w, oon_weight=0.5)[0]["score"]
    zero = score_candidates([{"in_network": 0, "predictions": p}], w, oon_weight=0.5)[0]["score"]
    no = score_candidates([{"in_network": False, "predictions": p}], w, oon_weight=0.5)[0]["score"]
    assert one == yes and zero == no and yes > no
    # An unhashable author is a clear input error, not a bare TypeError.
    import pytest
    with pytest.raises(ValueError, match="author"):
        score_candidates([{"author": ["x"], "predictions": {}}])


def test_bad_ranking_settings_fail_clearly():
    import math

    import pytest

    drafts = [{"author": "a", "in_network": False, "predictions": {"favorite": 0.1}},
              {"author": "b", "predictions": {"favorite": 0.5}}]
    for name in ("oon_weight", "diversity_decay", "diversity_floor"):
        for bad in (math.nan, "lots", None):
            with pytest.raises(ValueError, match=name):
                score_candidates(drafts, author_diversity=True, **{name: bad})
    # A numeric string still works, as for weights and predictions.
    ranked = score_candidates(drafts, oon_weight="0.5")
    assert [r["author"] for r in ranked] == ["b", "a"]


def test_candidates_must_be_a_list():
    import pytest

    for bad in (None, 5, "draft", {"author": "a", "predictions": {"favorite": 0.5}}):
        with pytest.raises(ValueError, match="candidates must be a list"):
            score_candidates(bad)
    # Any iterable of drafts still works, and an empty list ranks nothing.
    assert score_candidates([]) == []
    gen = ({"author": a, "predictions": {"favorite": 0.5}} for a in "ab")
    assert len(score_candidates(gen)) == 2


def test_unknown_prediction_or_weight_name_is_refused_not_scored_as_zero():
    import pytest

    # "like" is not an X action name; it used to be ignored, so the draft scored as no engagement.
    with pytest.raises(ValueError, match=r"unknown prediction name\(s\): 'like'"):
        score_candidates([{"author": "a", "predictions": {"like": 0.5}}])
    with pytest.raises(ValueError, match=r"'favourite' \(did you mean 'favorite'\?\)"):
        score_candidates([{"author": "a", "predictions": {"favorite": 0.1}}], {"favourite": 1.0})
    with pytest.raises(ValueError, match="and 1 more"):
        score_candidates([{"author": "a", "predictions": {f"x{i}": 0.1 for i in range(6)}}])
    # Every published weight, the mutual boosts and the per-draft flags stay accepted.
    w = {**FOR_YOU_WEIGHTS, "reply_boost": 1.0, "dwell_boost": 0.5, "unexplored_out_of_network": True}
    pred = {"favorite": 0.5, "video_continuation_secs": 3.0, "profile_visit_secs": 2.0, "quoted_vqv_eligible": True}
    assert score_candidates([{"author": "a", "predictions": pred}], w)[0]["score"] > 0


def test_overflowing_score_and_quoted_unexplored_switch_are_refused():
    # 1e308 * 20 overflows to inf; inf + (-inf) is NaN, which used to be ranked first.
    with pytest.raises(ValueError, match="overflowed"):
        score_candidates([
            {"author": "a", "predictions": {"share_via_copy_link": 1e308, "report": 1e308}},
            {"author": "b", "predictions": {"favorite": 0.5}},
        ])
    # bool("false") is True: a quoted switch used to turn the out-of-network bonus on.
    cand = [{"author": "a", "in_network": False, "predictions": {"post_unexplored": 1.0}}]
    with pytest.raises(ValueError, match="unexplored_out_of_network"):
        score_candidates(cand, {"post_unexplored": 1.0, "unexplored_out_of_network": "false"})
    off = score_candidates(cand, {"post_unexplored": 1.0, "unexplored_out_of_network": False})[0]["score"]
    on = score_candidates(cand, {"post_unexplored": 1.0, "unexplored_out_of_network": 1})[0]["score"]
    assert on > off


def test_huge_ranking_settings_are_refused_not_overflowed():
    same = [{"author": "a", "predictions": {"favorite": 1.0}} for _ in range(3)]
    with pytest.raises(ValueError, match="diversity_decay"):
        score_candidates(same, author_diversity=True, diversity_decay=1e300)
    oon = [{"author": "a", "in_network": False, "predictions": {"favorite": 1e10}}]
    with pytest.raises(ValueError, match="overflowed"):
        score_candidates(oon, oon_weight=1e300)


def test_integer_too_large_for_a_float_is_refused_not_a_crash():
    # float(10**400) raises OverflowError, which escaped as a bare crash instead of the ValueError.
    same = [{"author": "a", "predictions": {"favorite": 1.0}} for _ in range(3)]
    with pytest.raises(ValueError, match="diversity_decay"):
        score_candidates(same, author_diversity=True, diversity_decay=10 ** 400)
    with pytest.raises(ValueError):
        score_candidates([{"author": "a", "predictions": {"favorite": 10 ** 400}}])
