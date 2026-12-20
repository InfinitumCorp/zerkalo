"""The real Zerkalo domain in the Unity Ontology: runs, segments, agents, posts, rounds, forecasts.

``register_zerkalo_domain`` declares the object types, links, governed metrics and lineage
(down to field level) for what a simulation run writes to disk. ``ingest_run`` loads a saved
run folder (summary.json, agents.json, timeline.json, posts.jsonl, forecast.json) into the
registry through ``put_object``/``put_link``, so every row is schema-checked and audited.
Primary keys are prefixed with the run id, so many runs can live in one registry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from zerkalo.ontology.core import (ActionType, LinkType, MetricDefinition, ObjectType, OntologyError,
                                   OntologyRegistry, SchemaValidationError)
from zerkalo.rundata import RunDataError, check_summary, check_timeline, read_json, read_text

DOMAIN = {"domain": "zerkalo"}

OBJECT_TYPES = (
    ObjectType("Run", "run_id", {
        "run_id": "string", "scenario": "string", "proposition": "string", "goal": "string",
        "premise_label": "string", "baseline_support": "float", "final_support": "float",
        "support_delta": "float", "final_oppose": "float", "exposure": "float",
        "tipping_round": "int", "agents": "int", "llm_agents": "int", "rounds": "int", "mock": "bool",
    }, metadata={**DOMAIN, "source": "summary.json"}),
    ObjectType("Segment", "segment_id", {
        "segment_id": "string", "run_id": "string", "name": "string", "n": "int",
        "initial": "float", "final": "float", "shift": "float",
    }, metadata={**DOMAIN, "source": "summary.json#segments"}),
    ObjectType("Agent", "agent_id", {
        "agent_id": "string", "run_id": "string", "name": "string", "age": "int",
        "occupation": "string", "city": "string", "segment": "string",
        "initial_stance": "float", "stance": "float", "stance_shift": "float",
    }, metadata={**DOMAIN, "source": "agents.json", "pii": "synthetic persona"}),
    ObjectType("Post", "post_id", {
        "post_id": "string", "run_id": "string", "round": "int", "author_id": "string",
        "kind": "string", "text": "string", "stance": "float", "premise": "bool",
        "likes": "int", "reposts": "int", "comments": "int", "engagement": "int",
    }, metadata={**DOMAIN, "source": "posts.jsonl"}),
    ObjectType("RoundSnapshot", "snapshot_id", {
        "snapshot_id": "string", "run_id": "string", "round": "int",
        "support": "float", "oppose": "float", "exposed": "float",
    }, metadata={**DOMAIN, "source": "timeline.json"}),
    ObjectType("Forecast", "forecast_id", {
        "forecast_id": "string", "run_id": "string", "headline": "string",
        "predicted_outcome": "string", "confidence": "string",
        "key_drivers": "list", "risks": "list",
    }, metadata={**DOMAIN, "source": "forecast.json"}),
)

LINK_TYPES = (
    LinkType("RunSegments", "Run", "Segment", "one-to-many"),
    LinkType("RunAgents", "Run", "Agent", "one-to-many"),
    LinkType("AgentSegment", "Agent", "Segment", "many-to-one"),
    LinkType("RunPosts", "Run", "Post", "one-to-many"),
    LinkType("PostAuthor", "Post", "Agent", "many-to-one"),
    LinkType("PostReplyTo", "Post", "Post", "many-to-one"),
    LinkType("RunTimeline", "Run", "RoundSnapshot", "one-to-many"),
    LinkType("RunForecast", "Run", "Forecast", "one-to-one"),
)

METRICS = (
    MetricDefinition("AverageFinalSupport", "Run", "AVG(Run.final_support)",
                     "Mean share supporting the proposition at the end of a run"),
    MetricDefinition("AverageSupportDelta", "Run", "AVG(Run.support_delta)",
                     "Mean change in support from the first to the last round"),
    MetricDefinition("RunCount", "Run", "COUNT(Run.*)", "Number of runs"),
    MetricDefinition("RealRunCount", "Run", aggregation="count", filters={"mock": False},
                     description="Runs made with real models (not the offline mock)"),
    MetricDefinition("AgentCount", "Agent", "COUNT(Agent.*)", "Number of simulated agents"),
    MetricDefinition("AverageStanceShift", "Agent", "AVG(Agent.stance_shift)",
                     "Mean per-agent stance change (stance - initial_stance)"),
    MetricDefinition("AverageSegmentShift", "Segment", "AVG(Segment.shift)",
                     "Mean per-segment change (final - initial)"),
    MetricDefinition("TotalEngagement", "Post", "SUM(Post.engagement)",
                     "likes + 2*reposts + 2*comments, summed"),
    MetricDefinition("PostCount", "Post", "COUNT(Post.*)", "Number of posts, reposts and comments"),
    MetricDefinition("PeakExposure", "RoundSnapshot", "MAX(RoundSnapshot.exposed)",
                     "Highest exposed share reached in any round"),
)

# Field-level lineage: raw file field -> transformation -> ontology field -> metric -> consumer.
FIELD_LINEAGE = (
    ("file:summary.json#final_support", "Run.final_support", "ingest"),
    ("file:summary.json#support_delta", "Run.support_delta", "ingest"),
    ("file:summary.json#segments", "Segment.initial", "ingest"),
    ("file:summary.json#segments", "Segment.final", "ingest"),
    ("Segment.initial", "Segment.shift", "derive:final-initial"),
    ("Segment.final", "Segment.shift", "derive:final-initial"),
    ("file:agents.json#initial_stance", "Agent.initial_stance", "ingest"),
    ("file:agents.json#stance", "Agent.stance", "ingest"),
    ("Agent.initial_stance", "Agent.stance_shift", "derive:stance-initial_stance"),
    ("Agent.stance", "Agent.stance_shift", "derive:stance-initial_stance"),
    ("file:posts.jsonl#likes", "Post.engagement", "derive:likes+2*reposts+2*comments"),
    ("file:posts.jsonl#reposts", "Post.engagement", "derive:likes+2*reposts+2*comments"),
    ("file:posts.jsonl#comments", "Post.engagement", "derive:likes+2*reposts+2*comments"),
    ("file:timeline.json#exposed", "RoundSnapshot.exposed", "ingest"),
    ("file:forecast.json", "Forecast", "ingest"),
    ("Run.final_support", "metric:AverageFinalSupport", "metric"),
    ("Run.support_delta", "metric:AverageSupportDelta", "metric"),
    ("Agent.stance_shift", "metric:AverageStanceShift", "metric"),
    ("Segment.shift", "metric:AverageSegmentShift", "metric"),
    ("Post.engagement", "metric:TotalEngagement", "metric"),
    ("RoundSnapshot.exposed", "metric:PeakExposure", "metric"),
    ("metric:AverageFinalSupport", "consumer:report.md", "consumer"),
    ("metric:AverageSupportDelta", "consumer:compare", "consumer"),
    ("metric:AverageSegmentShift", "consumer:report.md", "consumer"),
    ("Forecast", "consumer:report.md", "consumer"),
    ("metric:TotalEngagement", "consumer:agent", "consumer"),
)


def register_zerkalo_domain(registry: Optional[OntologyRegistry] = None) -> OntologyRegistry:
    """Declare the Zerkalo run domain in ``registry`` (a new one when None) and return it."""
    reg = registry if registry is not None else OntologyRegistry()
    for ot in OBJECT_TYPES:
        reg.register_object_type(ObjectType(ot.name, ot.primary_key, ot.properties,
                                            ot.schema_version, dict(ot.metadata), ot.deprecated))
    for lt in LINK_TYPES:
        reg.register_link_type(lt)
    for m in METRICS:
        reg.register_metric(m)
    for up, down, kind in FIELD_LINEAGE:
        reg.lineage.add_edge(up, down, kind)
    reg.register_action(_set_forecast_confidence_action())
    return reg


FORECAST_CONFIDENCE = ("low", "medium", "high")


def _confidence_is_known(registry: OntologyRegistry, params: Dict[str, Any], ctx: Dict[str, Any]):
    if params["confidence"] in FORECAST_CONFIDENCE:
        return True
    return f"confidence must be one of {', '.join(FORECAST_CONFIDENCE)}"


def _set_forecast_confidence(registry: OntologyRegistry, params: Dict[str, Any], ctx: Dict[str, Any]):
    fc = registry.get_object("Forecast", params["forecast_id"])
    registry.put_object("Forecast", {**fc, "confidence": params["confidence"]})
    return {"forecast_id": fc["forecast_id"], "from": fc.get("confidence"), "to": params["confidence"]}


def _set_forecast_confidence_action() -> ActionType:
    """Analyst review of a run forecast: re-grade its confidence (governed, audited)."""
    return ActionType(
        name="SetForecastConfidence",
        object_type="Forecast",
        parameters={"forecast_id": "string", "confidence": "string"},
        preconditions=["forecast_id exists", "role in analyst,admin", _confidence_is_known],
        handler=_set_forecast_confidence,
        target_param="forecast_id",
        description="Re-grade a run forecast's confidence to low, medium or high after analyst review.",
    )


def _post_row(run_id: str, p: Dict[str, Any], where: str) -> Dict[str, Any]:
    for k in ("id", "round", "author", "text", "stance"):
        if k not in p:
            raise RunDataError(f"{where} is missing: {k}")
    likes, reposts, comments = (int(p.get(k) or 0) for k in ("likes", "reposts", "comments"))
    return {
        "post_id": f"{run_id}:post:{p['id']}", "run_id": run_id, "round": p["round"],
        "author_id": f"{run_id}:agent:{p['author']}", "kind": p.get("kind") or "post",
        "text": p["text"], "stance": p["stance"], "premise": bool(p.get("premise")),
        "likes": likes, "reposts": reposts, "comments": comments,
        "engagement": likes + 2 * reposts + 2 * comments,
    }


def ingest_run(registry: OntologyRegistry, run_path, run_id: Optional[str] = None) -> Dict[str, int]:
    """Load one saved run folder into ``registry``; returns how many objects of each type it added.

    summary.json is required; agents.json, timeline.json, posts.jsonl and forecast.json are
    loaded when present. Damaged files raise ``RunDataError``; rows that break the ontology
    schema raise ``SchemaValidationError`` (nothing is half-loaded silently: the audit log
    records exactly what was written).
    """
    run_path = Path(run_path)
    if "Run" not in registry.object_types:
        register_zerkalo_domain(registry)
    run_id = run_id or run_path.name
    if not run_id or ":" in run_id:
        raise OntologyError(f"run id {run_id!r} must be non-empty and contain no ':'")
    counts = {t.name: 0 for t in OBJECT_TYPES}

    summary = read_json(run_path / "summary.json", dict)
    check_summary(summary, str(run_path / "summary.json"))
    premise = summary.get("premise") or {}
    registry.put_object("Run", {
        "run_id": run_id, "scenario": summary["scenario"], "proposition": summary["proposition"],
        "goal": summary["goal"], "premise_label": premise.get("label"),
        "baseline_support": summary["baseline_support"], "final_support": summary["final_support"],
        "support_delta": summary["support_delta"], "final_oppose": summary["final_oppose"],
        "exposure": summary["exposure"],
        "tipping_round": int(summary["tipping_round"]) if summary["tipping_round"] is not None else None,
        "agents": int(summary["agents"]), "llm_agents": int(summary["llm_agents"]),
        "rounds": int(summary["rounds"]), "mock": summary.get("mock") is True,
    })
    counts["Run"] += 1

    segment_ids: Dict[str, str] = {}
    for name, seg in summary["segments"].items():
        sid = f"{run_id}:segment:{name}"
        registry.put_object("Segment", {
            "segment_id": sid, "run_id": run_id, "name": name, "n": int(seg["n"]),
            "initial": seg["initial"], "final": seg["final"], "shift": seg["final"] - seg["initial"],
        })
        registry.put_link("RunSegments", run_id, sid)
        segment_ids[name] = sid
        counts["Segment"] += 1

    agents_file = run_path / "agents.json"
    if agents_file.is_file():
        for i, a in enumerate(read_json(agents_file, list)):
            if not isinstance(a, dict) or "id" not in a:
                raise RunDataError(f"{agents_file} agent {i} must be an object with an id")
            aid = f"{run_id}:agent:{a['id']}"
            initial, stance = a.get("initial_stance"), a.get("stance")
            shift = stance - initial if isinstance(stance, (int, float)) and isinstance(initial, (int, float)) \
                and not isinstance(stance, bool) and not isinstance(initial, bool) else None
            registry.put_object("Agent", {
                "agent_id": aid, "run_id": run_id, "name": a.get("name"), "age": a.get("age"),
                "occupation": a.get("occupation"), "city": a.get("city"), "segment": a.get("segment"),
                "initial_stance": initial, "stance": stance, "stance_shift": shift,
            })
            registry.put_link("RunAgents", run_id, aid)
            if a.get("segment") in segment_ids:
                registry.put_link("AgentSegment", aid, segment_ids[a["segment"]])
            counts["Agent"] += 1

    timeline_file = run_path / "timeline.json"
    if timeline_file.is_file():
        timeline = read_json(timeline_file, list)
        check_timeline(timeline, str(timeline_file))
        for t in timeline:
            snap = f"{run_id}:round:{int(t['round'])}"
            registry.put_object("RoundSnapshot", {
                "snapshot_id": snap, "run_id": run_id, "round": int(t["round"]),
                "support": t["support"], "oppose": t["oppose"], "exposed": t["exposed"],
            })
            registry.put_link("RunTimeline", run_id, snap)
            counts["RoundSnapshot"] += 1

    posts_file = run_path / "posts.jsonl"
    if posts_file.is_file():
        replies = []
        for n, line in enumerate(read_text(posts_file).splitlines(), 1):
            if not line.strip():
                continue
            where = f"{posts_file} line {n}"
            try:
                p = json.loads(line)
            except ValueError as exc:
                raise RunDataError(f"{where} is not valid JSON: {exc}") from exc
            if not isinstance(p, dict):
                raise RunDataError(f"{where} must be a JSON object")
            row = _post_row(run_id, p, where)
            registry.put_object("Post", row)
            registry.put_link("RunPosts", run_id, row["post_id"])
            if registry.get_object("Agent", row["author_id"]) is not None:
                registry.put_link("PostAuthor", row["post_id"], row["author_id"])
            if p.get("parent") is not None:
                replies.append((row["post_id"], f"{run_id}:post:{p['parent']}"))
            counts["Post"] += 1
        for child, parent in replies:
            if registry.get_object("Post", parent) is not None:
                registry.put_link("PostReplyTo", child, parent)

    forecast_file = run_path / "forecast.json"
    if forecast_file.is_file():
        fc = read_json(forecast_file, dict)
        fid = f"{run_id}:forecast"
        registry.put_object("Forecast", {
            "forecast_id": fid, "run_id": run_id, "headline": fc.get("headline"),
            "predicted_outcome": fc.get("predicted_outcome"), "confidence": fc.get("confidence"),
            "key_drivers": fc.get("key_drivers"), "risks": fc.get("risks"),
        })
        registry.put_link("RunForecast", run_id, fid)
        counts["Forecast"] += 1

    registry.lineage.add_edge(f"run:{run_id}", "Run", "ingest")
    return counts


def ingest_runs(registry: OntologyRegistry, folder) -> Dict[str, Dict[str, int]]:
    """Ingest every run folder (one holding summary.json) directly inside ``folder``."""
    folder = Path(folder)
    out = {}
    for d in sorted(p for p in folder.iterdir() if (p / "summary.json").is_file()):
        out[d.name] = ingest_run(registry, d)
    return out


__all__ = ["register_zerkalo_domain", "ingest_run", "ingest_runs", "OBJECT_TYPES", "LINK_TYPES",
           "METRICS", "FIELD_LINEAGE", "SchemaValidationError"]
