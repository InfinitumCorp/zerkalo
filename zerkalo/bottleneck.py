"""Tactical diagnostic to identify segments blocking the simulation goal."""

from __future__ import annotations

import json
from typing import Any, List
from pydantic import BaseModel

from .llm import LLM
from .schemas import _ModelOutput


class BottleneckSegment(BaseModel):
    """A specific segment that is resisting the proposition."""
    segment_name: str
    support: float
    oppose: float
    friction_score: float  # 0.0 to 1.0: how much this segment prevents reaching the goal
    primary_objection: str
    suggested_pivot: str


class BottleneckReport(_ModelOutput):
    """Analysis of why the simulation is stalled and how to unblock it."""
    holdouts: List[BottleneckSegment]
    strategic_summary: str
    tactical_recommendation: str


SYSTEM_PROMPT = (
    "You are a senior tactical analyst for Zerkalo. Your job is to identify 'bottlenecks'—"
    "specific demographic segments that are preventing a proposition from reaching its goal. "
    "Analyze their simulated posts and sentiment to find the exact friction point and suggest "
    "a messaging pivot to win them over without losing existing support."
)


async def analyze_bottlenecks(
    summary: dict[str, Any],
    timeline: list[dict[str, Any]],
    llm: LLM,
    goal_threshold: float = 0.5,
) -> BottleneckReport:
    """Identify segments that are 'stuck' or 'swing' and analyze their resistance.

    Args:
        summary: The run summary containing the proposition and goal.
        timeline: The full simulation timeline.
        llm: The LLM instance to use for analysis.
        goal_threshold: The target support level (default 0.5).
    """
    if not timeline:
        return BottleneckReport(
            holdouts=[],
            strategic_summary="No timeline data available.",
            tactical_recommendation="Run simulation rounds first."
        )

    # Get the final round state
    final_round = timeline[-1]
    segments = final_round.get("segments", {})

    # Identify candidates: segments where support < goal_threshold
    candidates = []
    for name, stats in segments.items():
        support = stats.get("support", 0.0)
        oppose = stats.get("oppose", 0.0)

        if support < goal_threshold:
            candidates.append({
                "name": name,
                "support": support,
                "oppose": oppose,
                "posts": [p for p in final_round.get("posts", []) if p.get("segment") == name][:5]
            })

    if not candidates:
        return BottleneckReport(
            holdouts=[],
            strategic_summary="Goal achieved or no segments identified as bottlenecks.",
            tactical_recommendation="Maintain current messaging strategy."
        )

    prompt = f"""Analyze the following simulation data to identify bottlenecks.

Proposition: {summary.get('proposition', 'N/A')}
Goal: {summary.get('goal', goal_threshold)} support

Final Round Metrics:
{json.dumps([{ "name": c["name"], "support": c["support"], "oppose": c["oppose"] } for c in candidates], indent=2)}

Sample Posts from Holdouts:
{json.dumps([{ "name": c["name"], "posts": [p.get("content") for p in c["posts"]] } for c in candidates], indent=2)}

Identify the top segments acting as bottlenecks. For each, explain their primary objection 
and suggest a specific messaging pivot.
"""

    return await llm.ask(prompt, schema=BottleneckReport, system=SYSTEM_PROMPT)


def format_bottleneck_markdown(report: BottleneckReport) -> str:
    """Format the bottleneck report as a monochrome Markdown document."""
    lines = [
        "# BOTTLENECK ANALYSIS",
        "",
        "## STRATEGIC SUMMARY",
        report.strategic_summary,
        "",
        "## TACTICAL RECOMMENDATION",
        report.tactical_recommendation,
        "",
        "## SEGMENT BREAKDOWN",
        ""
    ]

    if not report.holdouts:
        lines.append("No specific bottlenecks identified.")
    else:
        for seg in report.holdouts:
            lines.append(f"### {seg.segment_name.upper()}")
            lines.append(f"- Support: {seg.support:.1%}")
            lines.append(f"- Oppose: {seg.oppose:.1%}")
            lines.append(f"- Friction Score: {seg.friction_score:.2f}")
            lines.append(f"- Primary Objection: {seg.primary_objection}")
            lines.append(f"- Suggested Pivot: {seg.suggested_pivot}")
            lines.append("")

    return "\n".join(lines)
