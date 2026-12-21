"""Red-teaming and adversarial narrative generation.

This module simulates how a hostile actor or skeptical public might 
deconstruct, weaponize, or 'counter-program' a proposed message.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .schemas import _ModelOutput, clamp

if TYPE_CHECKING:
    from .llm import LLM


class AdversarialResponse(_ModelOutput):
    """A single hostile reaction to a message."""

    vector: str
    persona_archetype: str
    critique: str
    counter_post: str
    severity: float


class RedTeamReport(_ModelOutput):
    """Summary of message vulnerabilities."""

    vulnerability_score: float
    primary_risks: list[str]
    responses: list[AdversarialResponse]
    mitigation_advice: str


SYSTEM_PROMPT = (
    "You are a senior 'Red Team' strategist for Zerkalo. Your job is to find "
    "the weakest points in a communication strategy. You look for hypocrisy, "
    "elitism, logical gaps, and cultural blind spots. You do not provide "
    "constructive feedback; you provide the most damaging possible counter-narratives."
)


async def perform_red_team(
    premise: str, goal: str, world_context: str, llm: LLM
) -> RedTeamReport:
    """Analyze a message for vulnerabilities and generate adversarial responses."""

    prompt = f"""Analyze the following communication premise for vulnerabilities.

WORLD CONTEXT:
{world_context}

PROPOSED PREMISE:
{premise}

INTENDED GOAL:
{goal}

Identify the 3 most effective 'attack vectors' (e.g., 'The Elitism Trap', 'The Hypocrisy Angle').
For each vector, generate a hostile persona archetype and a sample social media post.
Finally, provide a vulnerability score (0.0 to 1.0) and mitigation advice.
"""

    return await llm.ask(prompt, RedTeamReport, system=SYSTEM_PROMPT)


def calculate_aggregate_risk(report: RedTeamReport) -> float:
    """Calculate a weighted risk score based on response severities."""
    if not report.responses:
        return clamp(report.vulnerability_score)

    avg_severity = sum(r.severity for r in report.responses) / len(report.responses)
    # Combine the LLM's subjective score with the average of individual response severities
    return clamp((report.vulnerability_score + avg_severity) / 2.0)


def format_red_team_markdown(report: RedTeamReport) -> str:
    """Format the red team report as a monochrome Markdown string."""
    lines = [
        "# RED TEAM VULNERABILITY ANALYSIS",
        f"**Aggregate Risk Score:** {calculate_aggregate_risk(report):.2f}",
        "",
        "## Primary Risks",
    ]
    for risk in report.primary_risks:
        lines.append(f"- {risk}")

    lines.append("")
    lines.append("## Adversarial Responses")
    for resp in report.responses:
        lines.append(f"### Vector: {resp.vector}")
        lines.append(f"**Persona:** {resp.persona_archetype}")
        lines.append(f"**Critique:** {resp.critique}")
        lines.append(f"**Counter-Post:** `{resp.counter_post}`")
        lines.append(f"**Severity:** {resp.severity:.2f}")
        lines.append("")

    lines.append("## Mitigation Advice")
    lines.append(report.mitigation_advice)

    return "\n".join(lines)
