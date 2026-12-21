from __future__ import annotations

import html
from dataclasses import dataclass
from typing import List

@dataclass
class BriefInput:
    scenario_name: str
    premise: str
    support: float
    opposition: float
    exposure: float
    polarization: float
    tipping_round: int
    top_drivers: List[str]
    risks: List[str]
    recommendations: List[str]

def render_brief_markdown(data: BriefInput) -> str:
    lines = [
        f"# Executive Brief: {data.scenario_name}",
        f"**Premise**: {data.premise}",
        "## Metrics",
        f"- Support: {data.support:.1%}",
        f"- Opposition: {data.opposition:.1%}",
        f"- Exposure: {data.exposure:.1%}",
        f"- Polarization: {data.polarization:.2f}",
        f"- Tipping Point: Round {data.tipping_round}",
        "## Drivers",
        *[f"- {d}" for d in data.top_drivers],
        "## Risks",
        *[f"- {r}" for r in data.risks],
        "## Recommendations",
        *[f"- {rec}" for rec in data.recommendations]
    ]
    return "\n".join(lines)

def render_brief_html(data: BriefInput) -> str:
    def esc(s: str) -> str: return html.escape(s)
    
    css = """
    body { font-family: sans-serif; color: #111111; background: #ffffff; line-height: 1.6; max-width: 800px; margin: 40px auto; padding: 0 20px; }
    h1 { border-bottom: 2px solid #000000; padding-bottom: 10px; }
    h2 { color: #333333; margin-top: 30px; border-left: 4px solid #e5e5e5; padding-left: 10px; }
    ul { list-style-type: square; }
    .metric { font-family: monospace; color: #666666; }
    """
    
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';">
    <title>Brief: {esc(data.scenario_name)}</title>
    <style>{css}</style>
</head>
<body>
    <h1>{esc(data.scenario_name)}</h1>
    <p><strong>Premise:</strong> {esc(data.premise)}</p>
    <h2>Metrics</h2>
    <ul class="metric">
        <li>Support: {data.support:.1%}</li>
        <li>Opposition: {data.opposition:.1%}</li>
        <li>Exposure: {data.exposure:.1%}</li>
        <li>Polarization: {data.polarization:.2f}</li>
        <li>Tipping Point: Round {data.tipping_round}</li>
    </ul>
    <h2>Drivers</h2>
    <ul>{"".join(f"<li>{esc(d)}</li>" for d in data.top_drivers)}</ul>
    <h2>Risks</h2>
    <ul>{"".join(f"<li>{esc(r)}</li>" for r in data.risks)}</ul>
    <h2>Recommendations</h2>
    <ul>{"".join(f"<li>{esc(rec)}</li>" for rec in data.recommendations)}</ul>
</body>
</html>"""
