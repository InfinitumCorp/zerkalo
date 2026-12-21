"""Step 4 — read the forecast: analyst write-up + Markdown and HTML reports."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from . import inf5
from .llm import LLM
from .rundata import check_summary, check_timeline, read_json, write_artifact
from .schemas import ForecastReport, scrub
from .entropy import analyze_timeline_entropy, format_entropy_report

SYSTEM = (
    "You are the lead analyst for Zerkalo, a public-opinion simulation engine. You turn simulation "
    "output into a forecast a communications team can act on. Ground every claim in the metrics "
    "and posts provided, say plainly how uncertain the forecast is, and remember that a simulation "
    "of a synthetic public is evidence, not proof."
)


async def write_forecast(summary: dict, timeline: list[dict], world: dict, llm: LLM) -> ForecastReport:
    # world.json is context for the analyst, not metrics: tolerate a damaged one rather than abort the report.
    lines = world.get("fault_lines")
    fault_lines = "; ".join(str(x) for x in lines if x is not None) if isinstance(lines, list) else str(lines or "")
    world_summary = world.get("summary") if isinstance(world.get("summary"), str) else ""
    curve = ", ".join(f"r{t['round']}: {t['support']:.0%}/{t['oppose']:.0%}" for t in timeline)
    prompt = f"""Write the forecast for this run.

World: {world_summary}
Fault lines: {fault_lines}

Proposition: {summary['proposition']}  (client goal: {summary['goal']} support)
Premise tested: {json.dumps(summary['premise'], ensure_ascii=False)}

Support/oppose by round: {curve}
Summary metrics: {json.dumps({k: v for k, v in summary.items() if k not in ('top_posts', 'biggest_movers', 'premise')}, ensure_ascii=False)}
Most engaged posts: {json.dumps(summary['top_posts'], ensure_ascii=False)}
Biggest movers: {json.dumps(summary['biggest_movers'], ensure_ascii=False)}

Fill every field. narrative: 3-6 short paragraphs of Markdown explaining how opinion moved and why."""
    return await llm.structured(SYSTEM, prompt, ForecastReport, role="analyst", hint={"metrics": summary})


# "<" that could open a tag, comment or autolink, with the backslashes already in front of it.
_TAG_OPEN = re.compile(r"(\\*)<(?=[A-Za-z/!?])")


def md_safe(value) -> str:
    """Model- or file-written text for a Markdown report: no raw HTML, images or links. A viewer
    would run the first, fetch the second (telling a remote server the report was opened) and
    show the third as harmless words over any address. A bare URL still shows where it goes."""
    text = _TAG_OPEN.sub(lambda m: m[0] if len(m[1]) % 2 else m[1] + r"\<", str(value))
    # "](" opens a link's destination and "]:" defines one for "[text][1]" to use.
    return text.replace("![", "!\\[").replace("](", "]\\(").replace("]:", "]\\:")


def one_line(value) -> str:
    """Text for a Markdown heading or line: a newline in a scenario name must not end the heading."""
    return md_safe(" ".join(str(value).split()))


def md_cell(value) -> str:
    """Text safe inside one Markdown table cell: no row-breaking newlines or column-splitting pipes."""
    return one_line(value).replace("|", r"\|")


def to_markdown(summary: dict, fc: ForecastReport) -> str:
    # Model-written lines: a newline inside one would end the bold headline or split a bullet.
    bl = lambda xs: "\n".join(f"- {one_line(x)}" for x in xs) or "- —"
    segs = "\n".join(f"| {md_cell(k)} | {v['n']} | {v['initial']:+.2f} | {v['final']:+.2f} | {v['final'] - v['initial']:+.2f} |"
                     for k, v in summary["segments"].items())
    pr = summary["premise"] or {}
    en = summary.get("ensemble")
    ens = (f"| Ensemble ({en['seeds']} seeds) | support mean {en['final_support_mean']:.0%}, "
           f"range {en['final_support_min']:.0%}–{en['final_support_max']:.0%}, sd {en['final_support_stdev']:.1%} |\n"
           if en else "")
    return f"""# Zerkalo™ forecast — {one_line(summary['scenario'])}

**{one_line(fc.headline)}**

| | |
|---|---|
| Proposition | {md_cell(summary['proposition'])} |
| Premise ({md_cell(pr.get('label', '—'))}) | {md_cell(pr.get('text', '— (baseline, no premise)'))} |
| Support | {summary['baseline_support']:.0%} → **{summary['final_support']:.0%}** ({summary['support_delta']:+.0%}) |
| Oppose (final) | {summary['final_oppose']:.0%} |
| Exposure to premise | {summary['exposure']:.0%} |
| Tipping round | {summary['tipping_round'] or '—'} |
{ens}| Confidence | {fc.confidence} |
| Public | {summary['agents']} agents ({summary['llm_agents']} LLM-driven), {summary['rounds']} rounds |

## Predicted outcome
{md_safe(fc.predicted_outcome)}

## Key drivers
{bl(fc.key_drivers)}

## Resistant groups
{bl(fc.resistant_groups)}

## Tipping points
{bl(fc.tipping_points)}

## Risks
{bl(fc.risks)}

## Recommended adjustments
{bl(fc.recommended_adjustments)}

## Segments
| Segment | Agents | Initial | Final | Shift |
|---|---|---|---|---|
{segs}

## Analysis
{md_safe(fc.narrative)}

---
*Simulated forecast of a synthetic public. Treat as directional evidence, not a poll.*
"""


def _chart(timeline: list[dict], w: int = 720, h: int = 260) -> str:
    pad = 34
    n = max(len(timeline) - 1, 1)
    xy = lambda i, v: (pad + (w - 2 * pad) * i / n, h - pad - (h - 2 * pad) * v)
    def path(key):
        return " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, t in enumerate(timeline) for x, y in [xy(i, t[key])])
    grid = "".join(
        f'<line x1="{pad}" x2="{w - pad}" y1="{xy(0, g)[1]:.1f}" y2="{xy(0, g)[1]:.1f}" class="g"/>'
        f'<text x="4" y="{xy(0, g)[1] + 4:.1f}" class="t">{int(g * 100)}%</text>' for g in (0, .25, .5, .75, 1)
    )
    xs = "".join(f'<text x="{xy(i, 0)[0]:.1f}" y="{h - 10}" class="t" text-anchor="middle">{t["round"]}</text>'
                 for i, t in enumerate(timeline))
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Support and opposition by round">{grid}{xs}'
            f'<path d="{path("exposed")}" class="ex"/><path d="{path("oppose")}" class="op"/>'
            f'<path d="{path("support")}" class="sp"/></svg>')


# The report is one self-contained file that gets mailed around. Escaping is what keeps model- and
# file-written text inert; this is the second lock: should anything slip past it, a browser still
# runs no script, fetches nothing from a server and submits no form. Inline styles are the only need.
HTML_CSP = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"


def to_html(summary: dict, fc: ForecastReport, timeline: list[dict]) -> str:
    e = html.escape
    li = lambda xs: "".join(f"<li>{e(x)}</li>" for x in xs)
    segs = "".join(
        f"<tr><td>{e(k)}</td><td>{v['n']}</td><td>{v['initial']:+.2f}</td><td>{v['final']:+.2f}</td>"
        f"<td class='{'up' if v['final'] >= v['initial'] else 'dn'}'>{v['final'] - v['initial']:+.2f}</td></tr>"
        for k, v in summary["segments"].items())
    posts = "".join(f"<li><b>{e(p['author'])}</b> <span class='m'>r{p['round']} · {p['engagement']} eng · {p['stance']:+.2f}</span><br>{e(p['text'])}</li>"
                    for p in summary["top_posts"])
    pr = summary["premise"] or {}
    narrative = "".join(f"<p>{e(par)}</p>" for par in fc.narrative.split("\n\n") if par.strip())
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{HTML_CSP}">
<title>Zerkalo forecast</title><style>
:root{{--p:#f7f7f7;--i:#0b0b0b;--n:#cfcfcf;--m:#6e6e6e;--l:#d9d9d9}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--p);color:var(--i);font:16px/1.5 system-ui,sans-serif}}
main{{max-width:960px;margin:0 auto;padding:40px 16px}}.k{{font:12px ui-monospace,monospace;letter-spacing:.08em;text-transform:uppercase;color:var(--m)}}
h1{{font-size:clamp(30px,5vw,54px);line-height:1;letter-spacing:-.03em;margin:.3em 0}}h2{{font-size:15px;text-transform:uppercase;letter-spacing:.06em;border-top:1px solid var(--i);padding-top:10px;margin-top:40px}}
.hl{{background:linear-gradient(var(--n),var(--n)) 0 85%/100% 38% no-repeat}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:1px;background:var(--l);border:1px solid var(--l);margin-top:24px}}
.stats div{{background:var(--p);padding:16px}}.stats b{{display:block;font-size:34px;letter-spacing:-.03em}}
.chart{{width:100%;height:auto;background:var(--i);margin-top:16px}}.g{{stroke:#2a2a2a}}.t{{fill:#8b8b8b;font:10px ui-monospace,monospace}}
.sp,.op,.ex{{fill:none;stroke-width:2.5}}.sp{{stroke:#ffffff}}.op{{stroke:#9a9a9a;stroke-dasharray:5 5}}.ex{{stroke:#555;stroke-width:1.5}}
table{{width:100%;border-collapse:collapse}}td,th{{text-align:left;padding:8px 6px;border-bottom:1px solid var(--l)}}.up{{color:var(--i);font-weight:600}}.dn{{color:var(--m)}}
ul{{padding-left:18px}}.posts li{{margin-bottom:12px}}.m{{color:var(--m);font-size:13px}}.leg span{{margin-right:16px}}
</style></head><body><main>
<div class="k">Zerkalo™ forecast · {e(summary['scenario'])}</div>
<h1><span class="hl">{e(fc.headline)}</span></h1>
<p>{e(summary['proposition'])}</p>
<p class="k">Premise {e(str(pr.get('label', '—')))}: {e(pr.get('text', 'baseline, no premise'))}</p>
<div class="stats"><div><span class="k">Support</span><b>{summary['final_support']:.0%}</b><span class="m">from {summary['baseline_support']:.0%} ({summary['support_delta']:+.0%})</span></div>
<div><span class="k">Oppose</span><b>{summary['final_oppose']:.0%}</b></div><div><span class="k">Exposure</span><b>{summary['exposure']:.0%}</b></div>
<div><span class="k">Confidence</span><b>{e(fc.confidence)}</b></div></div>
{_chart(timeline)}
<p class="leg k"><span>━ support</span><span>┅ oppose</span><span>━ exposure</span></p>
<h2>Predicted outcome</h2><p>{e(fc.predicted_outcome)}</p>
<h2>Key drivers</h2><ul>{li(fc.key_drivers)}</ul><h2>Resistant groups</h2><ul>{li(fc.resistant_groups)}</ul>
<h2>Tipping points</h2><ul>{li(fc.tipping_points)}</ul><h2>Risks</h2><ul>{li(fc.risks)}</ul>
<h2>Recommended adjustments</h2><ul>{li(fc.recommended_adjustments)}</ul>
<h2>Segments</h2><table><tr><th>Segment</th><th>Agents</th><th>Initial</th><th>Final</th><th>Shift</th></tr>{segs}</table>
<h2>Analysis</h2>{narrative}
<h2>Most engaged posts</h2><ul class="posts">{posts}</ul>
<p class="k" style="margin-top:48px">Simulated forecast of a synthetic public ({summary['agents']} agents, {summary['rounds']} rounds). Directional evidence, not a poll.</p>
</main></body></html>"""


async def generate(run_path: Path, llm: LLM) -> ForecastReport:
    # Scrubbed: a "\ud800" escape in a hand-edited run file decodes to a lone surrogate, which
    # cannot be sent in a prompt or written as UTF-8 (the report crashed on its final write).
    summary = scrub(read_json(run_path / "summary.json", dict))
    check_summary(summary, str(run_path / "summary.json"))
    timeline = scrub(read_json(run_path / "timeline.json", list))
    check_timeline(timeline, str(run_path / "timeline.json"))
    world = scrub(read_json(run_path / "world.json", dict))
    fc = await write_forecast(summary, timeline, world, llm)
    # Render everything before touching disk, then swap each file in whole: a rendering error or an
    # interrupted re-run never leaves a half-written report or a forecast.json that disagrees with it.
    outputs = {
        "forecast.json": fc.model_dump_json(indent=2),
        "report.md": to_markdown(summary, fc),
        "report.html": to_html(summary, fc, timeline),
    }
    for name, text in outputs.items():
        write_artifact(run_path / name, text)
    return fc
