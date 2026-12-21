from __future__ import annotations
from typing import TypedDict, List, Optional
from pydantic import BaseModel

class WatchdogAlert(BaseModel):
    code: str
    severity: int
    segment: str
    metric: str
    observed: float
    threshold: float
    summary: str

class WatchdogReport(BaseModel):
    alerts: List[WatchdogAlert]
    risk_score: float
    passed: bool

def evaluate_watchdog(
    baseline: dict, 
    forecast: dict, 
    segment_shifts: Optional[dict] = None, 
    thresholds: Optional[dict] = None
) -> WatchdogReport:
    alerts = []
    t = thresholds or {
        "backfire": 0.1,
        "revolt": 0.2,
        "polarization": 0.3,
        "disengagement": 0.05
    }
    
    # BOOMERANG_BACKFIRE: support drops while exposure rises
    if forecast.get("support", 0) < baseline.get("support", 0) and \
       forecast.get("exposure", 0) > baseline.get("exposure", 0):
        alerts.append(WatchdogAlert(
            code="BOOMERANG_BACKFIRE", severity=3, segment="global",
            metric="support/exposure", observed=forecast["support"],
            threshold=baseline["support"], summary="Support dropped while exposure increased."
        ))

    # SEGMENT_REVOLT
    if segment_shifts:
        for seg, shift in segment_shifts.items():
            if shift > t["revolt"]:
                alerts.append(WatchdogAlert(
                    code="SEGMENT_REVOLT", severity=2, segment=seg,
                    metric="opposition_delta", observed=shift,
                    threshold=t["revolt"], summary=f"Opposition in {seg} exceeded threshold."
                ))

    # SILENT_DISENGAGEMENT
    if forecast.get("exposure", 0) < t["disengagement"]:
        alerts.append(WatchdogAlert(
            code="SILENT_DISENGAGEMENT", severity=1, segment="global",
            metric="exposure", observed=forecast["exposure"],
            threshold=t["disengagement"], summary="Exposure remains critically low."
        ))

    risk_score = sum(a.severity for a in alerts)
    return WatchdogReport(alerts=alerts, risk_score=risk_score, passed=risk_score < 5)

def render_watchdog_markdown(report: WatchdogReport) -> str:
    lines = ["# WATCHDOG DIAGNOSTIC REPORT", f"PASSED: {report.passed}", f"RISK SCORE: {report.risk_score}", ""]
    if not report.alerts:
        lines.append("No anomalies detected.")
    else:
        for a in report.alerts:
            lines.append(f"- [{a.code}] {a.segment}: {a.summary} (Observed: {a.observed:.2f})")
    return "\n".join(lines)
