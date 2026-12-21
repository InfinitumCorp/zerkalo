from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class SensitivityPoint:
    parameter: str
    value: float | str
    support: float
    opposition: float
    polarization: float
    tipping_round: int

@dataclass(frozen=True)
class ParameterImpact:
    parameter: str
    support_swing: float
    opposition_swing: float
    polarization_swing: float
    max_abs_swing: float
    best_value: float | str
    worst_value: float | str
    direction: int  # 1 for positive correlation, -1 for negative

def compute_sensitivity(points: List[SensitivityPoint]) -> List[ParameterImpact]:
    if not points:
        return []
    
    params: dict[str, list[SensitivityPoint]] = {}
    for p in points:
        params.setdefault(p.parameter, []).append(p)
    
    impacts = []
    for param, pts in params.items():
        try:
            sorted_pts = sorted(pts, key=lambda x: float(x.value))
        except (ValueError, TypeError):
            sorted_pts = pts

        supports = [p.support for p in pts]
        s_min, s_max = min(supports), max(supports)
        o_min, o_max = min(p.opposition for p in pts), max(p.opposition for p in pts)
        p_min, p_max = min(p.polarization for p in pts), max(p.polarization for p in pts)
        
        s_swing = s_max - s_min
        o_swing = o_max - o_min
        p_swing = p_max - p_min
        
        max_swing = max(s_swing, o_swing, p_swing)
        
        best_pt = pts[supports.index(s_max)]
        worst_pt = pts[supports.index(s_min)]
        
        direction = 1
        if len(sorted_pts) >= 2:
            direction = 1 if sorted_pts[-1].support >= sorted_pts[0].support else -1
            
        impacts.append(ParameterImpact(
            parameter=param,
            support_swing=s_swing,
            opposition_swing=o_swing,
            polarization_swing=p_swing,
            max_abs_swing=max_swing,
            best_value=best_pt.value,
            worst_value=worst_pt.value,
            direction=direction
        ))
    return impacts

def rank_impacts(impacts: List[ParameterImpact]) -> List[ParameterImpact]:
    return sorted(impacts, key=lambda x: (-x.max_abs_swing, x.parameter))

def render_tornado_markdown(impacts: List[ParameterImpact], width: int = 28) -> str:
    if not impacts:
        return "No sensitivity data."
    
    lines = ["Parameter | Swing | Impact", "--- | --- | ---"]
    max_observed = max((i.max_abs_swing for i in impacts), default=0.0)
    scale = max(1.0, max_observed)
    
    for i in impacts:
        bar_len = min(width, int(round((i.max_abs_swing / scale) * width)))
        bar = "#" * bar_len + "." * (width - bar_len)
        lines.append(f"{i.parameter} | {i.max_abs_swing:.2f} | `{bar}`")
    
    return "\n".join(lines)
