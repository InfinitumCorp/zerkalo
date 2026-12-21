from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import statistics

@dataclass
class ResonanceMetrics:
    net_shift: float
    efficiency: float
    variance: float

class ResonanceMatrix:
    def __init__(self, segments: List[str]):
        self.segments = segments
        self.data: Dict[str, Dict[str, List[float]]] = {
            s: {other: [] for other in segments} for s in segments
        }

    def record_exposure(self, source_segment: str, target_segment: str, shift: float):
        self.data[source_segment][target_segment].append(shift)

    def compute(self) -> Dict[str, Dict[str, ResonanceMetrics]]:
        results = {}
        for src in self.segments:
            results[src] = {}
            for tgt in self.segments:
                shifts = self.data[src][tgt]
                if not shifts:
                    results[src][tgt] = ResonanceMetrics(0.0, 0.0, 0.0)
                    continue
                
                net = sum(shifts)
                eff = net / len(shifts)
                var = statistics.variance(shifts) if len(shifts) > 1 else 0.0
                results[src][tgt] = ResonanceMetrics(net, eff, var)
        return results

    def render_markdown(self, metrics: Dict[str, Dict[str, ResonanceMetrics]]) -> str:
        header = "| Source | Target | Net Shift | Efficiency | Variance |"
        sep = "|---|---|---|---|---|"
        rows = [header, sep]
        for src in self.segments:
            for tgt in self.segments:
                m = metrics[src][tgt]
                rows.append(f"| {src} | {tgt} | {m.net_shift:+.3f} | {m.efficiency:+.3f} | {m.variance:.3f} |")
        return "\n".join(rows)
