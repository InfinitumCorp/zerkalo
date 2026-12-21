"""Deterministic bounded-confidence counterfactual simulation on a social graph."""

from __future__ import annotations

import statistics
from typing import Literal, Sequence

import networkx as nx
from pydantic import BaseModel, Field


class Intervention(BaseModel):
    """Parameters for a counterfactual intervention."""

    kind: Literal[
        "remove_superspreaders",
        "dampen_echo_chambers",
        "delay_injection",
        "counter_message",
        "none",
    ]
    target_agents: Sequence[int] = Field(default_factory=list)
    edge_damping: float = 1.0
    delay_rounds: int = 0
    message_strength: float = 0.0


class CounterfactualResult(BaseModel):
    """Metrics comparing baseline vs intervened simulations."""

    baseline_support: float
    intervened_support: float
    ate_support: float
    baseline_polarization: float
    intervened_polarization: float
    ate_polarization: float
    rounds_simulated: int


def _get_metrics(stances: dict[int, float]) -> tuple[float, float]:
    """Calculate mean support and polarization (stdev) for a set of stances."""
    vals = list(stances.values())
    if not vals:
        return 0.0, 0.0
    mean = statistics.mean(vals)
    # Polarization is standard deviation of stances
    pol = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, pol


def _step(
    graph: nx.DiGraph,
    stances: dict[int, float],
    bound: float,
    intervention: Intervention,
    current_round: int,
) -> dict[int, float]:
    """Single step of bounded confidence opinion dynamics."""
    # Handle delay: if round < delay, intervention is effectively 'none'
    active_kind = intervention.kind
    if current_round < intervention.delay_rounds:
        active_kind = "none"

    new_stances = stances.copy()
    targets = set(intervention.target_agents)

    for node in graph.nodes:
        # In zerkalo/network.py, u -> v means u follows v (v influences u)
        # So successors(node) are the people 'node' follows.
        influencers = list(graph.successors(node))
        
        influence_delta = 0.0
        for n in influencers:
            # remove_superspreaders: target agents exert no influence on others
            if active_kind == "remove_superspreaders" and n in targets:
                continue
            
            weight = 1.0
            # dampen_echo_chambers: reduce influence from target agents
            if active_kind == "dampen_echo_chambers" and n in targets:
                weight = intervention.edge_damping
            
            diff = stances[n] - stances[node]
            if abs(diff) <= bound:
                # Standard BC model: move towards neighbor
                influence_delta += weight * diff * 0.2
        
        # counter_message / delay_injection: pull target agents towards neutral (0.0)
        if active_kind in ("counter_message", "delay_injection") and node in targets:
            influence_delta += intervention.message_strength * (0.0 - stances[node])
            
        new_stances[node] = max(-1.0, min(1.0, stances[node] + influence_delta))
    return new_stances


def simulate_counterfactual(
    graph: nx.DiGraph,
    initial_stances: dict[int, float],
    intervention: Intervention,
    rounds: int = 10,
    confidence_bound: float = 0.4,
) -> CounterfactualResult:
    """Simulate baseline and intervened scenarios and compare results."""
    base_stances = initial_stances.copy()
    int_stances = initial_stances.copy()
    
    none_intervention = Intervention(kind="none")
    
    for r in range(rounds):
        base_stances = _step(graph, base_stances, confidence_bound, none_intervention, r)
        int_stances = _step(graph, int_stances, confidence_bound, intervention, r)
        
    b_mean, b_pol = _get_metrics(base_stances)
    i_mean, i_pol = _get_metrics(int_stances)
    
    return CounterfactualResult(
        baseline_support=b_mean,
        intervened_support=i_mean,
        ate_support=i_mean - b_mean,
        baseline_polarization=b_pol,
        intervened_polarization=i_pol,
        ate_polarization=i_pol - b_pol,
        rounds_simulated=rounds,
    )
