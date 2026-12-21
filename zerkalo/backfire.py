"""Analysis of 'backfire' effects where messages produce the opposite of intended results."""

from typing import Any

def detect_backfire(timeline: list[dict[str, Any]], threshold: float = -0.05) -> list[dict[str, Any]]:
    """
    Identifies rounds and segments where support dropped significantly.
    
    A backfire occurs when a message intended to persuade instead triggers 
    a negative shift in support within a specific segment.
    
    Args:
        timeline: The simulation timeline from rundata.
        threshold: The negative delta required to trigger a backfire event (default -0.05).
        
    Returns:
        A list of dictionaries containing backfire event details.
    """
    events = []
    if len(timeline) < 2:
        return events

    for i in range(1, len(timeline)):
        prev_round = timeline[i - 1]
        curr_round = timeline[i]
        
        prev_segs = prev_round.get("segments", {})
        curr_segs = curr_round.get("segments", {})
        message = curr_round.get("message", "No message recorded")
        round_idx = curr_round.get("round", i)
        
        for seg_id, prev_val in prev_segs.items():
            if seg_id in curr_segs:
                delta = curr_segs[seg_id] - prev_val
                if delta <= threshold:
                    events.append({
                        "round": round_idx,
                        "segment": seg_id,
                        "delta": delta,
                        "message": message
                    })
    return events
