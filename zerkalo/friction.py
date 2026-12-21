"""Step 3.5 — calculate social friction.

Models the resistance encountered by information as it traverses the synthetic public.
Friction is derived from persona inertia, network density, and ideological distance.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

class FrictionMetrics(BaseModel):
    """Quantified resistance to message propagation."""
    base_friction: float = Field(..., ge=0.0, le=1.0)
    ideological_drag: float = Field(..., ge=0.0, le=1.0)
    network_viscosity: float = Field(..., ge=0.0, le=1.0)
    total_friction: float = Field(..., ge=0.0, le=1.0)

def calculate_friction(
    persona_inertia: float,
    network_density: float,
    ideological_distance: float
) -> FrictionMetrics:
    """
    Calculates the friction coefficient for a message propagation event.
    
    Validates inputs are within [0.0, 1.0].
    """
    for val, name in [
        (persona_inertia, "persona_inertia"),
        (network_density, "network_density"),
        (ideological_distance, "ideological_distance")
    ]:
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be between 0.0 and 1.0")

    base = persona_inertia
    drag = ideological_distance
    viscosity = 1.0 - network_density
    
    total = (base * 0.4) + (drag * 0.4) + (viscosity * 0.2)
    
    return FrictionMetrics(
        base_friction=base,
        ideological_drag=drag,
        network_viscosity=viscosity,
        total_friction=min(1.0, max(0.0, total))
    )
