from dataclasses import dataclass


@dataclass(frozen=True)
class VelocityCommand:
    """Desired robot velocity expressed in the robot body frame."""

    vx: float
    vy: float
    vyaw: float
    valid: bool
