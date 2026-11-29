from typing import Any, NamedTuple


class Integration(NamedTuple):
    """Positions and velocities integrated over a horizon, with the values the
    integration scheme evaluated in each time step."""

    positions: Any
    """Positions at each evaluation, of shape (T, S, D, M)."""

    velocities: Any
    """Velocities at each evaluation, of shape (T, S, D, M)."""

    accelerations: Any
    """Accelerations at each evaluation, of shape (T, S, D, M)."""

    step_positions: Any
    """Positions after each time step, of shape (T, D, M)."""

    step_velocities: Any
    """Velocities after each time step, of shape (T, D, M)."""
