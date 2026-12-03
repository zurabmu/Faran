from typing import NamedTuple


class SerialPoint(NamedTuple):
    """A planar point, in meters."""

    x: float = 0.0
    y: float = 0.0


class SerialVelocity(NamedTuple):
    """A planar velocity, in m/s and rad/s. The angular velocity is counterclockwise."""

    x: float = 0.0
    y: float = 0.0
    angular: float = 0.0
