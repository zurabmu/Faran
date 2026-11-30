from typing import Final, NamedTuple


class SerialPose(NamedTuple):
    """A planar pose, in meters and radians. The angle is counterclockwise from the x
    axis."""

    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0


class SerialPoint(NamedTuple):
    """A planar point, in meters."""

    x: float = 0.0
    y: float = 0.0


class SerialVelocity(NamedTuple):
    """A planar velocity, in m/s and rad/s. The angular velocity is counterclockwise."""

    x: float = 0.0
    y: float = 0.0
    angular: float = 0.0


NO_LIMITS: Final = (float("-inf"), float("inf"))
