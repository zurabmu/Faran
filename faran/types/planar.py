from typing import NamedTuple


class PlanarPose(NamedTuple):
    """A planar pose, in m and rad. The angle is counterclockwise from the x axis."""

    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0


class PlanarPoint(NamedTuple):
    """A planar point, in m."""

    x: float = 0.0
    y: float = 0.0


class PlanarVelocity(NamedTuple):
    """A planar velocity, in m/s and rad/s. The angular velocity is counterclockwise."""

    x: float = 0.0
    y: float = 0.0
    angular: float = 0.0
