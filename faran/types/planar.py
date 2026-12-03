from typing import NamedTuple


class PlanarPose(NamedTuple):
    """A planar pose, in m and rad. The angle is counterclockwise from the x axis."""

    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0
