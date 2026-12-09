from typing import NamedTuple, overload

from faran.types.array import Array

from jaxtyping import Float


class PlanarPose(NamedTuple):
    """A planar pose, in m and rad. The angle is counterclockwise from the x axis."""

    x: float
    y: float
    angle: float

    @staticmethod
    def of(*, x: float = 0.0, y: float = 0.0, angle: float = 0.0) -> "PlanarPose":
        """Creates a planar pose. Coordinates that are not given are zero."""
        return PlanarPose(x=x, y=y, angle=angle)

    @staticmethod
    def origin() -> "PlanarPose":
        """Returns the pose at the origin, with an angle of zero."""
        return PlanarPose.of()


class PlanarPoint(NamedTuple):
    """A planar point, in m."""

    x: float
    y: float

    @overload
    @staticmethod
    def of(point: Float[Array, "2"], /) -> "PlanarPoint": ...

    @overload
    @staticmethod
    def of(*, x: float = 0.0, y: float = 0.0) -> "PlanarPoint": ...

    @staticmethod
    def of(
        point: Float[Array, "2"] | None = None, /, *, x: float = 0.0, y: float = 0.0
    ) -> "PlanarPoint":
        """Creates a planar point from its coordinates, or from an array of its x and y
        coordinates. Coordinates that are not given are zero."""
        if point is None:
            return PlanarPoint(x=x, y=y)

        return PlanarPoint(x=float(point[0]), y=float(point[1]))

    @staticmethod
    def origin() -> "PlanarPoint":
        """Returns the point at the origin."""
        return PlanarPoint.of()


class PlanarVelocity(NamedTuple):
    """A planar velocity, in m/s and rad/s. The angular velocity is counterclockwise."""

    x: float
    y: float
    angular: float

    @staticmethod
    def of(*, x: float = 0.0, y: float = 0.0, angular: float = 0.0) -> "PlanarVelocity":
        """Creates a planar velocity. Coordinates that are not given are zero."""
        return PlanarVelocity(x=x, y=y, angular=angular)

    @staticmethod
    def zero() -> "PlanarVelocity":
        """Returns the velocity of a body at rest."""
        return PlanarVelocity.of()


class PlanarMomentum(NamedTuple):
    """A planar linear momentum, in kg m/s."""

    x: float
    y: float
