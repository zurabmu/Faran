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
        """Creates a planar pose."""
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
        """Creates a planar point from the coordinates `x` and `y`, or from an array that
        contains the x and y coordinates."""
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
        """Creates a planar velocity."""
        return PlanarVelocity(x=x, y=y, angular=angular)

    @staticmethod
    def zero() -> "PlanarVelocity":
        """Returns the velocity of a body at rest."""
        return PlanarVelocity.of()


class PlanarWrench(NamedTuple):
    """A planar wrench, in N and N m. The moment is counterclockwise."""

    force_x: float
    force_y: float
    moment: float

    @staticmethod
    def of(
        *, force_x: float = 0.0, force_y: float = 0.0, moment: float = 0.0
    ) -> "PlanarWrench":
        """Creates a planar wrench."""
        return PlanarWrench(force_x=force_x, force_y=force_y, moment=moment)

    @staticmethod
    def zero() -> "PlanarWrench":
        """Returns the wrench with no force and no moment."""
        return PlanarWrench.of()


class PlanarMomentum(NamedTuple):
    """A planar linear momentum, in kg m/s."""

    x: float
    y: float
