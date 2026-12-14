from typing import NamedTuple, Protocol, runtime_checkable

from faran.types.array import Array, DataType

from jaxtyping import Float


class PlanarAmplitude(NamedTuple):
    """The amplitudes of the x, y and angle coordinates of a planar pose, in m and
    rad."""

    x: float
    y: float
    angle: float

    @staticmethod
    def of(*, x: float, y: float, angle: float) -> "PlanarAmplitude":
        """Creates the amplitudes of a planar pose."""
        return PlanarAmplitude(x=x, y=y, angle=angle)


@runtime_checkable
class PlanarPoseCoordinates(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        """Returns the x, y and angle coordinates per time step as a NumPy array."""
        ...

    def x(self) -> Float[Array, " T"]:
        """Returns the x coordinate per time step."""
        ...

    def y(self) -> Float[Array, " T"]:
        """Returns the y coordinate per time step."""
        ...

    def angle(self) -> Float[Array, " T"]:
        """Returns the angle coordinate per time step."""
        ...

    def positions(self) -> Float[Array, "T 2"]:
        """Returns the x and y coordinates per time step as a NumPy array."""
        ...


class PlanarPoseReference(Protocol):
    def poses(self) -> PlanarPoseCoordinates:
        """Returns the poses per time step, in m and rad. Angles are counterclockwise
        from the x axis."""
        ...

    def velocities(self) -> PlanarPoseCoordinates:
        """Returns the velocities of the poses per time step, in m/s and rad/s."""
        ...

    def accelerations(self) -> PlanarPoseCoordinates:
        """Returns the accelerations of the poses per time step, in m/s² and rad/s²."""
        ...


class PlanarPoseTrajectory[PoseReferenceT](Protocol):
    def query(self, times: Float[Array, " T"]) -> PoseReferenceT:
        """Returns the poses, velocities and accelerations of the trajectory at the
        given times, in s."""
        ...
