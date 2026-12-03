from typing import NamedTuple, Protocol

from faran.types.array import Array, DataType

from jaxtyping import Float


class PlanarPose(NamedTuple):
    """A planar pose, in m and rad. The angle is counterclockwise from the x axis."""

    x: float
    y: float
    angle: float


class PlanarAmplitude(NamedTuple):
    """The amplitudes of the x, y and angle components of a planar pose, in m and
    rad."""

    x: float
    y: float
    angle: float


class PlanarPoseComponents(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        """Returns the x, y and angle components per time step as a NumPy array."""
        ...

    def x(self) -> Float[Array, " T"]:
        """Returns the x component per time step."""
        ...

    def y(self) -> Float[Array, " T"]:
        """Returns the y component per time step."""
        ...

    def angle(self) -> Float[Array, " T"]:
        """Returns the angle component per time step."""
        ...


class PlanarPoseReference(Protocol):
    def poses(self) -> PlanarPoseComponents:
        """Returns the poses per time step, in m and rad. Angles are counterclockwise
        from the x axis."""
        ...

    def velocities(self) -> PlanarPoseComponents:
        """Returns the velocities of the poses per time step, in m/s and rad/s."""
        ...

    def accelerations(self) -> PlanarPoseComponents:
        """Returns the accelerations of the poses per time step, in m/s² and rad/s²."""
        ...


class PlanarPoseTrajectory[PoseReferenceT](Protocol):
    def query(self, times: Float[Array, " T"]) -> PoseReferenceT:
        """Returns the poses, velocities and accelerations of the trajectory at the
        given times, in s."""
        ...
