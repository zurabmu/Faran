from typing import Protocol

from faran.types.array import Array

from jaxtyping import Float


class PoseReference(Protocol):
    def poses(self) -> Float[Array, "T 3"]:
        """Returns the poses [x, y, angle] per time step, in m and rad. Angles are
        counterclockwise from the x axis."""
        ...

    def velocities(self) -> Float[Array, "T 3"]:
        """Returns the velocities [x, y, angular] per time step, in m/s and rad/s."""
        ...

    def accelerations(self) -> Float[Array, "T 3"]:
        """Returns the accelerations [x, y, angular] per time step, in m/s² and
        rad/s²."""
        ...

    @property
    def horizon(self) -> int:
        """Number of time steps of the reference."""
        ...


class PoseTrajectory[PoseReferenceT](Protocol):
    def query(self, times: Float[Array, " T"]) -> PoseReferenceT:
        """Returns the pose, velocity and acceleration of the trajectory at the given
        times, in seconds."""
        ...
