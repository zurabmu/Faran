from dataclasses import dataclass

from faran.types.array import Array, jaxtyped
from faran.types.trajectories.common import PoseReference

from jaxtyping import Float


@jaxtyped
@dataclass(kw_only=True, frozen=True)
class NumPyPoseReference(PoseReference):
    """Pose, velocity and acceleration of a planar frame per time step."""

    _poses: Float[Array, "T 3"]
    _velocities: Float[Array, "T 3"]
    _accelerations: Float[Array, "T 3"]

    @staticmethod
    def create(
        *,
        poses: Float[Array, "T 3"],
        velocities: Float[Array, "T 3"],
        accelerations: Float[Array, "T 3"],
    ) -> "NumPyPoseReference":
        """Creates a pose reference.

        Args:
            poses: Poses [x, y, angle] per time step, in m and rad.
            velocities: Velocities [x, y, angular] per time step, in m/s and rad/s.
            accelerations: Accelerations [x, y, angular] per time step, in m/s² and
                rad/s².
        """
        return NumPyPoseReference(
            _poses=poses, _velocities=velocities, _accelerations=accelerations
        )

    def poses(self) -> Float[Array, "T 3"]:
        return self._poses

    def velocities(self) -> Float[Array, "T 3"]:
        return self._velocities

    def accelerations(self) -> Float[Array, "T 3"]:
        return self._accelerations

    @property
    def horizon(self) -> int:
        return self._poses.shape[0]
