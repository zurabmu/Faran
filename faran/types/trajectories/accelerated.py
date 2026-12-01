from dataclasses import dataclass

from faran.types.array import Array, jaxtyped
from faran.types.pytrees import pytree
from faran.types.trajectories.common import PoseReference

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(kw_only=True, frozen=True)
class JaxPoseReference(PoseReference):
    """Pose, velocity and acceleration of a planar frame per time step."""

    poses_array: Float[JaxArray, "T 3"]
    velocities_array: Float[JaxArray, "T 3"]
    accelerations_array: Float[JaxArray, "T 3"]

    @staticmethod
    def create(
        *,
        poses: Float[Array, "T 3"] | Float[JaxArray, "T 3"],
        velocities: Float[Array, "T 3"] | Float[JaxArray, "T 3"],
        accelerations: Float[Array, "T 3"] | Float[JaxArray, "T 3"],
    ) -> "JaxPoseReference":
        """Creates a pose reference.

        Args:
            poses: Poses [x, y, angle] per time step, in m and rad.
            velocities: Velocities [x, y, angular] per time step, in m/s and rad/s.
            accelerations: Accelerations [x, y, angular] per time step, in m/s² and
                rad/s².
        """
        return JaxPoseReference(
            poses_array=jnp.asarray(poses, dtype=float),
            velocities_array=jnp.asarray(velocities, dtype=float),
            accelerations_array=jnp.asarray(accelerations, dtype=float),
        )

    def poses(self) -> Float[Array, "T 3"]:
        return np.asarray(self.poses_array)

    def velocities(self) -> Float[Array, "T 3"]:
        return np.asarray(self.velocities_array)

    def accelerations(self) -> Float[Array, "T 3"]:
        return np.asarray(self.accelerations_array)

    @property
    def horizon(self) -> int:
        return self.poses_array.shape[0]
