from dataclasses import dataclass
from functools import cached_property

from faran.types.array import Array, DataType, jaxtyped
from faran.types.pytrees import pytree
from faran.types.trajectories.common import PlanarPoseCoordinates, PlanarPoseReference

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxPlanarPoseCoordinates(PlanarPoseCoordinates):
    """The x, y and angle coordinates of a pose, a velocity or an acceleration at each time
    step."""

    array: Float[JaxArray, "T 3"]

    @staticmethod
    def create(
        *,
        x: Float[JaxArray, " T"],
        y: Float[JaxArray, " T"],
        angle: Float[JaxArray, " T"],
    ) -> "JaxPlanarPoseCoordinates":
        """Creates the coordinates from one array per coordinate."""
        return JaxPlanarPoseCoordinates(jnp.stack([x, y, angle], axis=1))

    @staticmethod
    def wrap(array: Float[JaxArray, "T 3"]) -> "JaxPlanarPoseCoordinates":
        """Creates the coordinates from an array whose columns are the x, y and angle
        coordinates."""
        return JaxPlanarPoseCoordinates(array)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        return self._numpy_array

    def x(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 0]

    def y(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 1]

    def angle(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 2]

    def positions(self) -> Float[Array, "T 2"]:
        return self._numpy_array[:, :2]

    @property
    def x_array(self) -> Float[JaxArray, " T"]:
        """The x coordinate per time step."""
        return self.array[:, 0]

    @property
    def y_array(self) -> Float[JaxArray, " T"]:
        """The y coordinate per time step."""
        return self.array[:, 1]

    @property
    def angle_array(self) -> Float[JaxArray, " T"]:
        """The angle coordinate per time step."""
        return self.array[:, 2]

    @cached_property
    def _numpy_array(self) -> Float[Array, "T 3"]:
        return np.asarray(self.array)


@pytree
@dataclass(kw_only=True, frozen=True)
class JaxPlanarPoseReference(PlanarPoseReference):
    """Poses, velocities and accelerations of a planar frame per time step."""

    _poses: JaxPlanarPoseCoordinates
    _velocities: JaxPlanarPoseCoordinates
    _accelerations: JaxPlanarPoseCoordinates

    @staticmethod
    def create(
        *,
        poses: JaxPlanarPoseCoordinates,
        velocities: JaxPlanarPoseCoordinates,
        accelerations: JaxPlanarPoseCoordinates,
    ) -> "JaxPlanarPoseReference":
        """Creates a reference from the poses, velocities and accelerations per time step."""
        return JaxPlanarPoseReference(
            _poses=poses, _velocities=velocities, _accelerations=accelerations
        )

    def poses(self) -> JaxPlanarPoseCoordinates:
        return self._poses

    def velocities(self) -> JaxPlanarPoseCoordinates:
        return self._velocities

    def accelerations(self) -> JaxPlanarPoseCoordinates:
        return self._accelerations
