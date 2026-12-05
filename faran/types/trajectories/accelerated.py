from dataclasses import dataclass
from functools import cached_property

from faran.types.array import Array, DataType, jaxtyped
from faran.types.pytrees import pytree
from faran.types.trajectories.common import PlanarPoseComponents, PlanarPoseReference

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxPlanarPoseComponents(PlanarPoseComponents):
    """The x, y and angle components of poses, or of their derivatives, per time step."""

    array: Float[JaxArray, "T 3"]

    @staticmethod
    def create(
        *,
        x: Float[JaxArray, " T"],
        y: Float[JaxArray, " T"],
        angle: Float[JaxArray, " T"],
    ) -> "JaxPlanarPoseComponents":
        """Creates the components from one array per component."""
        return JaxPlanarPoseComponents(jnp.stack([x, y, angle], axis=1))

    @staticmethod
    def wrap(array: Float[JaxArray, "T 3"]) -> "JaxPlanarPoseComponents":
        """Creates the components from an array with the x, y and angle components in
        its columns."""
        return JaxPlanarPoseComponents(array)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        return self._numpy_array

    def x(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 0]

    def y(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 1]

    def angle(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 2]

    @property
    def x_array(self) -> Float[JaxArray, " T"]:
        """The x component per time step."""
        return self.array[:, 0]

    @property
    def y_array(self) -> Float[JaxArray, " T"]:
        """The y component per time step."""
        return self.array[:, 1]

    @property
    def angle_array(self) -> Float[JaxArray, " T"]:
        """The angle component per time step."""
        return self.array[:, 2]

    @cached_property
    def _numpy_array(self) -> Float[Array, "T 3"]:
        return np.asarray(self.array)


@pytree
@dataclass(kw_only=True, frozen=True)
class JaxPlanarPoseReference(PlanarPoseReference):
    """Poses, velocities and accelerations of a planar frame per time step."""

    _poses: JaxPlanarPoseComponents
    _velocities: JaxPlanarPoseComponents
    _accelerations: JaxPlanarPoseComponents

    @staticmethod
    def create(
        *,
        poses: JaxPlanarPoseComponents,
        velocities: JaxPlanarPoseComponents,
        accelerations: JaxPlanarPoseComponents,
    ) -> "JaxPlanarPoseReference":
        """Creates a reference from the poses and their derivatives per time step."""
        return JaxPlanarPoseReference(
            _poses=poses, _velocities=velocities, _accelerations=accelerations
        )

    def poses(self) -> JaxPlanarPoseComponents:
        return self._poses

    def velocities(self) -> JaxPlanarPoseComponents:
        return self._velocities

    def accelerations(self) -> JaxPlanarPoseComponents:
        return self._accelerations
