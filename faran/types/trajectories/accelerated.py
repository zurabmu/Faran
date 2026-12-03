from dataclasses import dataclass
from functools import cached_property

from faran.types.array import Array, DataType, jaxtyped
from faran.types.pytrees import pytree
from faran.types.trajectories.common import PoseComponents, PoseReference

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxPoseComponents(PoseComponents):
    """The x, y and angle components of poses, or of their derivatives, per time step."""

    array: Float[JaxArray, "T 3"]

    @staticmethod
    def create(
        *,
        x: Float[JaxArray, " T"],
        y: Float[JaxArray, " T"],
        angle: Float[JaxArray, " T"],
    ) -> "JaxPoseComponents":
        """Creates the components from one array per component."""
        return JaxPoseComponents(jnp.stack([x, y, angle], axis=1))

    @staticmethod
    def wrap(array: Float[JaxArray, "T 3"]) -> "JaxPoseComponents":
        """Creates the components from an array with the x, y and angle components in
        its columns."""
        return JaxPoseComponents(array)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        return self._numpy_array

    def x(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 0]

    def y(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 1]

    def angle(self) -> Float[Array, " T"]:
        return self._numpy_array[:, 2]

    @cached_property
    def _numpy_array(self) -> Float[Array, "T 3"]:
        return np.asarray(self.array)


@pytree
@dataclass(kw_only=True, frozen=True)
class JaxPoseReference(PoseReference):
    """Poses, velocities and accelerations of a planar frame per time step."""

    _poses: JaxPoseComponents
    _velocities: JaxPoseComponents
    _accelerations: JaxPoseComponents

    @staticmethod
    def create(
        *,
        poses: JaxPoseComponents,
        velocities: JaxPoseComponents,
        accelerations: JaxPoseComponents,
    ) -> "JaxPoseReference":
        """Creates a reference from the poses and their derivatives per time step."""
        return JaxPoseReference(
            _poses=poses, _velocities=velocities, _accelerations=accelerations
        )

    def poses(self) -> JaxPoseComponents:
        return self._poses

    def velocities(self) -> JaxPoseComponents:
        return self._velocities

    def accelerations(self) -> JaxPoseComponents:
        return self._accelerations
