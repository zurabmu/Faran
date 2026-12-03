from dataclasses import dataclass

from faran.types.array import Array, DataType, jaxtyped
from faran.types.trajectories.common import PlanarPoseComponents, PlanarPoseReference

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPyPlanarPoseComponents(PlanarPoseComponents):
    """The x, y and angle components of poses, or of their derivatives, per time step."""

    array: Float[Array, "T 3"]

    @staticmethod
    def create(
        *, x: Float[Array, " T"], y: Float[Array, " T"], angle: Float[Array, " T"]
    ) -> "NumPyPlanarPoseComponents":
        """Creates the components from one array per component."""
        return NumPyPlanarPoseComponents(np.stack([x, y, angle], axis=1))

    @staticmethod
    def wrap(array: Float[Array, "T 3"]) -> "NumPyPlanarPoseComponents":
        """Creates the components from an array with the x, y and angle components in
        its columns."""
        return NumPyPlanarPoseComponents(array)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        return self.array

    def x(self) -> Float[Array, " T"]:
        return self.array[:, 0]

    def y(self) -> Float[Array, " T"]:
        return self.array[:, 1]

    def angle(self) -> Float[Array, " T"]:
        return self.array[:, 2]


@dataclass(kw_only=True, frozen=True)
class NumPyPlanarPoseReference(PlanarPoseReference):
    """Poses, velocities and accelerations of a planar frame per time step."""

    _poses: NumPyPlanarPoseComponents
    _velocities: NumPyPlanarPoseComponents
    _accelerations: NumPyPlanarPoseComponents

    @staticmethod
    def create(
        *,
        poses: NumPyPlanarPoseComponents,
        velocities: NumPyPlanarPoseComponents,
        accelerations: NumPyPlanarPoseComponents,
    ) -> "NumPyPlanarPoseReference":
        """Creates a reference from the poses and their derivatives per time step."""
        return NumPyPlanarPoseReference(
            _poses=poses, _velocities=velocities, _accelerations=accelerations
        )

    def poses(self) -> NumPyPlanarPoseComponents:
        return self._poses

    def velocities(self) -> NumPyPlanarPoseComponents:
        return self._velocities

    def accelerations(self) -> NumPyPlanarPoseComponents:
        return self._accelerations
