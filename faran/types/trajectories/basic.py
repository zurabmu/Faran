from dataclasses import dataclass

from faran.types.array import Array, DataType, jaxtyped
from faran.types.trajectories.common import PlanarPoseCoordinates, PlanarPoseReference

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPyPlanarPoseCoordinates(PlanarPoseCoordinates):
    """The x, y and angle coordinates of a pose, a velocity or an acceleration at each time
    step."""

    array: Float[Array, "T 3"]

    @staticmethod
    def create(
        *, x: Float[Array, " T"], y: Float[Array, " T"], angle: Float[Array, " T"]
    ) -> "NumPyPlanarPoseCoordinates":
        """Creates the coordinates from one array per coordinate."""
        return NumPyPlanarPoseCoordinates(np.stack([x, y, angle], axis=1))

    @staticmethod
    def wrap(array: Float[Array, "T 3"]) -> "NumPyPlanarPoseCoordinates":
        """Creates the coordinates from an array whose columns are the x, y and angle
        coordinates."""
        return NumPyPlanarPoseCoordinates(array)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        return self.array

    def x(self) -> Float[Array, " T"]:
        return self.array[:, 0]

    def y(self) -> Float[Array, " T"]:
        return self.array[:, 1]

    def angle(self) -> Float[Array, " T"]:
        return self.array[:, 2]

    def positions(self) -> Float[Array, "T 2"]:
        return self.array[:, :2]


@dataclass(kw_only=True, frozen=True)
class NumPyPlanarPoseReference(PlanarPoseReference):
    """Poses, velocities and accelerations of a planar frame per time step."""

    _poses: NumPyPlanarPoseCoordinates
    _velocities: NumPyPlanarPoseCoordinates
    _accelerations: NumPyPlanarPoseCoordinates

    @staticmethod
    def create(
        *,
        poses: NumPyPlanarPoseCoordinates,
        velocities: NumPyPlanarPoseCoordinates,
        accelerations: NumPyPlanarPoseCoordinates,
    ) -> "NumPyPlanarPoseReference":
        """Creates a reference from the poses, velocities and accelerations per time step."""
        return NumPyPlanarPoseReference(
            _poses=poses, _velocities=velocities, _accelerations=accelerations
        )

    def poses(self) -> NumPyPlanarPoseCoordinates:
        return self._poses

    def velocities(self) -> NumPyPlanarPoseCoordinates:
        return self._velocities

    def accelerations(self) -> NumPyPlanarPoseCoordinates:
        return self._accelerations
