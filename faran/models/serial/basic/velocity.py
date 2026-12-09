from typing import Sequence
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    Array,
    DataType,
    SerialVelocities,
    NumPyPlanarPoseCoordinates,
    PlanarPoint,
)
from faran.models.serial.basic.chain import NumPySerialChain
from faran.models.serial.basic.frames import RolloutValues, Frame, offset_by
from faran.models.serial.basic.kinematics import mount_and_link_frames

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPySerialVelocities(SerialVelocities):
    """Velocities of a point on a link per time step and rollout, in the world
    frame."""

    _x: Float[Array, "T M"]
    _y: Float[Array, "T M"]
    _angular: Float[Array, "T M"]

    @staticmethod
    def create(
        *, x: Float[Array, "T M"], y: Float[Array, "T M"], angular: Float[Array, "T M"]
    ) -> "NumPySerialVelocities":
        return NumPySerialVelocities(_x=x, _y=y, _angular=angular)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3 M"]:
        return self.array

    def x(self) -> Float[Array, "T M"]:
        return self._x

    def y(self) -> Float[Array, "T M"]:
        return self._y

    def angular(self) -> Float[Array, "T M"]:
        return self._angular

    @property
    def horizon(self) -> int:
        return self._x.shape[0]

    @property
    def rollout_count(self) -> int:
        return self._x.shape[1]

    @cached_property
    def array(self) -> Float[Array, "T 3 M"]:
        return np.stack([self._x, self._y, self._angular], axis=1)


def velocity_sequence_from(
    velocities: NumPySerialVelocities,
) -> NumPyPlanarPoseCoordinates:
    return NumPyPlanarPoseCoordinates.create(
        x=velocities.x()[:, 0],
        y=velocities.y()[:, 0],
        angle=velocities.angular()[:, 0],
    )


def velocities_of(
    *,
    chain: NumPySerialChain,
    positions: Sequence[RolloutValues],
    velocities: Sequence[RolloutValues],
    mount: Frame,
    link: int,
    point: PlanarPoint,
) -> NumPySerialVelocities:
    zeros = [np.zeros_like(position) for position in positions]
    link_frame = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=positions,
        velocities=velocities,
        accelerations=zeros,
    )[link]
    frame = offset_by(link_frame, offset=point)
    rollout_shape = np.shape(positions[0])

    return NumPySerialVelocities(
        np.broadcast_to(frame.velocity_x, rollout_shape),
        np.broadcast_to(frame.velocity_y, rollout_shape),
        np.broadcast_to(frame.angular_velocity, rollout_shape),
    )
