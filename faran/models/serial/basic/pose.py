from typing import Sequence
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    Array,
    DataType,
    SerialPoses,
    PlanarPoint,
    NumPyPlanarPoseCoordinates,
)
from faran.models.serial.basic.chain import NumPySerialChain
from faran.models.serial.basic.frames import RolloutValues, Frame, offset_by
from faran.models.serial.basic.kinematics import mount_and_link_frames

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPySerialPoses(SerialPoses):
    """Poses of a point on a link per time step and rollout, in the world frame."""

    _x: Float[Array, "T M"]
    _y: Float[Array, "T M"]
    _angle: Float[Array, "T M"]

    @staticmethod
    def create(
        *, x: Float[Array, "T M"], y: Float[Array, "T M"], angle: Float[Array, "T M"]
    ) -> "NumPySerialPoses":
        return NumPySerialPoses(_x=x, _y=y, _angle=angle)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3 M"]:
        return self.array

    def x(self) -> Float[Array, "T M"]:
        return self._x

    def y(self) -> Float[Array, "T M"]:
        return self._y

    def angle(self) -> Float[Array, "T M"]:
        return self._angle

    def positions(self) -> Float[Array, "T 2 M"]:
        return self.array[:, :2]

    @property
    def horizon(self) -> int:
        return self._x.shape[0]

    @property
    def rollout_count(self) -> int:
        return self._x.shape[1]

    @cached_property
    def array(self) -> Float[Array, "T 3 M"]:
        return np.stack([self._x, self._y, self._angle], axis=1)


def pose_sequence_from(poses: NumPySerialPoses) -> NumPyPlanarPoseCoordinates:
    return NumPyPlanarPoseCoordinates.create(
        x=poses.x()[:, 0], y=poses.y()[:, 0], angle=poses.angle()[:, 0]
    )


def poses_of(
    *,
    chain: NumPySerialChain,
    positions: Sequence[RolloutValues],
    mount: Frame,
    link: int,
    point: PlanarPoint,
) -> NumPySerialPoses:
    zeros = [np.zeros_like(position) for position in positions]
    frame = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=positions,
        velocities=zeros,
        accelerations=zeros,
    )[link]
    pose = offset_by(frame, offset=point)
    rollout_shape = np.shape(positions[0])

    return NumPySerialPoses.create(
        x=np.broadcast_to(pose.x, rollout_shape),
        y=np.broadcast_to(pose.y, rollout_shape),
        angle=np.broadcast_to(pose.angle, rollout_shape),
    )
