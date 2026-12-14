from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    pytree,
    Array,
    DataType,
    SerialPoses,
    PlanarPoint,
    JaxPlanarPoseCoordinates,
)
from faran.models.serial.accelerated.chain import JaxSerialChain
from faran.models.serial.accelerated.frames import Frame, offset_by
from faran.models.serial.accelerated.kinematics import mount_and_link_frames

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialPoses(SerialPoses):
    """Poses of a point on a link per time step and rollout, in the world frame."""

    x_array: Float[JaxArray, "T M"]
    y_array: Float[JaxArray, "T M"]
    angle_array: Float[JaxArray, "T M"]

    @staticmethod
    def create(
        *,
        x: Float[JaxArray, "T M"],
        y: Float[JaxArray, "T M"],
        angle: Float[JaxArray, "T M"],
    ) -> "JaxSerialPoses":
        return JaxSerialPoses(x_array=x, y_array=y, angle_array=angle)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3 M"]:
        return self._numpy_array

    def x(self) -> Float[Array, "T M"]:
        return np.asarray(self.x_array)

    def y(self) -> Float[Array, "T M"]:
        return np.asarray(self.y_array)

    def angle(self) -> Float[Array, "T M"]:
        return np.asarray(self.angle_array)

    def positions(self) -> Float[Array, "T 2 M"]:
        return self._numpy_array[:, :2]

    @property
    def horizon(self) -> int:
        return self.x_array.shape[0]

    @property
    def rollout_count(self) -> int:
        return self.x_array.shape[1]

    @property
    def array(self) -> Float[JaxArray, "T 3 M"]:
        return jnp.stack([self.x_array, self.y_array, self.angle_array], axis=1)

    @cached_property
    def _numpy_array(self) -> Float[Array, "T 3 M"]:
        return np.asarray(self.array)


def pose_sequence_from(poses: JaxSerialPoses) -> JaxPlanarPoseCoordinates:
    return JaxPlanarPoseCoordinates.create(
        x=poses.x_array[:, 0], y=poses.y_array[:, 0], angle=poses.angle_array[:, 0]
    )


@jax.jit(static_argnames=("chain", "link", "point"))
def poses_of(
    coordinates: Float[JaxArray, "T D M"],
    mount: Frame,
    *,
    chain: JaxSerialChain,
    link: int,
    point: PlanarPoint,
) -> JaxSerialPoses:
    positions = list(jnp.moveaxis(coordinates, 1, 0))
    zeros = [jnp.zeros_like(position) for position in positions]
    frame = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=positions,
        velocities=zeros,
        accelerations=zeros,
    )[link]
    pose = offset_by(frame, offset=point)
    rollout_shape = positions[0].shape

    return JaxSerialPoses(
        *(
            jnp.broadcast_to(coordinate, rollout_shape)
            for coordinate in (pose.x, pose.y, pose.angle)
        )
    )
