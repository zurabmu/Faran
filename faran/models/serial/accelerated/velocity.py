from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    pytree,
    Array,
    DataType,
    SerialVelocities,
    JaxPlanarPoseCoordinates,
    PlanarPoint,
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
class JaxSerialVelocities(SerialVelocities):
    """Velocities of a point on a link per time step and rollout, in the world
    frame."""

    x_array: Float[JaxArray, "T M"]
    y_array: Float[JaxArray, "T M"]
    angular_array: Float[JaxArray, "T M"]

    @staticmethod
    def create(
        *,
        x: Float[JaxArray, "T M"],
        y: Float[JaxArray, "T M"],
        angular: Float[JaxArray, "T M"],
    ) -> "JaxSerialVelocities":
        return JaxSerialVelocities(x_array=x, y_array=y, angular_array=angular)

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3 M"]:
        return self._numpy_array

    def x(self) -> Float[Array, "T M"]:
        return np.asarray(self.x_array)

    def y(self) -> Float[Array, "T M"]:
        return np.asarray(self.y_array)

    def angular(self) -> Float[Array, "T M"]:
        return np.asarray(self.angular_array)

    @property
    def horizon(self) -> int:
        return self.x_array.shape[0]

    @property
    def rollout_count(self) -> int:
        return self.x_array.shape[1]

    @property
    def array(self) -> Float[JaxArray, "T 3 M"]:
        return jnp.stack([self.x_array, self.y_array, self.angular_array], axis=1)

    @cached_property
    def _numpy_array(self) -> Float[Array, "T 3 M"]:
        return np.asarray(self.array)


def velocity_sequence_from(
    velocities: JaxSerialVelocities,
) -> JaxPlanarPoseCoordinates:
    return JaxPlanarPoseCoordinates.create(
        x=velocities.x_array[:, 0],
        y=velocities.y_array[:, 0],
        angle=velocities.angular_array[:, 0],
    )


@jax.jit(static_argnames=("chain", "link", "point"))
def velocities_of(
    positions: Float[JaxArray, "T D M"],
    velocities: Float[JaxArray, "T D M"],
    mount: Frame,
    *,
    chain: JaxSerialChain,
    link: int,
    point: PlanarPoint,
) -> JaxSerialVelocities:
    joint_positions = list(jnp.moveaxis(positions, 1, 0))
    zeros = [jnp.zeros_like(position) for position in joint_positions]
    link_frame = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=joint_positions,
        velocities=list(jnp.moveaxis(velocities, 1, 0)),
        accelerations=zeros,
    )[link]
    frame = offset_by(link_frame, offset=point)
    rollout_shape = joint_positions[0].shape

    return JaxSerialVelocities(
        *(
            jnp.broadcast_to(coordinate, rollout_shape)
            for coordinate in (
                frame.velocity_x,
                frame.velocity_y,
                frame.angular_velocity,
            )
        )
    )
