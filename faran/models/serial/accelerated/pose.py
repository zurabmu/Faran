from dataclasses import dataclass
from functools import cached_property, partial

from faran.types import jaxtyped, pytree, Array, DataType, SerialPoses
from faran.models.serial.accelerated.chain import JaxSerialChain
from faran.models.serial.accelerated.frames import Frame
from faran.models.serial.accelerated.kinematics import mount_and_link_frames

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialPoses(SerialPoses):
    """Poses of the mount or a link per time step and rollout, in the world frame."""

    x_array: Float[JaxArray, "T M"]
    y_array: Float[JaxArray, "T M"]
    heading_array: Float[JaxArray, "T M"]

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3 M"]:
        return self._numpy_array

    def x(self) -> Float[Array, "T M"]:
        return np.asarray(self.x_array)

    def y(self) -> Float[Array, "T M"]:
        return np.asarray(self.y_array)

    def heading(self) -> Float[Array, "T M"]:
        return np.asarray(self.heading_array)

    @property
    def horizon(self) -> int:
        return self.x_array.shape[0]

    @property
    def rollout_count(self) -> int:
        return self.x_array.shape[1]

    @property
    def array(self) -> Float[JaxArray, "T 3 M"]:
        return jnp.stack([self.x_array, self.y_array, self.heading_array], axis=1)

    @cached_property
    def _numpy_array(self) -> Float[Array, "T 3 M"]:
        return np.asarray(self.array)


@partial(jax.jit, static_argnames=("chain", "link"))
def poses_of(
    coordinates: Float[JaxArray, "T D M"],
    mount: Frame,
    *,
    chain: JaxSerialChain,
    link: int,
) -> JaxSerialPoses:
    positions = list(jnp.moveaxis(coordinates, 1, 0))
    zeros = [jnp.zeros_like(position) for position in positions]
    pose = mount_and_link_frames(
        chain=chain,
        mount=mount,
        positions=positions,
        velocities=zeros,
        accelerations=zeros,
    )[link]
    rollout_shape = positions[0].shape

    return JaxSerialPoses(
        *(
            jnp.broadcast_to(component, rollout_shape)
            for component in (pose.x, pose.y, pose.angle)
        )
    )
