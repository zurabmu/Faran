from dataclasses import dataclass
from functools import partial

from faran.types import jaxtyped, pytree, Array, SerialMomentum
from faran.models.serial.accelerated.chain import JaxSerialChain
from faran.models.serial.accelerated.frames import Frame
from faran.models.serial.accelerated.kinematics import moving_bodies

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialMomentum(SerialMomentum):
    """Linear momentum of a serial chain per time step and rollout, in kg m/s, in the
    world frame."""

    horizontal_array: Float[JaxArray, "T M"]
    vertical_array: Float[JaxArray, "T M"]

    def horizontal(self) -> Float[Array, "T M"]:
        return np.asarray(self.horizontal_array)

    def vertical(self) -> Float[Array, "T M"]:
        return np.asarray(self.vertical_array)


@partial(jax.jit, static_argnames=("chain",))
def momentum_of(
    positions: Float[JaxArray, "T D M"],
    velocities: Float[JaxArray, "T D M"],
    mount: Frame,
    *,
    chain: JaxSerialChain,
) -> JaxSerialMomentum:
    bodies = moving_bodies(
        chain=chain,
        mount=mount,
        positions=list(jnp.moveaxis(positions, 1, 0)),
        velocities=list(jnp.moveaxis(velocities, 1, 0)),
    )
    rollout_shape = (positions.shape[0], positions.shape[2])

    return JaxSerialMomentum(
        horizontal_array=jnp.broadcast_to(
            sum(body.mass * body.center.velocity_x for body in bodies), rollout_shape
        ),
        vertical_array=jnp.broadcast_to(
            sum(body.mass * body.center.velocity_y for body in bodies), rollout_shape
        ),
    )
