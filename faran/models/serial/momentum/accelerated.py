from dataclasses import dataclass
from functools import partial

from faran.types import jaxtyped, pytree
from faran.models.serial.chain.accelerated import JaxSerialChain
from faran.models.serial.kinematics.common import Frame
from faran.models.serial.kinematics.accelerated import moving_bodies

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialMomentum:
    """Linear momentum of a serial chain per time step and rollout, in kg m/s, in the
    world frame."""

    horizontal: Float[JaxArray, "T M"]
    vertical: Float[JaxArray, "T M"]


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
        horizontal=jnp.broadcast_to(
            sum(body.mass * body.center.velocity_x for body in bodies), rollout_shape
        ),
        vertical=jnp.broadcast_to(
            sum(body.mass * body.center.velocity_y for body in bodies), rollout_shape
        ),
    )
