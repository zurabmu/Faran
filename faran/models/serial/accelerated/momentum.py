from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    pytree,
    Array,
    PlanarMomentumBatch,
    PlanarMomentumSequence,
)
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
class JaxPlanarMomentumBatch(PlanarMomentumBatch):
    """Linear momentum of a serial chain per time step and rollout, in kg m/s, in the
    world frame."""

    x_array: Float[JaxArray, "T M"]
    y_array: Float[JaxArray, "T M"]

    def x(self) -> Float[Array, "T M"]:
        return np.asarray(self.x_array)

    def y(self) -> Float[Array, "T M"]:
        return np.asarray(self.y_array)


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxPlanarMomentumSequence(PlanarMomentumSequence):
    """Linear momentum of a serial chain per time step, in kg m/s, in the world
    frame."""

    x_array: Float[JaxArray, " T"]
    y_array: Float[JaxArray, " T"]

    def x(self) -> Float[Array, " T"]:
        return np.asarray(self.x_array)

    def y(self) -> Float[Array, " T"]:
        return np.asarray(self.y_array)


def momentum_sequence_from(
    momentum: JaxPlanarMomentumBatch,
) -> JaxPlanarMomentumSequence:
    return JaxPlanarMomentumSequence(
        x_array=momentum.x_array[:, 0], y_array=momentum.y_array[:, 0]
    )


@jax.jit(static_argnames=("chain",))
def momentum_of(
    positions: Float[JaxArray, "T D M"],
    velocities: Float[JaxArray, "T D M"],
    mount: Frame,
    *,
    chain: JaxSerialChain,
) -> JaxPlanarMomentumBatch:
    bodies = moving_bodies(
        chain=chain,
        mount=mount,
        positions=list(jnp.moveaxis(positions, 1, 0)),
        velocities=list(jnp.moveaxis(velocities, 1, 0)),
    )
    rollout_shape = (positions.shape[0], positions.shape[2])

    return JaxPlanarMomentumBatch(
        x_array=jnp.broadcast_to(
            sum(body.mass * body.center.velocity_x for body in bodies), rollout_shape
        ),
        y_array=jnp.broadcast_to(
            sum(body.mass * body.center.velocity_y for body in bodies), rollout_shape
        ),
    )
