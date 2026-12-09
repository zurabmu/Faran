from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    pytree,
    Array,
    EnergyBatch,
    EnergySequence,
)
from faran.models.serial.accelerated.chain import JaxSerialChain
from faran.models.serial.accelerated.frames import RolloutValues, Frame, MovingBody
from faran.models.serial.accelerated.kinematics import moving_bodies

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxEnergyBatch(EnergyBatch):
    """Kinetic and potential energy of a serial chain per time step and rollout, in J,
    in the world frame. Potential energy is zero at y = 0."""

    kinetic_array: Float[JaxArray, "T M"]
    potential_array: Float[JaxArray, "T M"]

    def kinetic(self) -> Float[Array, "T M"]:
        return np.asarray(self.kinetic_array)

    def potential(self) -> Float[Array, "T M"]:
        return np.asarray(self.potential_array)

    def total(self) -> Float[Array, "T M"]:
        return self.kinetic() + self.potential()


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxEnergySequence(EnergySequence):
    """Kinetic and potential energy of a serial chain per time step, in J, in the
    world frame. Potential energy is zero at y = 0."""

    kinetic_array: Float[JaxArray, " T"]
    potential_array: Float[JaxArray, " T"]

    def kinetic(self) -> Float[Array, " T"]:
        return np.asarray(self.kinetic_array)

    def potential(self) -> Float[Array, " T"]:
        return np.asarray(self.potential_array)

    def total(self) -> Float[Array, " T"]:
        return self.kinetic() + self.potential()


def energy_sequence_from(energy: JaxEnergyBatch) -> JaxEnergySequence:
    return JaxEnergySequence(
        kinetic_array=energy.kinetic_array[:, 0],
        potential_array=energy.potential_array[:, 0],
    )


@jax.jit(static_argnames=("chain",))
def energy_of(
    positions: Float[JaxArray, "T D M"],
    velocities: Float[JaxArray, "T D M"],
    mount: Frame,
    *,
    chain: JaxSerialChain,
) -> JaxEnergyBatch:
    bodies = moving_bodies(
        chain=chain,
        mount=mount,
        positions=list(jnp.moveaxis(positions, 1, 0)),
        velocities=list(jnp.moveaxis(velocities, 1, 0)),
    )
    rollout_shape = (positions.shape[0], positions.shape[2])

    return JaxEnergyBatch(
        kinetic_array=jnp.broadcast_to(
            sum(kinetic_energy(body) for body in bodies), rollout_shape
        ),
        potential_array=jnp.broadcast_to(
            sum(potential_energy(body, gravity=chain.gravity) for body in bodies),
            rollout_shape,
        ),
    )


def kinetic_energy(body: MovingBody) -> RolloutValues:
    center = body.center

    return (
        0.5 * body.mass * (center.velocity_x**2 + center.velocity_y**2)
        + 0.5 * body.inertia * center.angular_velocity**2
    )


def potential_energy(body: MovingBody, *, gravity: float) -> RolloutValues:
    return body.mass * gravity * body.center.y
