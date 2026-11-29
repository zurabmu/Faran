from dataclasses import dataclass
from functools import partial

from faran.types import jaxtyped, pytree, Array, SerialEnergy
from faran.models.serial.accelerated.chain import JaxSerialChain
from faran.models.serial.accelerated.frames import Values, Frame, MovingBody
from faran.models.serial.accelerated.kinematics import moving_bodies

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialEnergy(SerialEnergy):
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


@partial(jax.jit, static_argnames=("chain",))
def energy_of(
    positions: Float[JaxArray, "T D M"],
    velocities: Float[JaxArray, "T D M"],
    mount: Frame,
    *,
    chain: JaxSerialChain,
) -> JaxSerialEnergy:
    bodies = moving_bodies(
        chain=chain,
        mount=mount,
        positions=list(jnp.moveaxis(positions, 1, 0)),
        velocities=list(jnp.moveaxis(velocities, 1, 0)),
    )
    rollout_shape = (positions.shape[0], positions.shape[2])

    return JaxSerialEnergy(
        kinetic_array=jnp.broadcast_to(
            sum(kinetic_energy(body) for body in bodies), rollout_shape
        ),
        potential_array=jnp.broadcast_to(
            sum(potential_energy(body, gravity=chain.gravity) for body in bodies),
            rollout_shape,
        ),
    )


def kinetic_energy(body: MovingBody) -> Values:
    center = body.center

    return (
        0.5 * body.mass * (center.velocity_x**2 + center.velocity_y**2)
        + 0.5 * body.inertia * center.angular_velocity**2
    )


def potential_energy(body: MovingBody, *, gravity: float) -> Values:
    return body.mass * gravity * body.center.y
