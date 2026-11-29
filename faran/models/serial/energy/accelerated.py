from dataclasses import dataclass
from functools import partial

from faran.types import jaxtyped, pytree
from faran.models.serial.chain.accelerated import JaxSerialChain, Values
from faran.models.serial.kinematics.common import Frame, MovingBody
from faran.models.serial.kinematics.accelerated import moving_bodies

from jaxtyping import Array as JaxArray, Float

import jax
import jax.numpy as jnp


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialEnergy:
    """Kinetic and potential energy of a serial chain per time step and rollout, in J,
    in the world frame. Potential energy is zero at y = 0."""

    kinetic: Float[JaxArray, "T M"]
    potential: Float[JaxArray, "T M"]

    def total(self) -> Float[JaxArray, "T M"]:
        return self.kinetic + self.potential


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
        kinetic=jnp.broadcast_to(
            sum(kinetic_energy(body) for body in bodies), rollout_shape
        ),
        potential=jnp.broadcast_to(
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
