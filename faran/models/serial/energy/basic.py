from typing import Sequence
from dataclasses import dataclass

from faran.types import jaxtyped, Array
from faran.models.serial.chain.basic import NumPySerialChain, Values
from faran.models.serial.kinematics.common import Frame, MovingBody
from faran.models.serial.kinematics.basic import moving_bodies

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPySerialEnergy:
    """Kinetic and potential energy of a serial chain per time step and rollout, in J,
    in the world frame. Potential energy is zero at y = 0."""

    kinetic: Float[Array, "T M"]
    potential: Float[Array, "T M"]

    def total(self) -> Float[Array, "T M"]:
        return self.kinetic + self.potential


def energy_of(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
) -> NumPySerialEnergy:
    bodies = moving_bodies(
        chain=chain, mount=mount, positions=positions, velocities=velocities
    )
    rollout_shape = np.shape(positions[0])

    return NumPySerialEnergy(
        kinetic=np.broadcast_to(
            sum(kinetic_energy(body) for body in bodies), rollout_shape
        ),
        potential=np.broadcast_to(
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
