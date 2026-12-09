from typing import Sequence
from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    EnergyBatch,
    EnergySequence,
)
from faran.models.serial.basic.chain import NumPySerialChain
from faran.models.serial.basic.frames import RolloutValues, Frame, MovingBody
from faran.models.serial.basic.kinematics import moving_bodies

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPyEnergyBatch(EnergyBatch):
    """Kinetic and potential energy of a serial chain per time step and rollout, in J,
    in the world frame. Potential energy is zero at y = 0."""

    _kinetic: Float[Array, "T M"]
    _potential: Float[Array, "T M"]

    @staticmethod
    def create(
        *, kinetic: Float[Array, "T M"], potential: Float[Array, "T M"]
    ) -> "NumPyEnergyBatch":
        return NumPyEnergyBatch(_kinetic=kinetic, _potential=potential)

    def kinetic(self) -> Float[Array, "T M"]:
        return self._kinetic

    def potential(self) -> Float[Array, "T M"]:
        return self._potential

    def total(self) -> Float[Array, "T M"]:
        return self._kinetic + self._potential


@jaxtyped
@dataclass(frozen=True)
class NumPyEnergySequence(EnergySequence):
    """Kinetic and potential energy of a serial chain per time step, in J, in the
    world frame. Potential energy is zero at y = 0."""

    _kinetic: Float[Array, " T"]
    _potential: Float[Array, " T"]

    @staticmethod
    def create(
        *, kinetic: Float[Array, " T"], potential: Float[Array, " T"]
    ) -> "NumPyEnergySequence":
        return NumPyEnergySequence(_kinetic=kinetic, _potential=potential)

    def kinetic(self) -> Float[Array, " T"]:
        return self._kinetic

    def potential(self) -> Float[Array, " T"]:
        return self._potential

    def total(self) -> Float[Array, " T"]:
        return self._kinetic + self._potential


def energy_sequence_from(energy: NumPyEnergyBatch) -> NumPyEnergySequence:
    return NumPyEnergySequence.create(
        kinetic=energy.kinetic()[:, 0], potential=energy.potential()[:, 0]
    )


def energy_of(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[RolloutValues],
    velocities: Sequence[RolloutValues],
) -> NumPyEnergyBatch:
    bodies = moving_bodies(
        chain=chain, mount=mount, positions=positions, velocities=velocities
    )
    rollout_shape = np.shape(positions[0])

    return NumPyEnergyBatch.create(
        kinetic=np.broadcast_to(
            sum(kinetic_energy(body) for body in bodies), rollout_shape
        ),
        potential=np.broadcast_to(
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
