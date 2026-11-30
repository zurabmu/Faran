from typing import Sequence
from dataclasses import dataclass

from faran.types import jaxtyped, Array, SerialMomentum
from faran.models.serial.basic.chain import NumPySerialChain
from faran.models.serial.basic.frames import RolloutValues, Frame
from faran.models.serial.basic.kinematics import moving_bodies

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPySerialMomentum(SerialMomentum):
    """Linear momentum of a serial chain per time step and rollout, in kg m/s, in the
    world frame."""

    _horizontal: Float[Array, "T M"]
    _vertical: Float[Array, "T M"]

    @staticmethod
    def create(
        *, horizontal: Float[Array, "T M"], vertical: Float[Array, "T M"]
    ) -> "NumPySerialMomentum":
        return NumPySerialMomentum(_horizontal=horizontal, _vertical=vertical)

    def horizontal(self) -> Float[Array, "T M"]:
        return self._horizontal

    def vertical(self) -> Float[Array, "T M"]:
        return self._vertical


def momentum_of(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[RolloutValues],
    velocities: Sequence[RolloutValues],
) -> NumPySerialMomentum:
    bodies = moving_bodies(
        chain=chain, mount=mount, positions=positions, velocities=velocities
    )
    rollout_shape = np.shape(positions[0])

    return NumPySerialMomentum.create(
        horizontal=np.broadcast_to(
            sum(body.mass * body.center.velocity_x for body in bodies), rollout_shape
        ),
        vertical=np.broadcast_to(
            sum(body.mass * body.center.velocity_y for body in bodies), rollout_shape
        ),
    )
