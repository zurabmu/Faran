from typing import Sequence
from dataclasses import dataclass

from faran.types import jaxtyped, Array
from faran.models.serial.chain.basic import NumPySerialChain, Values
from faran.models.serial.kinematics.common import Frame
from faran.models.serial.kinematics.basic import moving_bodies

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPySerialMomentum:
    """Linear momentum of a serial chain per time step and rollout, in kg m/s, in the
    world frame."""

    horizontal: Float[Array, "T M"]
    vertical: Float[Array, "T M"]


def momentum_of(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
) -> NumPySerialMomentum:
    bodies = moving_bodies(
        chain=chain, mount=mount, positions=positions, velocities=velocities
    )
    rollout_shape = np.shape(positions[0])

    return NumPySerialMomentum(
        horizontal=np.broadcast_to(
            sum(body.mass * body.center.velocity_x for body in bodies), rollout_shape
        ),
        vertical=np.broadcast_to(
            sum(body.mass * body.center.velocity_y for body in bodies), rollout_shape
        ),
    )
