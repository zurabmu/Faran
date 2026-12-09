from typing import Sequence
from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    PlanarMomentumBatch,
    PlanarMomentumSequence,
)
from faran.models.serial.basic.chain import NumPySerialChain
from faran.models.serial.basic.frames import RolloutValues, Frame
from faran.models.serial.basic.kinematics import moving_bodies

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPyPlanarMomentumBatch(PlanarMomentumBatch):
    """Linear momentum of a serial chain per time step and rollout, in kg m/s, in the
    world frame."""

    _x: Float[Array, "T M"]
    _y: Float[Array, "T M"]

    @staticmethod
    def create(
        *, x: Float[Array, "T M"], y: Float[Array, "T M"]
    ) -> "NumPyPlanarMomentumBatch":
        return NumPyPlanarMomentumBatch(_x=x, _y=y)

    def x(self) -> Float[Array, "T M"]:
        return self._x

    def y(self) -> Float[Array, "T M"]:
        return self._y


@jaxtyped
@dataclass(frozen=True)
class NumPyPlanarMomentumSequence(PlanarMomentumSequence):
    """Linear momentum of a serial chain per time step, in kg m/s, in the world
    frame."""

    _x: Float[Array, " T"]
    _y: Float[Array, " T"]

    @staticmethod
    def create(
        *, x: Float[Array, " T"], y: Float[Array, " T"]
    ) -> "NumPyPlanarMomentumSequence":
        return NumPyPlanarMomentumSequence(_x=x, _y=y)

    def x(self) -> Float[Array, " T"]:
        return self._x

    def y(self) -> Float[Array, " T"]:
        return self._y


def momentum_sequence_from(
    momentum: NumPyPlanarMomentumBatch,
) -> NumPyPlanarMomentumSequence:
    return NumPyPlanarMomentumSequence.create(
        x=momentum.x()[:, 0], y=momentum.y()[:, 0]
    )


def momentum_of(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[RolloutValues],
    velocities: Sequence[RolloutValues],
) -> NumPyPlanarMomentumBatch:
    bodies = moving_bodies(
        chain=chain, mount=mount, positions=positions, velocities=velocities
    )
    rollout_shape = np.shape(positions[0])

    return NumPyPlanarMomentumBatch.create(
        x=np.broadcast_to(
            sum(body.mass * body.center.velocity_x for body in bodies), rollout_shape
        ),
        y=np.broadcast_to(
            sum(body.mass * body.center.velocity_y for body in bodies), rollout_shape
        ),
    )
