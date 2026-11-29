from typing import Protocol
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    Array,
    DataType,
    SerialTipWrenchProvider,
    SerialStoredTipWrench,
    SerialWrenchSequence,
)
from faran.models.serial.chain.common import assert_covers_horizon
from faran.models.serial.dynamics.common import Wrench

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPySerialWrenchSequence(SerialWrenchSequence):
    """Planar wrench per time step."""

    _force_x: Float[Array, " T"]
    _force_y: Float[Array, " T"]
    _moment: Float[Array, " T"]

    @staticmethod
    def create(
        *,
        force_x: Float[Array, " T"],
        force_y: Float[Array, " T"],
        moment: Float[Array, " T"],
    ) -> "NumPySerialWrenchSequence":
        """Creates a wrench sequence from forces in N and counterclockwise moments in
        N m."""
        return NumPySerialWrenchSequence(
            _force_x=np.asarray(force_x, dtype=float),
            _force_y=np.asarray(force_y, dtype=float),
            _moment=np.asarray(moment, dtype=float),
        )

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        return self.array

    def force_x(self) -> Float[Array, " T"]:
        return self._force_x

    def force_y(self) -> Float[Array, " T"]:
        return self._force_y

    def moment(self) -> Float[Array, " T"]:
        return self._moment

    @property
    def horizon(self) -> int:
        return self._force_x.shape[0]

    @cached_property
    def array(self) -> Float[Array, "T 3"]:
        return np.stack([self._force_x, self._force_y, self._moment], axis=1)


@dataclass
class NumPySerialStoredTipWrench(SerialStoredTipWrench[NumPySerialWrenchSequence]):
    """Provides the wrench sequence stored last."""

    sequence: NumPySerialWrenchSequence

    @staticmethod
    def create(sequence: NumPySerialWrenchSequence) -> "NumPySerialStoredTipWrench":
        return NumPySerialStoredTipWrench(sequence)

    def __call__(self) -> NumPySerialWrenchSequence:
        return self.sequence

    def replace(self, sequence: NumPySerialWrenchSequence) -> None:
        self.sequence = sequence


class NumPySerialTipWrench(Protocol):
    point: tuple[float, float]
    """Where the wrench acts, as a position [x, y] relative to the last link, in
    meters."""

    def sequence(self, *, horizon: int) -> Wrench:
        """Returns the wrench applied to the last link at the point, with arrays of
        shape (T,)."""
        ...


class NumPySerialNoTipWrench(NumPySerialTipWrench):
    """No wrench on the last link."""

    point = (0.0, 0.0)

    def sequence(self, *, horizon: int) -> Wrench:
        zeros = np.zeros(horizon)

        return Wrench(force_x=zeros, force_y=zeros, moment=zeros)


@dataclass(frozen=True)
class NumPySerialProvidedTipWrench(NumPySerialTipWrench):
    """A wrench on the last link, as its provider gives it."""

    provider: SerialTipWrenchProvider[NumPySerialWrenchSequence]
    point: tuple[float, float]

    @staticmethod
    def create(
        provider: SerialTipWrenchProvider[NumPySerialWrenchSequence],
        *,
        point: tuple[float, float],
    ) -> "NumPySerialProvidedTipWrench":
        """Creates a wrench that acts on the last link.

        Args:
            provider: Provides the wrench over at least the simulated horizon, with the
                moment about the point.
            point: Where the wrench acts, as a position [x, y] relative to the last
                link, in meters.
        """
        return NumPySerialProvidedTipWrench(provider, point)

    def sequence(self, *, horizon: int) -> Wrench:
        wrenches = self.provider()

        assert_covers_horizon(
            name="tip wrench", length=wrenches.horizon, horizon=horizon
        )

        return Wrench(
            force_x=wrenches.force_x()[:horizon],
            force_y=wrenches.force_y()[:horizon],
            moment=wrenches.moment()[:horizon],
        )
