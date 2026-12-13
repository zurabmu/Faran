from typing import Protocol
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    PlanarPoint,
    jaxtyped,
    Array,
    DataType,
    SerialTipWrenchProvider,
    SerialExternalTipWrench,
    SerialWrenchSequence,
)
from faran.models.serial.basic.spatial import Wrench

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
            _force_x=force_x,
            _force_y=force_y,
            _moment=moment,
        )

    @staticmethod
    def constant(
        *,
        horizon: int,
        force_x: float = 0.0,
        force_y: float = 0.0,
        moment: float = 0.0,
    ) -> "NumPySerialWrenchSequence":
        """Creates a wrench sequence whose force in N and counterclockwise moment in N m
        are the same at every time step."""
        return NumPySerialWrenchSequence.create(
            force_x=np.full(horizon, force_x),
            force_y=np.full(horizon, force_y),
            moment=np.full(horizon, moment),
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
class NumPySerialExternalTipWrench(SerialExternalTipWrench[NumPySerialWrenchSequence]):
    """Provides the wrench sequence that was set last, by `create` or `replace`."""

    sequence: NumPySerialWrenchSequence

    @staticmethod
    def create(sequence: NumPySerialWrenchSequence) -> "NumPySerialExternalTipWrench":
        return NumPySerialExternalTipWrench(sequence)

    def __call__(self) -> NumPySerialWrenchSequence:
        return self.sequence

    def replace(self, sequence: NumPySerialWrenchSequence) -> None:
        self.sequence = sequence


class NumPySerialTipWrench(Protocol):
    """A wrench on the last link that acts at a point in the frame of the last link."""

    point: PlanarPoint

    def sequence(self, *, horizon: int) -> Wrench:
        """Returns the wrench applied to the last link at the point, with arrays of
        shape (T,)."""
        ...


class NumPySerialNoTipWrench(NumPySerialTipWrench):
    """Applies no wrench to the last link."""

    point = PlanarPoint.origin()

    def sequence(self, *, horizon: int) -> Wrench:
        zeros = np.zeros(horizon)

        return Wrench(force_x=zeros, force_y=zeros, moment=zeros)


@dataclass(frozen=True)
class NumPySerialProvidedTipWrench(NumPySerialTipWrench):
    """A wrench on the last link, given by a wrench provider."""

    wrench: SerialTipWrenchProvider[NumPySerialWrenchSequence]
    point: PlanarPoint

    @staticmethod
    def create(
        *,
        wrench: SerialTipWrenchProvider[NumPySerialWrenchSequence],
        point: PlanarPoint,
    ) -> "NumPySerialProvidedTipWrench":
        """Creates a wrench that acts on the last link.

        Args:
            wrench: Provides the wrench over at least the simulated horizon, with the
                moment about the point.
            point: The point where the wrench acts, in the frame of the last link.
        """
        return NumPySerialProvidedTipWrench(wrench=wrench, point=point)

    def sequence(self, *, horizon: int) -> Wrench:
        wrenches = self.wrench()

        assert wrenches.horizon >= horizon, (
            f"The tip wrench must cover the simulated horizon. Expected at least "
            f"{horizon} time steps, found {wrenches.horizon}."
        )

        return Wrench(
            force_x=wrenches.force_x()[:horizon],
            force_y=wrenches.force_y()[:horizon],
            moment=wrenches.moment()[:horizon],
        )
