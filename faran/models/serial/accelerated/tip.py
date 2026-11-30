from typing import Protocol
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    pytree,
    Array,
    DataType,
    SerialTipWrenchProvider,
    SerialStoredTipWrench,
    SerialWrenchSequence,
)
from faran.models.serial.accelerated.spatial import Wrench
from faran.models.serial.common import SerialPoint

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialWrenchSequence(SerialWrenchSequence):
    """Planar wrench per time step."""

    force_x_array: Float[JaxArray, " T"]
    force_y_array: Float[JaxArray, " T"]
    moment_array: Float[JaxArray, " T"]

    @staticmethod
    def create(
        *,
        force_x: Float[Array, " T"] | Float[JaxArray, " T"],
        force_y: Float[Array, " T"] | Float[JaxArray, " T"],
        moment: Float[Array, " T"] | Float[JaxArray, " T"],
    ) -> "JaxSerialWrenchSequence":
        """Creates a wrench sequence from forces in N and counterclockwise moments in
        N m."""
        return JaxSerialWrenchSequence(
            force_x_array=jnp.asarray(force_x, dtype=float),
            force_y_array=jnp.asarray(force_y, dtype=float),
            moment_array=jnp.asarray(moment, dtype=float),
        )

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        return self._numpy_array

    def force_x(self) -> Float[Array, " T"]:
        return np.asarray(self.force_x_array)

    def force_y(self) -> Float[Array, " T"]:
        return np.asarray(self.force_y_array)

    def moment(self) -> Float[Array, " T"]:
        return np.asarray(self.moment_array)

    @property
    def horizon(self) -> int:
        return self.force_x_array.shape[0]

    @property
    def array(self) -> Float[JaxArray, "T 3"]:
        return jnp.stack(
            [self.force_x_array, self.force_y_array, self.moment_array], axis=1
        )

    @cached_property
    def _numpy_array(self) -> Float[Array, "T 3"]:
        return np.asarray(self.array)


@dataclass(frozen=True)
class JaxSerialStoredTipWrench(SerialStoredTipWrench[JaxSerialWrenchSequence]):
    """Provides the wrench sequence stored last. Inside compiled planner steps, it
    provides the sequence stored before the step."""

    sequence: pytree.Variable[JaxSerialWrenchSequence]

    @staticmethod
    def create(sequence: JaxSerialWrenchSequence) -> "JaxSerialStoredTipWrench":
        return JaxSerialStoredTipWrench(pytree.variable(sequence))

    def __call__(self) -> JaxSerialWrenchSequence:
        return self.sequence.get()

    def replace(self, sequence: JaxSerialWrenchSequence) -> None:
        self.sequence.set(sequence)


class JaxSerialTipWrench(Protocol):
    """A wrench on the last link.

    Attributes:
        point: Where the wrench acts, relative to the last link's frame.
    """

    point: SerialPoint

    def sequence(self, *, horizon: int) -> Wrench:
        """Returns the wrench applied to the last link at the point, with arrays of
        shape (T,)."""
        ...


class JaxSerialNoTipWrench(JaxSerialTipWrench):
    """No wrench on the last link."""

    point = SerialPoint()

    def sequence(self, *, horizon: int) -> Wrench:
        zeros = jnp.zeros(horizon)

        return Wrench(force_x=zeros, force_y=zeros, moment=zeros)


@dataclass(frozen=True)
class JaxSerialProvidedTipWrench(JaxSerialTipWrench):
    """A wrench on the last link, as a wrench provider gives it."""

    provider: SerialTipWrenchProvider[JaxSerialWrenchSequence]
    point: SerialPoint

    @staticmethod
    def create(
        provider: SerialTipWrenchProvider[JaxSerialWrenchSequence],
        *,
        point: SerialPoint,
    ) -> "JaxSerialProvidedTipWrench":
        """Creates a wrench that acts on the last link.

        Args:
            provider: Provides the wrench over at least the simulated horizon, with the
                moment about the point.
            point: Where the wrench acts, relative to the last link's frame.
        """
        return JaxSerialProvidedTipWrench(provider, point)

    def sequence(self, *, horizon: int) -> Wrench:
        wrenches = self.provider()

        assert wrenches.horizon >= horizon, (
            f"The tip wrench must cover the simulated horizon. Expected at least "
            f"{horizon} time steps, found {wrenches.horizon}."
        )

        return Wrench(
            force_x=wrenches.force_x_array[:horizon],
            force_y=wrenches.force_y_array[:horizon],
            moment=wrenches.moment_array[:horizon],
        )
