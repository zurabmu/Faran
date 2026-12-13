from typing import Protocol
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    PlanarPoint,
    jaxtyped,
    pytree,
    Array,
    DataType,
    SerialTipWrenchProvider,
    SerialExternalTipWrench,
    SerialWrenchSequence,
)
from faran.models.serial.accelerated.spatial import Wrench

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

    @staticmethod
    def constant(
        *,
        horizon: int,
        force_x: float = 0.0,
        force_y: float = 0.0,
        moment: float = 0.0,
    ) -> "JaxSerialWrenchSequence":
        """Creates a wrench sequence whose force in N and counterclockwise moment in N m
        are the same at every time step."""
        return JaxSerialWrenchSequence.create(
            force_x=jnp.full(horizon, force_x),
            force_y=jnp.full(horizon, force_y),
            moment=jnp.full(horizon, moment),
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
class JaxSerialExternalTipWrench(SerialExternalTipWrench[JaxSerialWrenchSequence]):
    """Provides the wrench sequence that was set last, by `create` or `replace`.

    Inside a compiled planner step, the provider returns the sequence that was set
    before the step.
    """

    sequence: pytree.Variable[JaxSerialWrenchSequence]

    @staticmethod
    def create(sequence: JaxSerialWrenchSequence) -> "JaxSerialExternalTipWrench":
        return JaxSerialExternalTipWrench(pytree.variable(sequence))

    def __call__(self) -> JaxSerialWrenchSequence:
        return self.sequence.get()

    def replace(self, sequence: JaxSerialWrenchSequence) -> None:
        self.sequence.set(sequence)


class JaxSerialTipWrench(Protocol):
    """A wrench on the last link that acts at a point in the frame of the last link."""

    point: PlanarPoint

    def sequence(self, *, horizon: int) -> Wrench:
        """Returns the wrench applied to the last link at the point, with arrays of
        shape (T,)."""
        ...


class JaxSerialNoTipWrench(JaxSerialTipWrench):
    """Applies no wrench to the last link."""

    point = PlanarPoint.origin()

    def sequence(self, *, horizon: int) -> Wrench:
        zeros = jnp.zeros(horizon)

        return Wrench(force_x=zeros, force_y=zeros, moment=zeros)


@dataclass(frozen=True)
class JaxSerialProvidedTipWrench(JaxSerialTipWrench):
    """A wrench on the last link, given by a wrench provider."""

    wrench: SerialTipWrenchProvider[JaxSerialWrenchSequence]
    point: PlanarPoint

    @staticmethod
    def create(
        *,
        wrench: SerialTipWrenchProvider[JaxSerialWrenchSequence],
        point: PlanarPoint,
    ) -> "JaxSerialProvidedTipWrench":
        """Creates a wrench that acts on the last link.

        Args:
            wrench: Provides the wrench over at least the simulated horizon, with the
                moment about the point.
            point: The point where the wrench acts, in the frame of the last link.
        """
        return JaxSerialProvidedTipWrench(wrench=wrench, point=point)

    def sequence(self, *, horizon: int) -> Wrench:
        wrenches = self.wrench()

        assert wrenches.horizon >= horizon, (
            f"The tip wrench must cover the simulated horizon. Expected at least "
            f"{horizon} time steps, found {wrenches.horizon}."
        )

        return Wrench(
            force_x=wrenches.force_x_array[:horizon],
            force_y=wrenches.force_y_array[:horizon],
            moment=wrenches.moment_array[:horizon],
        )
