from typing import Self, Sequence
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    jaxtyped,
    pytree,
    Array,
    DataType,
    JaxState,
    JaxStateSequence,
    JaxStateBatch,
    JaxControlInputSequence,
    SerialState,
    SerialStateSequence,
    SerialStateBatch,
    SerialControlInputSequence,
)

from jaxtyping import Array as JaxArray, Float

import jax.numpy as jnp
import numpy as np


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialState(SerialState, JaxState):
    """State of a serial chain: the joint positions, then the joint velocities."""

    _array: Float[JaxArray, " D_x"]

    @staticmethod
    def create(
        *,
        positions: Float[Array, " D"] | Float[JaxArray, " D"],
        velocities: Float[Array, " D"] | Float[JaxArray, " D"],
    ) -> "JaxSerialState":
        """Creates a state with one position and velocity per joint."""
        return JaxSerialState(jnp.concatenate([positions, velocities]))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, " D_x"]:
        return self._numpy_array

    def positions(self) -> Float[Array, " D"]:
        return self._numpy_array[: self.coordinate_count]

    def velocities(self) -> Float[Array, " D"]:
        return self._numpy_array[self.coordinate_count :]

    @property
    def coordinate_count(self) -> int:
        return self.dimension // 2

    @property
    def dimension(self) -> int:
        return self.array.shape[0]

    @property
    def array(self) -> Float[JaxArray, " D_x"]:
        return self._array

    @cached_property
    def _numpy_array(self) -> Float[Array, " D_x"]:
        return np.asarray(self.array)


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialStateSequence(SerialStateSequence, JaxStateSequence):
    """States of a serial chain over time, laid out as in a single state."""

    _array: Float[JaxArray, "T D_x"]

    @staticmethod
    def wrap(array: Float[JaxArray, "T D_x"]) -> "JaxSerialStateSequence":
        return JaxSerialStateSequence(array)

    @staticmethod
    def of_states(states: Sequence[JaxSerialState]) -> "JaxSerialStateSequence":
        assert len(states) > 0, "A state sequence needs at least one state."

        return JaxSerialStateSequence(jnp.stack([state.array for state in states]))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_x"]:
        return self._numpy_array

    def step(self, index: int) -> JaxSerialState:
        return JaxSerialState(self.array[index])

    def batched(self) -> "JaxSerialStateBatch":
        return JaxSerialStateBatch.wrap(self.array[..., None])

    def positions(self) -> Float[Array, "T D"]:
        return self._numpy_array[:, : self.coordinate_count]

    def velocities(self) -> Float[Array, "T D"]:
        return self._numpy_array[:, self.coordinate_count :]

    @property
    def coordinate_count(self) -> int:
        return self.dimension // 2

    @property
    def horizon(self) -> int:
        return self.array.shape[0]

    @property
    def dimension(self) -> int:
        return self.array.shape[1]

    @property
    def array(self) -> Float[JaxArray, "T D_x"]:
        return self._array

    @cached_property
    def _numpy_array(self) -> Float[Array, "T D_x"]:
        return np.asarray(self.array)


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialStateBatch(SerialStateBatch, JaxStateBatch):
    """States of a serial chain over time for several rollouts, laid out as in a single
    state."""

    _array: Float[JaxArray, "T D_x M"]

    @staticmethod
    def wrap(array: Float[JaxArray, "T D_x M"]) -> "JaxSerialStateBatch":
        return JaxSerialStateBatch(array)

    @staticmethod
    def of_coordinates(
        *, positions: Float[JaxArray, "T D M"], velocities: Float[JaxArray, "T D M"]
    ) -> "JaxSerialStateBatch":
        return JaxSerialStateBatch(jnp.concatenate([positions, velocities], axis=1))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_x M"]:
        return np.asarray(self.array)

    def rollout(self, index: int) -> JaxSerialStateSequence:
        return JaxSerialStateSequence.wrap(self.array[..., index])

    def positions(self) -> Float[Array, "T D M"]:
        return np.asarray(self.positions_array)

    def velocities(self) -> Float[Array, "T D M"]:
        return np.asarray(self.velocities_array)

    @property
    def coordinate_count(self) -> int:
        return self.dimension // 2

    @property
    def horizon(self) -> int:
        return self.array.shape[0]

    @property
    def dimension(self) -> int:
        return self.array.shape[1]

    @property
    def rollout_count(self) -> int:
        return self.array.shape[2]

    @property
    def array(self) -> Float[JaxArray, "T D_x M"]:
        return self._array

    @property
    def positions_array(self) -> Float[JaxArray, "T D M"]:
        return self.array[:, : self.coordinate_count]

    @property
    def velocities_array(self) -> Float[JaxArray, "T D M"]:
        return self.array[:, self.coordinate_count :]


@jaxtyped
@pytree
@dataclass(frozen=True)
class JaxSerialControlInputSequence(
    SerialControlInputSequence, JaxControlInputSequence
):
    """Inputs of a serial chain over time: one effort per joint."""

    _array: Float[JaxArray, "T D_u"]

    @staticmethod
    def create(
        *, efforts: Float[Array, "T D_u"] | Float[JaxArray, "T D_u"]
    ) -> "JaxSerialControlInputSequence":
        """Creates an input sequence with one effort per joint and time step."""
        return JaxSerialControlInputSequence(jnp.asarray(efforts, dtype=float))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_u"]:
        return np.asarray(self.array)

    def similar(self, *, array: Float[JaxArray, "L D_u"]) -> Self:
        return self.__class__(array)

    def efforts(self) -> Float[Array, "T D_u"]:
        return np.asarray(self.array)

    @property
    def horizon(self) -> int:
        return self.array.shape[0]

    @property
    def dimension(self) -> int:
        return self.array.shape[1]

    @property
    def array(self) -> Float[JaxArray, "T D_u"]:
        return self._array
