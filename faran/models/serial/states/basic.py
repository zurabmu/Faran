from typing import Self, Sequence
from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    DataType,
    NumPyState,
    NumPyStateSequence,
    NumPyStateBatch,
    NumPyControlInputSequence,
    SerialState,
    SerialStateSequence,
    SerialStateBatch,
    SerialControlInputSequence,
)
from faran.models.serial.chain.common import assert_same_shapes

from jaxtyping import Float

import numpy as np


@jaxtyped
@dataclass(frozen=True)
class NumPySerialState(SerialState, NumPyState):
    """State of a serial chain: the joint positions, then the joint velocities."""

    _array: Float[Array, " D_x"]

    @staticmethod
    def create(
        *,
        positions: Sequence[float] | Float[Array, " D"],
        velocities: Sequence[float] | Float[Array, " D"],
    ) -> "NumPySerialState":
        """Creates a state with one position and velocity per joint."""
        positions = np.asarray(positions, dtype=float)
        velocities = np.asarray(velocities, dtype=float)
        assert_same_shapes(first=positions, second=velocities, name="joint values")

        return NumPySerialState(np.concatenate([positions, velocities]))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, " D_x"]:
        return self.array

    def positions(self) -> Float[Array, " D"]:
        return self.array[: self.coordinate_count]

    def velocities(self) -> Float[Array, " D"]:
        return self.array[self.coordinate_count :]

    @property
    def coordinate_count(self) -> int:
        return self.dimension // 2

    @property
    def dimension(self) -> int:
        return self.array.shape[0]

    @property
    def array(self) -> Float[Array, " D_x"]:
        return self._array


@jaxtyped
@dataclass(frozen=True)
class NumPySerialStateSequence(SerialStateSequence, NumPyStateSequence):
    """States of a serial chain over time, laid out as in a single state."""

    _array: Float[Array, "T D_x"]

    @staticmethod
    def of_states(states: Sequence[NumPySerialState]) -> "NumPySerialStateSequence":
        assert len(states) > 0, "A state sequence needs at least one state."

        return NumPySerialStateSequence(np.stack([state.array for state in states]))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_x"]:
        return self.array

    def batched(self) -> "NumPySerialStateBatch":
        return NumPySerialStateBatch(self.array[..., None])

    def positions(self) -> Float[Array, "T D"]:
        return self.array[:, : self.coordinate_count]

    def velocities(self) -> Float[Array, "T D"]:
        return self.array[:, self.coordinate_count :]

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
    def array(self) -> Float[Array, "T D_x"]:
        return self._array


@jaxtyped
@dataclass(frozen=True)
class NumPySerialStateBatch(SerialStateBatch, NumPyStateBatch):
    """States of a serial chain over time for several rollouts, laid out as in a single
    state."""

    _array: Float[Array, "T D_x M"]

    @staticmethod
    def of_coordinates(
        *, positions: Float[Array, "T D M"], velocities: Float[Array, "T D M"]
    ) -> "NumPySerialStateBatch":
        return NumPySerialStateBatch(np.concatenate([positions, velocities], axis=1))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_x M"]:
        return self.array

    def rollout(self, index: int) -> NumPySerialStateSequence:
        return NumPySerialStateSequence(self.array[..., index])

    def positions(self) -> Float[Array, "T D M"]:
        return self.array[:, : self.coordinate_count]

    def velocities(self) -> Float[Array, "T D M"]:
        return self.array[:, self.coordinate_count :]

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
    def array(self) -> Float[Array, "T D_x M"]:
        return self._array


@jaxtyped
@dataclass(frozen=True)
class NumPySerialControlInputSequence(
    SerialControlInputSequence, NumPyControlInputSequence
):
    """Inputs of a serial chain over time: one effort per joint."""

    _array: Float[Array, "T D_u"]

    @staticmethod
    def create(*, efforts: Float[Array, "T D_u"]) -> "NumPySerialControlInputSequence":
        """Creates an input sequence with one effort per joint and time step."""
        return NumPySerialControlInputSequence(np.asarray(efforts, dtype=float))

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_u"]:
        return self.array

    def similar(self, *, array: Float[Array, "L D_u"]) -> Self:
        return self.__class__(array)

    def efforts(self) -> Float[Array, "T D_u"]:
        return self.array

    @property
    def horizon(self) -> int:
        return self.array.shape[0]

    @property
    def dimension(self) -> int:
        return self.array.shape[1]

    @property
    def array(self) -> Float[Array, "T D_u"]:
        return self._array
