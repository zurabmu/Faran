from typing import Callable, Protocol, overload
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyStateBatch,
    NumPyControlInputBatch,
    NumPyTransition,
)

from jaxtyping import Float

import numpy as np


class HistoryWithArray(Protocol):
    @property
    def array(self) -> Float[Array, "T D_o K"]:
        """Returns the history as a NumPy array."""
        ...


class EstimationFilter(Protocol):
    @overload
    def __call__(self, array: Float[Array, " K"], /) -> Float[Array, " K"]:
        """Returns the array with NaN for every obstacle whose estimate is invalid."""
        ...

    @overload
    def __call__(self, array: Float[Array, "D_o K"], /) -> Float[Array, "D_o K"]:  # pyright: ignore[reportOverlappingOverload]
        """Returns the array with NaN for every obstacle whose estimate is invalid."""
        ...


def invalid_obstacle_filter_from(
    history: HistoryWithArray, *, check_recent: int
) -> "EstimationFilter":
    assert check_recent > 0, (
        "At least one time step must be checked for invalid estimates"
    )

    invalid = np.any(np.isnan(history.array[-check_recent:]), axis=(0, 1))

    def filter_invalid(array: Array) -> Array:
        return np.where(invalid, np.nan, array)

    return filter_invalid


@dataclass(frozen=True)
class NumPyTimeInvariantTransition[
    StateBatchT: NumPyStateBatch,
    InputBatchT: NumPyControlInputBatch,
](NumPyTransition[StateBatchT, InputBatchT]):
    simulate: Callable[[Float[Array, "D_x M"], InputBatchT], StateBatchT]

    def __call__(
        self, *, inputs: InputBatchT, states: StateBatchT, time_step: int
    ) -> StateBatchT:
        assert_one_time_step(inputs=inputs, states=states)

        return self.simulate(states.array[0], inputs)


def assert_one_time_step(
    *, inputs: NumPyControlInputBatch, states: NumPyStateBatch
) -> None:
    assert inputs.horizon == 1 and states.horizon == 1, (
        f"A transition function simulates one time step. Expected batches with one "
        f"time step, found {inputs.horizon} for the inputs and {states.horizon} "
        f"for the states."
    )
