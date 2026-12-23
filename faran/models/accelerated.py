from typing import Callable, Protocol, runtime_checkable
from dataclasses import dataclass
from functools import reduce

from faran.types import (
    jaxtyped,
    JaxStateBatch,
    JaxControlInputBatch,
    JaxTransition,
)

from jaxtyping import Array as JaxArray, Float, Int

import jax.numpy as jnp


@runtime_checkable
class HistoryWithArray(Protocol):
    @property
    def array(self) -> Float[JaxArray, "T D_o K"]:
        """Returns the history as a JAX array."""
        ...


@runtime_checkable
class EstimationFilter(Protocol):
    def __call__(self, array: Float[JaxArray, " K"], /) -> Float[JaxArray, " K"]:
        """Returns the array with NaN for every obstacle whose estimate is invalid."""
        ...


@jaxtyped
def invalid_obstacle_filter_from(
    *history: Float[JaxArray, "T K"] | Float[JaxArray, "T D_o K"], check_recent: int
) -> "EstimationFilter":
    assert check_recent > 0, (
        "At least one time step must be checked for invalid estimates"
    )

    def invalid_mask(array: JaxArray) -> Float[JaxArray, " K"]:
        recent = array[-check_recent:]

        axes = tuple(range(recent.ndim - 1))
        return jnp.any(jnp.isnan(recent), axis=axes)

    invalid = reduce(jnp.logical_or, map(invalid_mask, history))

    def filter_invalid(array: Float[JaxArray, " K"]) -> Float[JaxArray, " K"]:
        return jnp.where(invalid, jnp.nan, array)

    return filter_invalid


@dataclass(frozen=True)
class JaxTimeInvariantTransition[
    StateBatchT: JaxStateBatch,
    InputBatchT: JaxControlInputBatch,
](JaxTransition[StateBatchT, InputBatchT]):
    simulate: Callable[[Float[JaxArray, "D_x M"], InputBatchT], StateBatchT]

    def __call__(
        self,
        *,
        inputs: InputBatchT,
        states: StateBatchT,
        time_step: Int[JaxArray, ""],
    ) -> StateBatchT:
        assert_one_time_step(inputs=inputs, states=states)

        return self.simulate(states.array[0], inputs)


def assert_one_time_step(
    *, inputs: JaxControlInputBatch, states: JaxStateBatch
) -> None:
    assert inputs.horizon == 1 and states.horizon == 1, (
        f"A transition function simulates one time step. Expected batches with one "
        f"time step, found {inputs.horizon} for the inputs and {states.horizon} "
        f"for the states."
    )
