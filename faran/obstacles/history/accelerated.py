from typing import Self, Protocol
from dataclasses import dataclass
from functools import cached_property

from faran.types import (
    DataType,
    Array,
    jaxtyped,
    pytree,
    NumPyObstacleStatesForTimeStep,
    JaxObstacleStates,
    JaxObstacleStatesForTimeStep,
)
from faran.obstacles.history.basic import (
    NumPyObstacleIds,
    NumPyObstacleStatesRunningHistory,
)

from jaxtyping import Array as JaxArray, Float, Int, Num

import numpy as np
import jax.numpy as jnp


class JaxObstacleStateCreator[StatesT](Protocol):
    def wrap(self, states: Float[JaxArray, "T D_o K"], /) -> StatesT:
        """Creates obstacle states from an array of the state of each obstacle at each
        time step."""
        ...

    def empty(self, *, horizon: int, obstacle_count: int) -> StatesT:
        """Creates obstacle states for `obstacle_count` obstacles over `horizon` time
        steps, in which every state is missing."""
        ...


@dataclass(frozen=True)
class JaxObstacleStateCreatorAdapter[StatesT]:
    _creator: JaxObstacleStateCreator[StatesT]

    def wrap(self, states: Float[Array, "T D_o K"]) -> StatesT:
        return self._creator.wrap(jnp.asarray(states))

    def empty(self, *, horizon: int, obstacle_count: int) -> StatesT:
        return self._creator.empty(horizon=horizon, obstacle_count=obstacle_count)


@jaxtyped
@pytree
@dataclass(kw_only=True, frozen=True)
class JaxObstacleIds:
    """IDs of obstacles, as integers in a JAX array."""

    _ids: Int[JaxArray, " K"]

    @staticmethod
    def create(*, ids: Num[Array, " K"] | Num[JaxArray, " K"]) -> "JaxObstacleIds":
        return JaxObstacleIds(_ids=jnp.asarray(ids).astype(jnp.int32))

    def __array__(self, dtype: DataType | None = None) -> Int[Array, " K"]:
        return self._numpy_array

    def numpy(self) -> NumPyObstacleIds:
        return NumPyObstacleIds.create(ids=self._numpy_array)

    @property
    def count(self) -> int:
        return self._ids.shape[0]

    @property
    def array(self) -> Int[JaxArray, " K"]:
        return self._ids

    @property
    def _numpy_array(self) -> Int[Array, " K"]:
        return np.asarray(self._ids, dtype=np.intp)


@dataclass(kw_only=True, frozen=True)
class JaxObstacleStatesRunningHistory[
    StatesT: JaxObstacleStates,
    StatesForTimeStepT: JaxObstacleStatesForTimeStep,
]:
    """Running history of observed obstacle states, in JAX arrays. With a fixed
    horizon, the history keeps only the most recent observations. When the observations
    have IDs, the states of each obstacle are aligned by ID across the time steps."""

    # NOTE: The NumPy implementation is used, because NumPy updates the history faster
    # than JAX in most cases.
    history: NumPyObstacleStatesRunningHistory[StatesT, NumPyObstacleStatesForTimeStep]

    @staticmethod
    def empty[
        S: JaxObstacleStates,
        STS: JaxObstacleStatesForTimeStep = JaxObstacleStatesForTimeStep,
    ](
        *,
        creator: JaxObstacleStateCreator[S],
        horizon: int | None = None,
        obstacle_count: int | None = None,
    ) -> "JaxObstacleStatesRunningHistory[S, STS]":
        return JaxObstacleStatesRunningHistory(
            history=NumPyObstacleStatesRunningHistory.empty(
                creator=JaxObstacleStateCreatorAdapter(creator),
                horizon=horizon,
                obstacle_count=obstacle_count,
            )
        )

    @staticmethod
    def single[S: JaxObstacleStates, STS: JaxObstacleStatesForTimeStep](
        observation: STS,
        *,
        creator: JaxObstacleStateCreator[S],
        horizon: int | None = None,
        obstacle_count: int | None = None,
    ) -> "JaxObstacleStatesRunningHistory[S, STS]":
        return JaxObstacleStatesRunningHistory(
            history=NumPyObstacleStatesRunningHistory.single(
                observation=observation.numpy(),
                creator=JaxObstacleStateCreatorAdapter(creator),
                horizon=horizon,
                obstacle_count=obstacle_count,
            )
        )

    def last(self) -> StatesForTimeStepT:
        return self._get.last()

    def get(self) -> StatesT:
        return self._get

    def ids(self) -> JaxObstacleIds:
        return self._ids

    def append(
        self, observation: StatesForTimeStepT, *, ids: JaxObstacleIds | None = None
    ) -> Self:
        return self.__class__(
            history=self.history.append(
                observation=observation.numpy(),
                ids=ids.numpy() if ids is not None else None,
            )
        )

    @property
    def horizon(self) -> int:
        return self.history.horizon

    @property
    def count(self) -> int:
        return self.history.count

    @cached_property
    def _get(self) -> StatesT:
        return self.history.get()

    @cached_property
    def _ids(self) -> JaxObstacleIds:
        return JaxObstacleIds.create(ids=jnp.asarray(self.history.ids().array))
