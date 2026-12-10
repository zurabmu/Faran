from typing import Protocol, Sequence, Self, NamedTuple
from dataclasses import dataclass
from functools import cached_property

from faran.types import Array, jaxtyped, DataType, NumPyObstacleStatesForTimeStep

from jaxtyping import Float, Int, Num

import numpy as np


class NumPyObstacleStateCreator[StatesT](Protocol):
    def wrap(self, states: Float[Array, "T D_o K"], /) -> StatesT:
        """Creates obstacle states from an array of the state of each obstacle at each
        time step."""
        ...

    def empty(self, *, horizon: int, obstacle_count: int) -> StatesT:
        """Creates obstacle states for `obstacle_count` obstacles over `horizon` time
        steps, in which every state is missing."""
        ...


class HistoryEntry[StatesForTimeStepT](Protocol):
    @property
    def states(self) -> StatesForTimeStepT:
        """Obstacle states of the time step of the entry."""
        ...

    @property
    def ids(self) -> "NumPyObstacleIds | None":
        """IDs of the obstacles in the states of the entry, or `None` when the entry
        has no IDs."""
        ...


@jaxtyped
@dataclass(frozen=True)
class NumPyObstacleIds:
    """IDs of obstacles, as integers in a NumPy array."""

    _array: Int[Array, " K"]

    @staticmethod
    def empty() -> "NumPyObstacleIds":
        return NumPyObstacleIds(np.array([], dtype=np.intp))

    @staticmethod
    def create(*, ids: Num[Array, " K"]) -> "NumPyObstacleIds":
        return NumPyObstacleIds(ids.astype(np.intp))

    def __array__(self, dtype: DataType | None = None) -> Int[Array, " K"]:
        return self.array

    @property
    def count(self) -> int:
        return self.array.shape[0]

    @property
    def array(self) -> Int[Array, " K"]:
        return self._array


@dataclass(kw_only=True, frozen=True)
class NumPyObstacleStatesRunningHistory[
    StatesT,
    StatesForTimeStepT: NumPyObstacleStatesForTimeStep,
]:
    """Running history of observed obstacle states, in NumPy arrays. With a fixed
    horizon, the history keeps only the most recent observations. When the observations
    have IDs, the states of each obstacle are aligned by ID across the time steps."""

    class Entry[STS: NumPyObstacleStatesForTimeStep](NamedTuple):
        states: STS
        ids: NumPyObstacleIds | None

    class MergedIds(NamedTuple):
        all: NumPyObstacleIds
        recent: NumPyObstacleIds

    history: list[Entry[StatesForTimeStepT]]
    creator: NumPyObstacleStateCreator[StatesT]
    fixed_horizon: int | None
    fixed_obstacle_count: int | None

    @staticmethod
    def empty[S, STS: NumPyObstacleStatesForTimeStep = NumPyObstacleStatesForTimeStep](
        *,
        creator: NumPyObstacleStateCreator[S],
        horizon: int | None = None,
        obstacle_count: int | None = None,
    ) -> "NumPyObstacleStatesRunningHistory[S, STS]":
        return NumPyObstacleStatesRunningHistory(
            history=[],
            creator=creator,
            fixed_horizon=horizon,
            fixed_obstacle_count=obstacle_count,
        )

    @staticmethod
    def single[S, STS: NumPyObstacleStatesForTimeStep](
        observation: STS,
        *,
        creator: NumPyObstacleStateCreator[S],
        horizon: int | None = None,
        obstacle_count: int | None = None,
    ) -> "NumPyObstacleStatesRunningHistory[S, STS]":
        return NumPyObstacleStatesRunningHistory(
            history=[NumPyObstacleStatesRunningHistory.Entry(observation, None)],
            creator=creator,
            fixed_horizon=horizon,
            fixed_obstacle_count=obstacle_count,
        )

    def last(self) -> StatesForTimeStepT:
        assert self.horizon > 0, "Cannot get last state from empty history."

        return self.history[-1].states

    def get(self) -> StatesT:
        return (
            self._combined_history
            if self.horizon > 0
            else self.creator.empty(
                horizon=self.fixed_horizon or 0,
                obstacle_count=self.fixed_obstacle_count or 0,
            )
        )

    def ids(self) -> NumPyObstacleIds:
        return (
            ids.recent
            if (ids := self._merged_ids) is not None
            else NumPyObstacleIds.create(ids=np.array([]))
        )

    def append(
        self, observation: StatesForTimeStepT, *, ids: NumPyObstacleIds | None = None
    ) -> Self:
        assert ids is None or ids.count == observation.count, (
            f"The number of IDs ({ids.count}) does not match "
            f"the number of obstacles in the observation ({observation.count})."
        )

        assert (
            self.fixed_obstacle_count is None
            or observation.count <= self.fixed_obstacle_count
        ), (
            f"Cannot append observation with {observation.count} obstacles to history. "
            f"The obstacle count is fixed to {self.fixed_obstacle_count}."
        )

        entries = self.history + [self.Entry(observation, ids)]

        return self.__class__(
            history=entries[-self.fixed_horizon :]
            if self.fixed_horizon is not None
            else entries,
            creator=self.creator,
            fixed_horizon=self.fixed_horizon,
            fixed_obstacle_count=self.fixed_obstacle_count,
        )

    @property
    def horizon(self) -> int:
        return len(self.history)

    @property
    def count(self) -> int:
        return self._count

    @cached_property
    def _count(self) -> int:
        if self.fixed_obstacle_count is not None:
            return self.fixed_obstacle_count

        return ids.all.count if (ids := self._merged_ids) is not None else 0

    @cached_property
    def _full_horizon(self) -> int:
        if self.fixed_horizon is not None:
            return self.fixed_horizon

        return len(self.history)

    @cached_property
    def _combined_history(self) -> StatesT:
        return self.creator.wrap(
            np.stack([entry.states.array for entry in self.history], axis=0)
            if (ids := self._merged_ids) is None
            else combine_history(
                recent_ids=ids.recent,
                history=self.history,
                horizon=self._full_horizon,
                obstacle_count=self.count,
            )
        )

    @cached_property
    def _merged_ids(self) -> "NumPyObstacleStatesRunningHistory.MergedIds | None":
        if all(entry.ids is None for entry in self.history):
            return None

        # NOTE: A dict is used here to maintain insertion order while ensuring uniqueness.
        seen_ids: dict[int, None] = {}

        # NOTE: The entries are iterated in reverse, so that the most recent IDs come first.
        for entry in reversed(self.history):
            assert entry.ids is not None, (
                f"Missing IDs in history entry {entry} while others have IDs."
            )

            for obstacle_id in entry.ids.array:
                # NOTE: An ID that is already present is not added again, so that the
                # position of the most recent occurrence of the ID is kept.
                if (typed_id := int(obstacle_id)) not in seen_ids:
                    seen_ids[typed_id] = None

        all_ids = list(seen_ids.keys())
        recent_ids = (
            all_ids[: self.fixed_obstacle_count]
            if self.fixed_obstacle_count is not None
            else all_ids
        )

        return self.MergedIds(
            all=NumPyObstacleIds.create(ids=np.sort(np.array(all_ids, dtype=np.intp))),
            recent=NumPyObstacleIds.create(
                ids=np.sort(np.array(recent_ids, dtype=np.intp))
            ),
        )


def combine_history(
    *,
    recent_ids: NumPyObstacleIds,
    history: Sequence[HistoryEntry[NumPyObstacleStatesForTimeStep]],
    horizon: int,
    obstacle_count: int,
) -> Float[Array, "H D_o K"]:
    recent_id_count = recent_ids.count
    time_padding = horizon - len(history)
    dimension = history[0].states.dimension
    output = np.full((horizon, dimension, obstacle_count), np.nan)

    for t, entry in enumerate(history):
        assert entry.ids is not None, (
            f"Missing IDs in history entry {entry} while others have IDs."
        )

        positions = np.clip(
            np.searchsorted(recent_ids.array, entry.ids.array), 0, recent_id_count - 1
        )

        valid_mask = (positions < recent_id_count) & (
            recent_ids.array[positions] == entry.ids.array
        )

        valid_positions = positions[valid_mask]
        output[time_padding + t, :, valid_positions] = entry.states.array[
            :, valid_mask
        ].T

    return output
