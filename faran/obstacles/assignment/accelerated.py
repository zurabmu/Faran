from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    Array,
    DataType,
    ObstacleIdAssignment,
    ObstacleStatesForTimeStep,
    ObstacleStatesHistory,
    JaxObstaclePositionsForTimeStep,
    JaxObstaclePositions,
    JaxObstaclePositionExtractor,
    JaxObstacleOrientationsForTimeStep,
    JaxObstacleOrientations,
    JaxObstacleOrientationExtractor,
    NumPyObstaclePositionsForTimeStep,
    NumPyObstaclePositions,
    NumPyObstaclePositionExtractor,
    NumPyObstacleOrientationsForTimeStep,
    NumPyObstacleOrientations,
    NumPyObstacleOrientationExtractor,
)
from faran.obstacles.history import JaxObstacleIds, NumPyObstacleIds
from faran.obstacles.assignment.basic import NumPyHungarianObstacleIdAssignment

from jaxtyping import Float

import numpy as np
import jax.numpy as jnp


type JaxPositionsExtractor[StatesT, HistoryT] = JaxObstaclePositionExtractor[
    StatesT, HistoryT, JaxObstaclePositionsForTimeStep, JaxObstaclePositions
]

type JaxOrientationsExtractor[StatesT, HistoryT] = JaxObstacleOrientationExtractor[
    StatesT,
    HistoryT,
    JaxObstacleOrientationsForTimeStep,
    JaxObstacleOrientations,
]


@jaxtyped
@dataclass(frozen=True)
class NumPyAdaptedObstaclePositionsForTimeStep(NumPyObstaclePositionsForTimeStep):
    _array: Float[Array, "D_p K"]

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "D_p K"]:
        return self.array

    @property
    def dimension(self) -> int:
        return self.array.shape[0]

    @property
    def count(self) -> int:
        return self.array.shape[1]

    @property
    def array(self) -> Float[Array, "D_p K"]:
        return self._array


@jaxtyped
@dataclass(frozen=True)
class NumPyAdaptedObstaclePositions(NumPyObstaclePositions):
    _array: Float[Array, "T D_p K"]

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_p K"]:
        return self.array

    @property
    def horizon(self) -> int:
        return self.array.shape[0]

    @property
    def dimension(self) -> int:
        return self.array.shape[1]

    @property
    def count(self) -> int:
        return self.array.shape[2]

    @property
    def array(self) -> Float[Array, "T D_p K"]:
        return self._array


@jaxtyped
@dataclass(frozen=True)
class NumPyAdaptedObstacleOrientationsForTimeStep(NumPyObstacleOrientationsForTimeStep):
    _array: Float[Array, "D_o K"]

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "D_o K"]:
        return self.array

    @property
    def dimension(self) -> int:
        return self.array.shape[0]

    @property
    def count(self) -> int:
        return self.array.shape[1]

    @property
    def array(self) -> Float[Array, "D_o K"]:
        return self._array


@jaxtyped
@dataclass(frozen=True)
class NumPyAdaptedObstacleOrientations(NumPyObstacleOrientations):
    _array: Float[Array, "T D_o K"]

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_o K"]:
        return self.array

    @property
    def horizon(self) -> int:
        return self.array.shape[0]

    @property
    def dimension(self) -> int:
        return self.array.shape[1]

    @property
    def count(self) -> int:
        return self.array.shape[2]

    @property
    def array(self) -> Float[Array, "T D_o K"]:
        return self._array


@dataclass(kw_only=True)
class PositionExtractorAdapter[StatesT, HistoryT](
    NumPyObstaclePositionExtractor[
        StatesT, HistoryT, NumPyObstaclePositionsForTimeStep, NumPyObstaclePositions
    ]
):
    inner: JaxObstaclePositionExtractor[
        StatesT, HistoryT, JaxObstaclePositionsForTimeStep, JaxObstaclePositions
    ]

    @staticmethod
    def adapt(
        extractor: JaxPositionsExtractor[StatesT, HistoryT],
    ) -> "PositionExtractorAdapter[StatesT, HistoryT]":
        return PositionExtractorAdapter(inner=extractor)

    def of_states_for_time_step(
        self, states: StatesT, /
    ) -> NumPyObstaclePositionsForTimeStep:
        return NumPyAdaptedObstaclePositionsForTimeStep(
            np.asarray(self.inner.of_states_for_time_step(states))
        )

    def of_states(self, states: HistoryT, /) -> NumPyObstaclePositions:
        return NumPyAdaptedObstaclePositions(np.asarray(self.inner.of_states(states)))


@dataclass(kw_only=True)
class OrientationExtractorAdapter[StatesT, HistoryT](
    NumPyObstacleOrientationExtractor[
        StatesT,
        HistoryT,
        NumPyObstacleOrientationsForTimeStep,
        NumPyObstacleOrientations,
    ]
):
    inner: JaxObstacleOrientationExtractor[
        StatesT,
        HistoryT,
        JaxObstacleOrientationsForTimeStep,
        JaxObstacleOrientations,
    ]

    @staticmethod
    def adapt(
        extractor: JaxOrientationsExtractor[StatesT, HistoryT],
    ) -> "OrientationExtractorAdapter[StatesT, HistoryT]":
        return OrientationExtractorAdapter(inner=extractor)

    def of_states_for_time_step(
        self, states: StatesT, /
    ) -> NumPyObstacleOrientationsForTimeStep:
        return NumPyAdaptedObstacleOrientationsForTimeStep(
            np.asarray(self.inner.of_states_for_time_step(states))
        )

    def of_states(self, states: HistoryT, /) -> NumPyObstacleOrientations:
        return NumPyAdaptedObstacleOrientations(
            np.asarray(self.inner.of_states(states))
        )


@dataclass(frozen=True)
class JaxHungarianObstacleIdAssignment[
    StatesT: ObstacleStatesForTimeStep,
    HistoryT: ObstacleStatesHistory,
](ObstacleIdAssignment[StatesT, JaxObstacleIds, HistoryT]):
    """The Hungarian ID assignment matches the observed obstacles to the obstacles of
    the history with the Hungarian algorithm. Each observed obstacle gets the ID of the
    matched obstacle, or a new ID when no obstacle matches."""

    # NOTE: The NumPy implementation is used, because the Hungarian algorithm is
    # computed with SciPy.
    inner: NumPyHungarianObstacleIdAssignment[StatesT, HistoryT]

    @staticmethod
    def create[S: ObstacleStatesForTimeStep, H: ObstacleStatesHistory](
        *,
        position_extractor: JaxPositionsExtractor[S, H],
        orientation_extractor: JaxOrientationsExtractor[S, H] | None = None,
        cutoff: float,
        orientation_cutoff: float | None = None,
        start_id: int = 0,
    ) -> "JaxHungarianObstacleIdAssignment":
        """Creates an ID assignment that matches observed obstacles to the obstacles of
        the history with the Hungarian algorithm.

        Args:
            position_extractor: Extracts the obstacle positions from the observed states
                and from the history.
            orientation_extractor: Extracts the obstacle orientations. With an
                orientation extractor, the orientations must also be within
                `orientation_cutoff` for a match. Requires `orientation_cutoff`.
            cutoff: Largest distance between the positions at which an observed
                obstacle matches an obstacle of the history, in meters. Observed
                obstacles farther away get new IDs.
            orientation_cutoff: Largest orientation difference at which an observed
                obstacle matches, in radians. Requires `orientation_extractor`.
            start_id: ID given to the first new obstacle.
        """
        return JaxHungarianObstacleIdAssignment(
            inner=NumPyHungarianObstacleIdAssignment.create(
                position_extractor=PositionExtractorAdapter.adapt(position_extractor),
                orientation_extractor=(
                    OrientationExtractorAdapter.adapt(orientation_extractor)
                    if orientation_extractor is not None
                    else None
                ),
                cutoff=cutoff,
                orientation_cutoff=orientation_cutoff,
                start_id=start_id,
            )
        )

    def __call__(
        self, states: StatesT, /, *, history: HistoryT, ids: JaxObstacleIds
    ) -> JaxObstacleIds:
        return JaxObstacleIds.create(
            ids=jnp.asarray(
                self.inner(
                    states, history=history, ids=NumPyObstacleIds(np.asarray(ids))
                )
            )
        )
