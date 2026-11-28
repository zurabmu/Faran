from typing import Protocol
from dataclasses import dataclass

from faran.types import (
    Array,
    NumPyPositions,
    NumPyHeadings,
    NumPySampledObstaclePositions,
    NumPySampledObstacleHeadings,
)
from faran.obstacles import (
    NumPyPlanarObstaclePoses,
    NumPyPlanarObstaclePosesForTimeStep,
    NumPyPlanarObstaclePositions,
    NumPyPlanarObstaclePositionsForTimeStep,
    NumPySampledPlanarObstaclePoses,
)

from jaxtyping import Float


class NumPyPlanarStateBatch(Protocol):
    @property
    def positions(self) -> NumPyPositions:
        """Returns the (x, y) positions of the states."""
        ...

    def heading(self) -> Float[Array, "T M"]:
        """Returns the heading angles of the states."""
        ...


class NumPyPlanarObstacleStateSequences(Protocol):
    def pose(self) -> NumPyPlanarObstaclePoses:
        """Returns the planar poses of the obstacles."""
        ...


@dataclass(frozen=True)
class NumPyPlanarPositionExtractor:
    """Extracts the positions of a batch of planar states."""

    def __call__(self, states: NumPyPlanarStateBatch, /) -> NumPyPositions:
        return states.positions


@dataclass(frozen=True)
class NumPyPlanarHeadingExtractor:
    """Extracts the headings of a batch of planar states."""

    def __call__(self, states: NumPyPlanarStateBatch, /) -> NumPyHeadings:
        return NumPyHeadings.create(heading=states.heading())


@dataclass(frozen=True)
class NumPyPlanarObstaclePredictionCreator:
    """Creates planar pose predictions from predicted obstacle state sequences."""

    def __call__(
        self, *, states: NumPyPlanarObstacleStateSequences
    ) -> NumPyPlanarObstaclePoses:
        return states.pose()

    def empty(self, *, horizon: int) -> NumPyPlanarObstaclePoses:
        return NumPyPlanarObstaclePoses.empty(horizon=horizon)


@dataclass(frozen=True)
class NumPyPlanarObstaclePositionExtractor:
    """Extracts the positions of observed planar obstacle poses."""

    def of_states_for_time_step(
        self, states: NumPyPlanarObstaclePosesForTimeStep, /
    ) -> NumPyPlanarObstaclePositionsForTimeStep:
        return states.positions()

    def of_states(
        self, states: NumPyPlanarObstaclePoses, /
    ) -> NumPyPlanarObstaclePositions:
        return states.positions()


@dataclass(frozen=True)
class NumPySampledPlanarObstaclePositionExtractor:
    """Extracts the positions of sampled planar obstacle poses."""

    def __call__(
        self, states: NumPySampledPlanarObstaclePoses, /
    ) -> NumPySampledObstaclePositions:
        return states.positions()


@dataclass(frozen=True)
class NumPySampledPlanarObstacleHeadingExtractor:
    """Extracts the headings of sampled planar obstacle poses."""

    def __call__(
        self, states: NumPySampledPlanarObstaclePoses, /
    ) -> NumPySampledObstacleHeadings:
        return states.headings()
