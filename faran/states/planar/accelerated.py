from typing import Protocol
from dataclasses import dataclass

from faran.types import (
    JaxPositions,
    JaxHeadings,
    JaxSampledObstaclePositions,
    JaxSampledObstacleHeadings,
)
from faran.obstacles import (
    JaxPlanarObstaclePoses,
    JaxPlanarObstaclePosesForTimeStep,
    JaxPlanarObstaclePositions,
    JaxPlanarObstaclePositionsForTimeStep,
    JaxSampledPlanarObstaclePoses,
)

from jaxtyping import Array as JaxArray, Float


class JaxPlanarStateBatch(Protocol):
    @property
    def positions(self) -> JaxPositions:
        """Returns the (x, y) positions of the states."""
        ...

    @property
    def heading_array(self) -> Float[JaxArray, "T M"]:
        """Returns the heading angles of the states."""
        ...


class JaxPlanarObstacleStateSequences(Protocol):
    def pose(self) -> JaxPlanarObstaclePoses:
        """Returns the planar poses of the obstacles."""
        ...


@dataclass(frozen=True)
class JaxPlanarPositionExtractor:
    """Extracts the positions of a batch of planar states."""

    def __call__(self, states: JaxPlanarStateBatch, /) -> JaxPositions:
        return states.positions


@dataclass(frozen=True)
class JaxPlanarHeadingExtractor:
    """Extracts the headings of a batch of planar states."""

    def __call__(self, states: JaxPlanarStateBatch, /) -> JaxHeadings:
        return JaxHeadings.create(heading=states.heading_array)


@dataclass(frozen=True)
class JaxPlanarObstaclePredictionCreator:
    """Creates planar pose predictions from predicted obstacle state sequences."""

    def __call__(
        self, *, states: JaxPlanarObstacleStateSequences
    ) -> JaxPlanarObstaclePoses:
        return states.pose()

    def empty(self, *, horizon: int) -> JaxPlanarObstaclePoses:
        return JaxPlanarObstaclePoses.empty(horizon=horizon)


@dataclass(frozen=True)
class JaxPlanarObstaclePositionExtractor:
    """Extracts the positions of observed planar obstacle poses."""

    def of_states_for_time_step(
        self, states: JaxPlanarObstaclePosesForTimeStep, /
    ) -> JaxPlanarObstaclePositionsForTimeStep:
        return states.positions()

    def of_states(
        self, states: JaxPlanarObstaclePoses, /
    ) -> JaxPlanarObstaclePositions:
        return states.positions()


@dataclass(frozen=True)
class JaxSampledPlanarObstaclePositionExtractor:
    """Extracts the positions of sampled planar obstacle poses."""

    def __call__(
        self, states: JaxSampledPlanarObstaclePoses, /
    ) -> JaxSampledObstaclePositions:
        return states.positions()


@dataclass(frozen=True)
class JaxSampledPlanarObstacleHeadingExtractor:
    """Extracts the headings of sampled planar obstacle poses."""

    def __call__(
        self, states: JaxSampledPlanarObstaclePoses, /
    ) -> JaxSampledObstacleHeadings:
        return states.headings()
