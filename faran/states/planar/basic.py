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


class NumPyPlanarObstacleStates(Protocol):
    def covariance(self) -> Float[Array, "T D_o D_o K"] | None:
        """Returns the covariances of the x, y and heading of the obstacles, if the
        states have covariances."""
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


@dataclass(frozen=True)
class NumPyPlanarObstaclePositionCovarianceExtractor:
    """Extracts the covariances of the positions of planar obstacle poses."""

    def __call__(
        self, states: NumPyPlanarObstacleStates, /
    ) -> Float[Array, "T 2 2 K"] | None:
        if (covariance := states.covariance()) is None:
            return None

        return covariance[:, :2, :2, :]
