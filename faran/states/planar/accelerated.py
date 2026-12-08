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


@dataclass(frozen=True)
class JaxPlanarObstaclePositionCovarianceExtractor:
    """Extracts the covariances of the positions of planar obstacle poses."""

    def __call__(
        self, states: JaxPlanarObstaclePoses, /
    ) -> Float[JaxArray, "T 2 2 K"] | None:
        if (covariance := states.covariance_array) is None:
            return None

        return covariance[:, :2, :2, :]
