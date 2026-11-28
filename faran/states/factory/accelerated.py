from typing import Final

from faran.states.augmented import extract as augmented_extract
from faran.states.planar import (
    JaxPlanarPositionExtractor,
    JaxPlanarHeadingExtractor,
    JaxPlanarObstaclePredictionCreator,
    JaxPlanarObstaclePositionExtractor,
    JaxSampledPlanarObstaclePositionExtractor,
    JaxSampledPlanarObstacleHeadingExtractor,
)


class extract(augmented_extract):
    class planar:
        """Extractors for states and obstacles with planar poses (x, y, heading)."""

        positions: Final = JaxPlanarPositionExtractor
        headings: Final = JaxPlanarHeadingExtractor
        obstacle_prediction: Final = JaxPlanarObstaclePredictionCreator
        obstacle_positions: Final = JaxPlanarObstaclePositionExtractor
        sampled_obstacle_positions: Final = JaxSampledPlanarObstaclePositionExtractor
        sampled_obstacle_headings: Final = JaxSampledPlanarObstacleHeadingExtractor
