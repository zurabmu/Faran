from typing import Final

from faran.states.augmented import extract as augmented_extract
from faran.states.planar import (
    NumPyPlanarPositionExtractor,
    NumPyPlanarHeadingExtractor,
    NumPyPlanarObstaclePredictionCreator,
    NumPyPlanarObstaclePositionExtractor,
    NumPySampledPlanarObstaclePositionExtractor,
    NumPySampledPlanarObstacleHeadingExtractor,
)


class extract(augmented_extract):
    class planar:
        """Extractors for states and obstacles with planar poses (x, y, heading)."""

        positions: Final = NumPyPlanarPositionExtractor
        headings: Final = NumPyPlanarHeadingExtractor
        obstacle_prediction: Final = NumPyPlanarObstaclePredictionCreator
        obstacle_positions: Final = NumPyPlanarObstaclePositionExtractor
        sampled_obstacle_positions: Final = NumPySampledPlanarObstaclePositionExtractor
        sampled_obstacle_headings: Final = NumPySampledPlanarObstacleHeadingExtractor
