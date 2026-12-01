from typing import Final

from faran.states.augmented import extract as augmented_extract
from faran.models import NumPySerialFrameExtractor
from faran.states.planar import (
    NumPyPlanarPositionExtractor,
    NumPyPlanarHeadingExtractor,
    NumPyPlanarObstaclePositionExtractor,
    NumPySampledPlanarObstaclePositionExtractor,
    NumPySampledPlanarObstacleHeadingExtractor,
)


class extract:
    from_physical: Final = augmented_extract.from_physical
    from_virtual: Final = augmented_extract.from_virtual

    class planar:
        """Extractors for states and obstacles with planar poses (x, y, heading)."""

        positions: Final = NumPyPlanarPositionExtractor
        headings: Final = NumPyPlanarHeadingExtractor
        obstacle_positions: Final = NumPyPlanarObstaclePositionExtractor
        sampled_obstacle_positions: Final = NumPySampledPlanarObstaclePositionExtractor
        sampled_obstacle_headings: Final = NumPySampledPlanarObstacleHeadingExtractor

    class serial:
        """Extractors for the states of serial chains."""

        frame: Final = NumPySerialFrameExtractor.create
