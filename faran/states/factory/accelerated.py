from typing import Final

from faran.states.augmented import extract as augmented_extract
from faran.models import JaxSerialFrameExtractor
from faran.states.planar import (
    JaxPlanarPositionExtractor,
    JaxPlanarHeadingExtractor,
    JaxPlanarObstaclePositionExtractor,
    JaxSampledPlanarObstaclePositionExtractor,
    JaxSampledPlanarObstacleHeadingExtractor,
)


class extract:
    from_physical: Final = augmented_extract.from_physical
    from_virtual: Final = augmented_extract.from_virtual

    class planar:
        """Extractors for states and obstacles with planar poses (x, y, heading)."""

        positions: Final = JaxPlanarPositionExtractor
        headings: Final = JaxPlanarHeadingExtractor
        obstacle_positions: Final = JaxPlanarObstaclePositionExtractor
        sampled_obstacle_positions: Final = JaxSampledPlanarObstaclePositionExtractor
        sampled_obstacle_headings: Final = JaxSampledPlanarObstacleHeadingExtractor

    class serial:
        """Extractors for the states of serial chains."""

        frame: Final = JaxSerialFrameExtractor.create
