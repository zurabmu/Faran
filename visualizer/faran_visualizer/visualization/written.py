from typing import Final, Sequence
from dataclasses import dataclass

from faran_visualizer.visualization.data import VisualizationData

NO_STEP: Final = -1


@dataclass
class WrittenFrames:
    """The frames that a frame sink has written."""

    last_step: int = NO_STEP

    @property
    def is_empty(self) -> bool:
        return self.last_step == NO_STEP

    def take_new(
        self, frames: Sequence[VisualizationData.Frame]
    ) -> list[VisualizationData.Frame]:
        """Returns the frames after the last written frame and counts them as written."""
        new = [frame for frame in frames if frame.step > self.last_step]
        self.last_step = max((frame.step for frame in new), default=self.last_step)
        return new
