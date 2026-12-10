from typing import Final, Sequence
from dataclasses import dataclass

from faran_visualizer.visualization.data import VisualizationData

NO_STEP: Final = -1


@dataclass
class HandledFrames:
    """The step up to which a frame sink has handled the frames that the sink
    receives."""

    last_step: int = NO_STEP

    @property
    def is_empty(self) -> bool:
        return self.last_step == NO_STEP

    def take_unhandled(
        self, frames: Sequence[VisualizationData.Frame]
    ) -> list[VisualizationData.Frame]:
        """Returns the frames after the last handled frame, and counts the returned
        frames as handled."""
        unhandled = [frame for frame in frames if frame.step > self.last_step]
        self.last_step = max(
            (frame.step for frame in unhandled), default=self.last_step
        )
        return unhandled
