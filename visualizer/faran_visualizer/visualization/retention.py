from typing import Final, Protocol, Sequence
from dataclasses import dataclass

from faran_visualizer.visualization.data import VisualizationData

DEFAULT_RETAINED_STEPS: Final = 1000

type Frames = Sequence[VisualizationData.Frame]


class FrameRetention(Protocol):
    def add(self, frame: VisualizationData.Frame, *, to: Frames) -> Frames:
        """Returns the frames to keep once `frame` is added, in step order, given the
        frames kept before `frame`."""
        ...


@dataclass(frozen=True)
class LastFrames:
    count: int

    def add(self, frame: VisualizationData.Frame, *, to: Frames) -> Frames:
        return [*to, frame][-self.count :]


class retention:
    @staticmethod
    def last(*, steps: int) -> FrameRetention:
        """Returns a retention that keeps the frames of the last `steps` steps."""
        assert steps >= 1, f"Expected to keep at least one step, but got {steps}."
        return LastFrames(count=steps)


def default_retention() -> FrameRetention:
    return retention.last(steps=DEFAULT_RETAINED_STEPS)
