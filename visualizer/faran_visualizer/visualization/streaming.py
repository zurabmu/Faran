from typing import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace

from faran_visualizer.visualization.conversion import resolved_frames_of
from faran_visualizer.visualization.data import VisualizationData
from faran_visualizer.visualization.description import VisualizationDescription
from faran_visualizer.visualization.renderer import FrameSink
from faran_visualizer.visualization.retention import FrameRetention
from faran_visualizer.theme import Theme


@dataclass
class RetainingSink:
    """A frame sink with its own frame retention."""

    retention: FrameRetention
    sink: FrameSink
    kept: Sequence[VisualizationData.Frame] = field(default_factory=list)

    def add(self, frame: VisualizationData.Frame, *, data: VisualizationData) -> None:
        self.kept = self.retention.add(frame, to=self.kept)
        self.sink.write(replace(data, frames=self.kept))


async def stream(
    description: VisualizationDescription,
    *,
    theme: Theme,
    sinks: Sequence[RetainingSink],
) -> None:
    """Writes the visualization of the description to the sinks and closes them.

    Raises:
        InconsistentRenderingsError: If the frames render different renderings.
    """
    with closing(sinks):
        async for data, frame in resolved_frames_of(description, theme=theme):
            for sink in sinks:
                sink.add(frame, data=data)


@contextmanager
def closing(sinks: Sequence[RetainingSink]) -> Iterator[None]:
    with ExitStack() as stack:
        for sink in sinks:
            _ = stack.callback(sink.sink.close)
        yield
