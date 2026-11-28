from typing import Sequence
from dataclasses import dataclass, field, replace

from faran_visualizer.visualization.conversion import (
    fixed_data_of,
    frames_from,
    with_legend_of,
)
from faran_visualizer.visualization.data import VisualizationData
from faran_visualizer.visualization.description import VisualizationDescription
from faran_visualizer.visualization.renderer import FrameSink
from faran_visualizer.visualization.retention import FrameRetention
from faran_visualizer.theme import Theme


@dataclass
class RetainingSink:
    """A frame sink that receives the frames its retention keeps."""

    retention: FrameRetention
    sink: FrameSink
    kept: Sequence[VisualizationData.Frame] = field(default_factory=list)

    def add(self, frame: VisualizationData.Frame, *, data: VisualizationData) -> None:
        """Passes the frame to the retention and writes the kept frames to the sink."""
        self.kept = self.retention.add(frame, to=self.kept)
        self.sink.write(replace(data, frames=self.kept))


async def stream(
    description: VisualizationDescription,
    *,
    theme: Theme,
    sinks: Sequence[RetainingSink],
) -> None:
    """Resolves the frames of the description as they arrive and writes them to each
    sink, then closes the sinks. A description without frames is written once, with
    no frames.

    Raises:
        InconsistentRenderingsError: If the frames render differently named renderings.
    """
    data = fixed_data_of(description, theme=theme)
    has_frames = False
    try:
        async for frame in frames_from(description):
            if not has_frames:
                data = with_legend_of(data, first=frame)
                has_frames = True
            for sink in sinks:
                sink.add(frame, data=data)

        if not has_frames:
            for sink in sinks:
                sink.sink.write(data)
    finally:
        for sink in sinks:
            sink.sink.close()
