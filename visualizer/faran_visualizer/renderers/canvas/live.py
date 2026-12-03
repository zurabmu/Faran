from dataclasses import dataclass, field, replace

from faran_visualizer.renderers.canvas.browser import Browser
from faran_visualizer.renderers.canvas.connection import Connection, LiveFrames
from faran_visualizer.visualization import Encoder, VisualizationData, HandledFrames


@dataclass
class CanvasViewer:
    """A frame sink that shows the frames in a viewer that `connection` opens."""

    title: str
    encoder: Encoder
    browser: Browser
    connection: Connection
    handled: HandledFrames = field(default_factory=HandledFrames)
    frames: LiveFrames = field(init=False)

    def write(self, data: VisualizationData) -> None:
        if self.handled.is_empty:
            self.open(data)
        for frame in self.handled.take_unhandled(data.frames):
            self.frames.send(self.encoder.encode_frame(frame, data=data))

    def close(self) -> None:
        if not self.handled.is_empty:
            self.frames.close()

    def open(self, data: VisualizationData) -> None:
        self.frames = self.connection.open(
            title=self.title,
            data=self.encoder.encode(replace(data, frames=[])),
            browser=self.browser,
        )
