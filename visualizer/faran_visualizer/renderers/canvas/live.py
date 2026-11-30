from dataclasses import dataclass, field, replace

from faran_visualizer.renderers.canvas.browser import Browser
from faran_visualizer.renderers.canvas.broadcast import VisualizationBroadcast
from faran_visualizer.renderers.canvas.engine import engine
from faran_visualizer.renderers.canvas.page import live_page_html
from faran_visualizer.renderers.canvas.server import Server
from faran_visualizer.visualization import Encoder, VisualizationData, HandledFrames


@dataclass
class CanvasViewer:
    """A frame sink that shows the frames in `browser`, served by `server`."""

    title: str
    encoder: Encoder
    browser: Browser
    server: Server
    buffered_frames: int
    handled: HandledFrames = field(default_factory=HandledFrames)
    broadcast: VisualizationBroadcast = field(init=False)

    def write(self, data: VisualizationData) -> None:
        if self.handled.is_empty:
            self.open(data)
        for frame in self.handled.take_unhandled(data.frames):
            self.broadcast.add_frame(self.encoder.encode_frame(frame, data=data))

    def close(self) -> None:
        if not self.handled.is_empty:
            self.broadcast.end()

    def open(self, data: VisualizationData) -> None:
        self.broadcast = VisualizationBroadcast.create(
            data=self.encoder.encode(replace(data, frames=[])),
            frame_limit=self.buffered_frames,
        )
        self.browser.open(
            self.server.serve(
                page=live_page_html(title=self.title, engine=engine.inline()),
                stream=self.broadcast,
            )
        )
