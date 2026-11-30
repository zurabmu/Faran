from typing import Sequence
from dataclasses import dataclass, field

from faran_visualizer.renderers.canvas.browser import Browser, SystemBrowser
from faran_visualizer.renderers.canvas.encoding import (
    data_lines,
    steps_in,
    frame_json,
    frame_line,
)
from faran_visualizer.renderers.canvas.live import CanvasViewer
from faran_visualizer.renderers.canvas.notebook import show
from faran_visualizer.renderers.canvas.server import LocalServer, Server
from faran_visualizer.renderers.canvas.viewer import view
from faran_visualizer.visualization import (
    FrameSink,
    VisualizationData,
    Rendering,
    Visualization,
)


class CanvasEncoder:
    def encode(self, data: VisualizationData) -> bytes:
        return data_lines(data).encode("utf-8")

    def encode_frame(
        self, frame: VisualizationData.Frame, *, data: VisualizationData
    ) -> bytes:
        return frame_line(frame).encode("utf-8")


@dataclass(frozen=True)
class CanvasRenderer:
    """Saves visualizations that the canvas engine renders in the browser. A live
    viewer keeps the last `buffered_frames` frames for a browser that has not received
    them yet."""

    browser: Browser = field(default_factory=SystemBrowser)
    server: Server = field(default_factory=LocalServer)
    buffered_frames: int = 10_000

    @property
    def name(self) -> str:
        return "canvas"

    def encoder(self, *, title: str) -> CanvasEncoder:
        return CanvasEncoder()

    def viewer(self, *, title: str) -> FrameSink:
        """Opens a viewer in `browser`, served by `server`."""
        return CanvasViewer(
            title=title,
            encoder=self.encoder(title=title),
            browser=self.browser,
            server=self.server,
            buffered_frames=self.buffered_frames,
        )

    def view(self, visualizations: Sequence[Visualization]) -> None:
        """Opens each visualization in `browser` and returns once they are open."""
        view(visualizations, browser=self.browser)

    def show(self, visualization: Visualization) -> None:
        show(visualization)

    @staticmethod
    def steps(contents: str) -> list[int]:
        """Returns the steps of the frames in the contents of a visualization that this
        renderer saved."""
        return steps_in(contents)

    @staticmethod
    def frame_json(*, renderings: Sequence[Rendering]) -> str:
        """Returns one frame of renderings in the JSON form that the canvas engine
        draws, for drawing frames as they are computed instead of saving a visualization."""
        return frame_json(
            VisualizationData.Frame(step=0, renderings=renderings, info=[], samples=[])
        )
