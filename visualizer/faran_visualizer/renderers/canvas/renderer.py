from typing import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from faran_visualizer.renderers.canvas.browser import Browser, SystemBrowser
from faran_visualizer.renderers.canvas.connection import Connection, connection
from faran_visualizer.renderers.canvas.decoding import (
    data_from_lines,
    data_from_parts,
    frame_from,
)
from faran_visualizer.renderers.canvas.engine import Engine, engine, save_engine
from faran_visualizer.renderers.canvas.encoding import (
    data_lines,
    steps_in,
    frame_json,
    frame_line,
)
from faran_visualizer.renderers.canvas.live import CanvasViewer
from faran_visualizer.renderers.canvas.notebook import show
from faran_visualizer.renderers.canvas.page import (
    forwarded_parts,
    live_html,
    page_html,
)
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
    """Saves visualizations that the canvas engine renders in the browser."""

    browser: Browser = field(default_factory=SystemBrowser)
    connection: Connection = field(default_factory=connection.served)

    @property
    def name(self) -> str:
        return "canvas"

    def encoder(self, *, title: str) -> CanvasEncoder:
        return CanvasEncoder()

    def viewer(self, *, title: str) -> FrameSink:
        """Opens a viewer through `connection`."""
        return CanvasViewer(
            title=title,
            encoder=self.encoder(title=title),
            browser=self.browser,
            connection=self.connection,
        )

    def view(self, visualizations: Sequence[Visualization]) -> None:
        """Opens each visualization in `browser` and returns once they are open."""
        view(visualizations, browser=self.browser)

    def show(self, visualization: Visualization) -> None:
        show(visualization)

    @staticmethod
    def page(
        visualization: Visualization,
        *,
        engine: Engine = engine.inline(),
        controls: bool = True,
    ) -> str:
        """Returns an HTML page that plays the visualization. With `controls=False`,
        the page shows no player controls."""
        return page_html(visualization, engine=engine, controls=controls)

    @staticmethod
    def live(
        *,
        title: str,
        engine: Engine = engine.inline(),
        controls: bool = True,
        smoothing: bool = False,
        legend: bool = True,
    ) -> str:
        """Returns a viewer of the visualizations that a forwarding connection sends.
        With `smoothing=True`, the renderings move smoothly from one frame to the next.
        With `legend=False`, the viewer shows no legend."""
        return live_html(
            title=title,
            engine=engine,
            parts=forwarded_parts(),
            controls=controls,
            smoothing=smoothing,
            legend=legend,
        )

    @staticmethod
    def save_engine(directory: Path) -> Path:
        """Saves the canvas engine in `directory` for pages that link to it, and
        returns the path of the saved file."""
        return save_engine(directory)

    @staticmethod
    def steps(visualization: Visualization) -> list[int]:
        """Returns the steps of the frames in a visualization that this renderer saved."""
        return steps_in(visualization.contents.decode("utf-8"))

    @staticmethod
    def data(visualization: Visualization) -> VisualizationData:
        """Returns the visualization data of a visualization that this renderer saved.
        The renderings have no labels, since labels are not saved."""
        return data_from_lines(visualization.contents.decode("utf-8"))

    @staticmethod
    def data_from_parts(parts: Sequence[str]) -> VisualizationData:
        """Returns the visualization data of the encoded parts of a visualization, such
        as the parts that a forwarding connection sends. The renderings have no
        labels, since labels are not encoded."""
        return data_from_parts(parts)

    @staticmethod
    def frame(frame_json: str) -> VisualizationData.Frame:
        """Returns the frame that `CanvasRenderer.frame_json` returned as JSON. The
        renderings have no labels, since labels are not part of the JSON."""
        return frame_from(frame_json)

    @staticmethod
    def frame_json(*, renderings: Sequence[Rendering]) -> str:
        """Returns one frame of renderings in the JSON form that the canvas engine
        draws, for drawing frames as they are computed instead of saving a visualization."""
        return frame_json(
            VisualizationData.Frame(step=0, renderings=renderings, info=[], samples=[])
        )
