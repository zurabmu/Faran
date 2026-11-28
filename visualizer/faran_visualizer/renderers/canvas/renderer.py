from typing import Sequence

from faran_visualizer.renderers.canvas.encoding import (
    animation_lines,
    frame_json,
    frame_line,
)
from faran_visualizer.renderers.canvas.live import CanvasViewer
from faran_visualizer.renderers.canvas.notebook import show
from faran_visualizer.renderers.canvas.viewer import view
from faran_visualizer.visualization import (
    FrameSink,
    VisualizationData,
    Rendering,
    Visualization,
)


class CanvasEncoder:
    def encode(self, data: VisualizationData) -> bytes:
        return animation_lines(data).encode("utf-8")

    def encode_frame(self, frame: VisualizationData.Frame) -> bytes:
        return frame_line(frame).encode("utf-8")


class CanvasRenderer:
    """Saves visualizations as JSON lines that a canvas engine in the browser draws. It
    needs no packages beyond the visualizer's own, so it also works in Pyodide."""

    @property
    def name(self) -> str:
        return "canvas"

    def encoder(self, *, title: str) -> CanvasEncoder:
        return CanvasEncoder()

    def viewer(self, *, title: str) -> FrameSink:
        """Serves a page on this computer that shows the frames as they arrive, and opens
        it in the default browser once the first frame arrives."""
        return CanvasViewer(title=title)

    def view(self, visualizations: Sequence[Visualization]) -> None:
        """Opens each visualization in the default browser and returns once they are
        open."""
        view(visualizations)

    def show(self, visualization: Visualization) -> None:
        show(visualization)

    @staticmethod
    def frame_json(*, renderings: Sequence[Rendering]) -> str:
        """Returns one frame of renderings in the JSON form that the canvas engine
        draws, for drawing frames as they are computed instead of saving a visualization."""
        return frame_json(
            VisualizationData.Frame(step=0, renderings=renderings, info=[], samples=[])
        )
