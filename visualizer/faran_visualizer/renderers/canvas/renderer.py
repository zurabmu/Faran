from typing import Sequence

from faran_visualizer.renderers.canvas.encoding import animation_json, frame_json
from faran_visualizer.renderers.canvas.notebook import show
from faran_visualizer.renderers.canvas.viewer import view
from faran_visualizer.visualization import VisualizationData, Rendering, Visualization


class CanvasRenderer:
    """Saves animations as JSON visualizations that a canvas engine in the browser
    draws. It needs no packages beyond the visualizer's own, so it also works in
    Pyodide."""

    @property
    def name(self) -> str:
        return "canvas"

    def encode(self, data: VisualizationData, *, title: str) -> Visualization:
        return Visualization(title=title, contents=animation_json(data).encode("utf-8"))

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
        return frame_json(VisualizationData.Frame(renderings=renderings, info=[]))
