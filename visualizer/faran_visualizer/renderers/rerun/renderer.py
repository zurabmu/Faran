from typing import Sequence
from dataclasses import dataclass

from faran_visualizer.visualization import Encoder, FrameSink, Visualization


@dataclass(frozen=True)
class RerunRenderer:
    """Saves visualizations as Rerun recordings and opens the recordings in the Rerun
    viewer. The renderer needs the `rerun` extra: `pip install faran-visualizer[rerun]`.

    Attributes:
        in_browser: Whether `view` opens the Rerun web viewer in the browser instead
            of the native viewer.
    """

    in_browser: bool = False

    @property
    def name(self) -> str:
        return "rerun"

    def encoder(self, *, title: str) -> Encoder:
        from faran_visualizer.renderers.rerun.visualization import RerunEncoder

        return RerunEncoder.create(title=title)

    def viewer(self, *, title: str) -> FrameSink:
        from faran_visualizer.renderers.rerun.visualization import RerunViewer

        return RerunViewer.spawn(title=title)

    def view(self, visualizations: Sequence[Visualization]) -> None:
        """Opens the visualizations in a new Rerun viewer, and returns after the viewer
        is closed."""
        from faran_visualizer.renderers.rerun.viewer import view

        view(visualizations, in_browser=self.in_browser)

    def show(self, visualization: Visualization) -> None:
        from faran_visualizer.renderers.rerun.notebook import show

        show(visualization)
