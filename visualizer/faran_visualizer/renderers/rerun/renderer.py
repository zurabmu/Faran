from typing import Sequence
from dataclasses import dataclass

from faran_visualizer.visualization import Encoder, FrameSink, Visualization


@dataclass(frozen=True)
class RerunRenderer:
    """Saves visualizations as Rerun recordings and opens them in the Rerun viewer.
    It needs the `rerun` extra: `pip install faran-visualizer[rerun]`.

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

        return RerunEncoder(title=title)

    def viewer(self, *, title: str) -> FrameSink:
        """Starts the Rerun viewer once the first frame arrives."""
        from faran_visualizer.renderers.rerun.visualization import RerunViewer

        return RerunViewer(title=title)

    def view(self, visualizations: Sequence[Visualization]) -> None:
        """Opens the visualizations in the Rerun viewer and returns when it closes."""
        from faran_visualizer.renderers.rerun.viewer import view

        view(visualizations, in_browser=self.in_browser)

    def show(self, visualization: Visualization) -> None:
        from faran_visualizer.renderers.rerun.notebook import show

        show(visualization)
