from typing import Protocol, Sequence
from dataclasses import dataclass

from faran_visualizer.visualization.data import VisualizationData


@dataclass(frozen=True)
class Visualization:
    """The final visualization, in the format of the renderer that saved it."""

    title: str
    contents: bytes


class Renderer(Protocol):
    @property
    def name(self) -> str:
        """The name that a visualization file stores to tell which renderer opens it."""
        ...

    def encode(self, data: VisualizationData, *, title: str) -> Visualization:
        """Returns the visualization data as a visualization that `view` and `show` can open."""
        ...

    def view(self, visualizations: Sequence[Visualization]) -> None:
        """Opens the visualizations in a viewer."""
        ...

    def show(self, visualization: Visualization) -> None:
        """Shows the visualization in the output of the current Jupyter notebook cell."""
        ...
