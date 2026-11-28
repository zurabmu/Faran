from typing import Protocol, Sequence
from dataclasses import dataclass

from faran_visualizer.visualization.data import VisualizationData


@dataclass(frozen=True)
class Visualization:
    """The final visualization, in the format of the renderer that saved it."""

    title: str
    contents: bytes


class FrameSink(Protocol):
    def write(self, data: VisualizationData) -> None:
        """Brings the output up to date with the frames of `data`, which are the frames
        currently kept. Every call gives the same parts besides the frames."""
        ...

    def close(self) -> None:
        """Finishes the output after the last frame."""
        ...


class Encoder(Protocol):
    def encode(self, data: VisualizationData) -> bytes:
        """Returns the data with all of its frames, as the start of a visualization."""
        ...

    def encode_frame(self, frame: VisualizationData.Frame) -> bytes:
        """Returns one more frame, to append after the bytes returned before."""
        ...


class Renderer(Protocol):
    @property
    def name(self) -> str:
        """The name that a visualization file stores to tell which renderer opens it."""
        ...

    def encoder(self, *, title: str) -> Encoder:
        """Returns an encoder for one visualization, which the viewer shows as `title`."""
        ...

    def viewer(self, *, title: str) -> FrameSink:
        """Opens a viewer that shows the frames written to the returned sink as they
        arrive."""
        ...

    def view(self, visualizations: Sequence[Visualization]) -> None:
        """Opens the visualizations in a viewer."""
        ...

    def show(self, visualization: Visualization) -> None:
        """Shows the visualization in the output of the current Jupyter notebook cell."""
        ...
