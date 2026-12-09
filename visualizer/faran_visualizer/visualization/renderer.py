from typing import Protocol, Sequence
from dataclasses import dataclass

from faran_visualizer.visualization.data import VisualizationData


@dataclass(frozen=True)
class Visualization:
    """A visualization that a renderer saved, in the format of the renderer."""

    title: str
    contents: bytes


class FrameSink(Protocol):
    def write(self, data: VisualizationData) -> None:
        """Updates the output to match `data`."""
        ...

    def close(self) -> None:
        """Finishes the output after the last frame."""
        ...


class Encoder(Protocol):
    def encode(self, data: VisualizationData) -> bytes:
        """Returns `data` and every frame of `data`, encoded as the start of a
        visualization."""
        ...

    def encode_frame(
        self, frame: VisualizationData.Frame, *, data: VisualizationData
    ) -> bytes:
        """Returns `frame` encoded, to be appended after the bytes that the encoder
        returned before."""
        ...


class Renderer(Protocol):
    @property
    def name(self) -> str:
        """The name of the renderer, which is stored in each visualization file that the
        renderer saves, so that the file is opened with the same renderer."""
        ...

    def encoder(self, *, title: str) -> Encoder:
        """Returns an encoder for one visualization, which the viewer shows as `title`."""
        ...

    def viewer(self, *, title: str) -> FrameSink:
        """Opens a viewer and returns a sink. The viewer shows each frame as soon as
        the frame is written to the sink."""
        ...

    def view(self, visualizations: Sequence[Visualization]) -> None:
        """Opens the visualizations in a viewer."""
        ...

    def show(self, visualization: Visualization) -> None:
        """Shows the visualization in the output of the current Jupyter notebook cell."""
        ...
