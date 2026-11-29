from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from faran_visualizer import (
    CanvasRenderer,
    Encoder,
    FrameSink,
    Visualization,
    VisualizationData,
    WrittenFrames,
)


class VisualizationSender(Protocol):
    def __call__(self, part: str) -> None:
        """Sends one encoded part of a visualization to the docs page."""
        ...


@dataclass(frozen=True)
class ForwardingRenderer:
    """The canvas renderer, with a viewer that sends the visualization to `send`."""

    send: VisualizationSender
    canvas: CanvasRenderer = field(default_factory=CanvasRenderer)

    @property
    def name(self) -> str:
        return self.canvas.name

    def encoder(self, *, title: str) -> Encoder:
        return self.canvas.encoder(title=title)

    def viewer(self, *, title: str) -> FrameSink:
        return ForwardingSink(send=self.send, encoder=self.canvas.encoder(title=title))

    def view(self, visualizations: Sequence[Visualization]) -> None:
        self.canvas.view(visualizations)

    def show(self, visualization: Visualization) -> None:
        self.canvas.show(visualization)


@dataclass(frozen=True)
class ForwardingSink:
    send: VisualizationSender
    encoder: Encoder
    written: WrittenFrames = field(default_factory=WrittenFrames)

    def write(self, data: VisualizationData) -> None:
        if self.written.is_empty:
            self.send_data(data)
        self.send_new_frames(data)

    def close(self) -> None:
        pass

    def send_data(self, data: VisualizationData) -> None:
        self.send_part(self.encoder.encode(replace(data, frames=[])))

    def send_new_frames(self, data: VisualizationData) -> None:
        for frame in self.written.take_new(data.frames):
            self.send_part(self.encoder.encode_frame(frame, data=data))

    def send_part(self, part: bytes) -> None:
        self.send(part.decode("utf-8"))
