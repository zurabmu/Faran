from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from faran_visualizer import (
    CanvasRenderer,
    Encoder,
    FrameSink,
    Visualization,
    VisualizationData,
    HandledFrames,
)


class EncodedSink(Protocol):
    def __call__(self, part: str) -> None:
        """Receives one encoded part of a visualization. The data without frames comes
        first, then each frame."""
        ...


@dataclass(frozen=True)
class ForwardingRenderer:
    """The canvas renderer, with a viewer that passes the encoded visualization to
    `sink`."""

    sink: EncodedSink
    canvas: CanvasRenderer = field(default_factory=CanvasRenderer)

    @property
    def name(self) -> str:
        return self.canvas.name

    def encoder(self, *, title: str) -> Encoder:
        return self.canvas.encoder(title=title)

    def viewer(self, *, title: str) -> FrameSink:
        return ForwardingSink(sink=self.sink, encoder=self.canvas.encoder(title=title))

    def view(self, visualizations: Sequence[Visualization]) -> None:
        self.canvas.view(visualizations)

    def show(self, visualization: Visualization) -> None:
        self.canvas.show(visualization)


@dataclass(frozen=True)
class ForwardingSink:
    sink: EncodedSink
    encoder: Encoder
    handled: HandledFrames = field(default_factory=HandledFrames)

    def write(self, data: VisualizationData) -> None:
        if self.handled.is_empty:
            self.forward_data(data)
        self.forward_new_frames(data)

    def close(self) -> None:
        pass

    def forward_data(self, data: VisualizationData) -> None:
        self.forward_part(self.encoder.encode(replace(data, frames=[])))

    def forward_new_frames(self, data: VisualizationData) -> None:
        for frame in self.handled.take_unhandled(data.frames):
            self.forward_part(self.encoder.encode_frame(frame, data=data))

    def forward_part(self, part: bytes) -> None:
        self.sink(part.decode("utf-8"))
