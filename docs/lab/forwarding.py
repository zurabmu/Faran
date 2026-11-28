from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Final

from faran_visualizer import (
    CanvasRenderer,
    Encoder,
    FrameSink,
    Visualization,
    VisualizationData,
)

NO_STEP: Final = -1


@dataclass(frozen=True)
class ForwardingRenderer:
    """The canvas renderer, with a viewer that sends the JSON lines of the visualization
    to `send` instead of opening a page: first the parts that stay the same, then one
    line per frame."""

    send: Callable[[str], None]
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


@dataclass
class ForwardingSink:
    send: Callable[[str], None]
    encoder: Encoder
    has_started: bool = False
    last_step: int = NO_STEP

    def write(self, data: VisualizationData) -> None:
        if not self.has_started:
            self.send_line(self.encoder.encode(replace(data, frames=[])))
            self.has_started = True

        for frame in data.frames:
            if frame.step > self.last_step:
                self.send_line(self.encoder.encode_frame(frame))
                self.last_step = frame.step

    def close(self) -> None:
        pass

    def send_line(self, line: bytes) -> None:
        self.send(line.decode("utf-8").strip())
