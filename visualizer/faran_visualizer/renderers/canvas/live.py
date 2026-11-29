from typing import Final, Iterator, NamedTuple
from collections import deque
from dataclasses import dataclass, field
from threading import Condition
import webbrowser

from faran_visualizer.renderers.canvas.encoding import fixed_part_line, frame_line
from faran_visualizer.renderers.canvas.page import live_page_html
from faran_visualizer.renderers.canvas.server import Event, EventServer
from faran_visualizer.visualization import VisualizationData, WrittenFrames

BUFFERED_FRAME_LIMIT: Final = 10000


class Batch(NamedTuple):
    frames: list[str]
    frame_count: int
    has_ended: bool


@dataclass
class LiveLines:
    """The lines of a visualization that is still being written, readable from other
    threads. It keeps the fixed part and the last frames."""

    fixed_part: str
    frames: deque[str] = field(
        default_factory=lambda: deque(maxlen=BUFFERED_FRAME_LIMIT)
    )
    frame_count: int = 0
    has_finished: bool = False
    condition: Condition = field(default_factory=Condition)

    def add(self, frame: str) -> None:
        with self.condition:
            self.frames.append(frame)
            self.frame_count += 1
            self.condition.notify_all()

    def finish(self) -> None:
        with self.condition:
            self.has_finished = True
            self.condition.notify_all()

    def events(self) -> Iterator[Event]:
        """Returns the fixed part, the buffered frames, then each new frame until the
        lines finish."""
        yield Event(name="fixed", data=self.fixed_part.strip())
        sent = 0
        while not (batch := self.frames_after(sent)).has_ended:
            yield from (
                Event(name="frame", data=frame.strip()) for frame in batch.frames
            )
            sent = batch.frame_count
        yield Event(name="end", data="")

    def frames_after(self, sent: int) -> Batch:
        with self.condition:
            _ = self.condition.wait_for(
                lambda: self.frame_count > sent or self.has_finished
            )
            first_buffered = self.frame_count - len(self.frames)
            new = list(self.frames)[max(0, sent - first_buffered) :]
            return Batch(
                frames=new,
                frame_count=self.frame_count,
                has_ended=self.has_finished and len(new) == 0,
            )


@dataclass
class CanvasViewer:
    """A frame sink that shows the frames in the default browser."""

    title: str
    written: WrittenFrames = field(default_factory=WrittenFrames)
    lines: LiveLines = field(init=False)

    def write(self, data: VisualizationData) -> None:
        if self.written.is_empty:
            self.open(data)
        for frame in self.written.take_new(data.frames):
            self.lines.add(frame_line(frame))

    def close(self) -> None:
        if not self.written.is_empty:
            self.lines.finish()

    def open(self, data: VisualizationData) -> None:
        self.lines = LiveLines(fixed_part=fixed_part_line(data))
        server = EventServer.start(
            page=live_page_html(title=self.title), events=self.lines.events
        )
        _ = webbrowser.open(server.url)
