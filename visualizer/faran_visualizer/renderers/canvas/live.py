from typing import Iterator, NamedTuple
from collections import deque
from dataclasses import dataclass, field
from threading import Condition

from faran_visualizer.renderers.canvas.browser import Browser
from faran_visualizer.renderers.canvas.encoding import data_line, frame_line
from faran_visualizer.renderers.canvas.page import live_page_html
from faran_visualizer.renderers.canvas.server import Event, Server
from faran_visualizer.visualization import VisualizationData, HandledFrames


class Batch(NamedTuple):
    frames: list[str]
    frame_count: int
    has_ended: bool


@dataclass
class LiveLines:
    """The encoded visualization of a run that has not finished, readable from other
    threads. Only the last frames are kept, as many as `frames` holds."""

    data: str
    frames: deque[str]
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
        """Returns the data without frames, the buffered frames, then each new frame until
        `finish` is called."""
        yield Event(name="data", data=self.data.strip())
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
    """A frame sink that shows the frames in `browser`, served by `server`. A browser
    that connects late gets the last `buffered_frames` frames."""

    title: str
    browser: Browser
    server: Server
    buffered_frames: int
    handled: HandledFrames = field(default_factory=HandledFrames)
    lines: LiveLines = field(init=False)

    def write(self, data: VisualizationData) -> None:
        if self.handled.is_empty:
            self.open(data)
        for frame in self.handled.take_unhandled(data.frames):
            self.lines.add(frame_line(frame))

    def close(self) -> None:
        if not self.handled.is_empty:
            self.lines.finish()

    def open(self, data: VisualizationData) -> None:
        self.lines = LiveLines(
            data=data_line(data), frames=deque(maxlen=self.buffered_frames)
        )
        url = self.server.serve(
            page=live_page_html(title=self.title), events=self.lines.events
        )
        self.browser.open(url)
