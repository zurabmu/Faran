from typing import AsyncIterator, Iterable, Iterator, Sequence
from itertools import islice
from dataclasses import dataclass, field

from faran_visualizer import (
    FrameProvider,
    FrameSink,
    ByteStream,
    VisualizationData,
    Visualization,
)


@dataclass
class StubBrowser:
    """A browser that keeps the URLs it is asked to open."""

    opened: list[str] = field(default_factory=list)

    def open(self, url: str) -> None:
        self.opened.append(url)


@dataclass
class StubServer:
    """A server that keeps the streams it is asked to serve, at a fixed URL, and that
    one browser can connect to."""

    url: str = "http://stub/"
    served: list[ByteStream] = field(default_factory=list)
    connection: Iterator[bytes] | None = None
    received: list[bytes] = field(default_factory=list)

    def serve(self, *, page: str, stream: ByteStream) -> str:
        self.served.append(stream)
        return self.url

    def connect(self) -> None:
        """Connects the browser to the one served page, and reads the first two parts
        of the stream: the data and the first frame."""
        (stream,) = self.served
        self.connection = stream.read()
        self.received.extend(islice(self.connection, 2))

    def connecting_after_the_first[F](self, frames: Iterable[F]) -> FrameProvider[F]:
        """Provides `frames`, and connects the browser once the first frame is written."""

        async def provide() -> AsyncIterator[F]:
            first, *rest = frames
            yield first
            self.connect()
            for frame in rest:
                yield frame

        return provide

    def text(self) -> str:
        """Returns the text of the stream that the browser receives until it ends."""
        if self.connection is None:
            self.connect()
        assert self.connection is not None
        self.received.extend(self.connection)
        return b"".join(self.received).decode("utf-8")


@dataclass
class CapturingRenderer:
    """A renderer that keeps the visualization data and frames it encodes in memory."""

    encoded: list[VisualizationData] = field(default_factory=list)
    appended: list[VisualizationData.Frame] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "captured"

    def encoder(self, *, title: str) -> "CapturingEncoder":
        return CapturingEncoder(renderer=self)

    def viewer(self, *, title: str) -> FrameSink:
        raise NotImplementedError

    def view(self, visualizations: Sequence[Visualization]) -> None:
        raise NotImplementedError

    def show(self, visualization: Visualization) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class CapturingEncoder:
    renderer: CapturingRenderer

    def encode(self, data: VisualizationData) -> bytes:
        self.renderer.encoded.append(data)
        return b""

    def encode_frame(
        self, frame: VisualizationData.Frame, *, data: VisualizationData
    ) -> bytes:
        self.renderer.appended.append(frame)
        return b""


@dataclass
class StubRenderer:
    """A renderer that encodes all visualization data as the same contents, adds nothing
    for each further frame, keeps the visualizations it is asked to view, and keeps the
    steps its viewer receives."""

    name: str
    contents: bytes = b""
    viewed: list[Visualization] = field(default_factory=list)
    viewer_steps: list[int] = field(default_factory=list)

    def encoder(self, *, title: str) -> "StubEncoder":
        return StubEncoder(contents=self.contents)

    def viewer(self, *, title: str) -> FrameSink:
        return StubViewer(steps=self.viewer_steps)

    def view(self, visualizations: Sequence[Visualization]) -> None:
        self.viewed.extend(visualizations)

    def show(self, visualization: Visualization) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class StubEncoder:
    contents: bytes

    def encode(self, data: VisualizationData) -> bytes:
        return self.contents

    def encode_frame(
        self, frame: VisualizationData.Frame, *, data: VisualizationData
    ) -> bytes:
        return b""


@dataclass(frozen=True)
class StubViewer:
    steps: list[int]

    def write(self, data: VisualizationData) -> None:
        self.steps.extend(
            frame.step for frame in data.frames if frame.step not in self.steps
        )

    def close(self) -> None:
        pass
