from typing import Final, Iterator, NamedTuple
from collections import deque
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread
import webbrowser

from faran_visualizer.renderers.canvas.encoding import fixed_part_line, frame_line
from faran_visualizer.renderers.canvas.page import live_page_html
from faran_visualizer.visualization import VisualizationData

HOST: Final = "127.0.0.1"
ANY_FREE_PORT: Final = 0
BUFFERED_FRAME_LIMIT: Final = 10000
NO_STEP: Final = -1


class LiveLines:
    """The JSON lines of a visualization that is still being written, shared between the
    thread that writes them and the threads that send them to pages. It keeps the fixed
    part and the last frames."""

    def __init__(self, *, fixed_part: str) -> None:
        self._fixed_part = fixed_part
        self._frames: deque[str] = deque(maxlen=BUFFERED_FRAME_LIMIT)
        self._frame_count = 0
        self._has_finished = False
        self._condition = Condition()

    @property
    def fixed_part(self) -> str:
        return self._fixed_part

    def add(self, frame: str) -> None:
        with self._condition:
            self._frames.append(frame)
            self._frame_count += 1
            self._condition.notify_all()

    def finish(self) -> None:
        with self._condition:
            self._has_finished = True
            self._condition.notify_all()

    def frames(self) -> Iterator[str]:
        """Returns the buffered frames, then each new frame as it arrives, until the
        lines finish."""
        sent = 0
        while not (batch := self._frames_after(sent)).has_ended:
            yield from batch.frames
            sent = batch.frame_count

    def _frames_after(self, sent: int) -> "Batch":
        with self._condition:
            _ = self._condition.wait_for(
                lambda: self._frame_count > sent or self._has_finished
            )
            first_buffered = self._frame_count - len(self._frames)
            new = list(self._frames)[max(0, sent - first_buffered) :]
            return Batch(
                frames=new,
                frame_count=self._frame_count,
                has_ended=self._has_finished and len(new) == 0,
            )


class Batch(NamedTuple):
    frames: list[str]
    frame_count: int
    has_ended: bool


class LiveHandler(BaseHTTPRequestHandler):
    def __init__(self, *arguments, lines: LiveLines, page: str, **keywords) -> None:  # pyright: ignore[reportMissingParameterType]
        self.lines = lines
        self.page = page
        super().__init__(*arguments, **keywords)

    def do_GET(self) -> None:
        match self.path:
            case "/":
                self.send_page()
            case "/frames":
                self.send_frames()
            case _:
                self.send_error(404)

    def send_page(self) -> None:
        body = self.page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)

    def send_frames(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.send_event("fixed", data=self.lines.fixed_part)
        for frame in self.lines.frames():
            self.send_event("frame", data=frame)
        self.send_event("end", data="")

    def send_event(self, event: str, *, data: str) -> None:
        _ = self.wfile.write(f"event: {event}\ndata: {data.strip()}\n\n".encode())
        self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


class CanvasViewer:
    """A frame sink that serves a page on this computer, which shows every frame as it
    arrives. The page opens in the default browser once the first frame arrives."""

    _lines: LiveLines

    def __init__(self, *, title: str) -> None:
        self._title = title
        self._last_step = NO_STEP
        self._has_started = False

    def write(self, data: VisualizationData) -> None:
        if not self._has_started:
            self._start(data)

        for frame in data.frames:
            if frame.step > self._last_step:
                self._lines.add(frame_line(frame))
                self._last_step = frame.step

    def close(self) -> None:
        if self._has_started:
            self._lines.finish()

    def _start(self, data: VisualizationData) -> None:
        self._lines = LiveLines(fixed_part=fixed_part_line(data))
        server = ThreadingHTTPServer(
            (HOST, ANY_FREE_PORT),
            partial(
                LiveHandler, lines=self._lines, page=live_page_html(title=self._title)
            ),
        )
        Thread(target=server.serve_forever, daemon=True).start()
        _ = webbrowser.open(f"http://{HOST}:{server.server_port}/")
        self._has_started = True
