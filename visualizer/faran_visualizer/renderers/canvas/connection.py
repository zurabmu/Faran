from typing import Callable, Protocol
from dataclasses import dataclass

from faran_visualizer.renderers.canvas.browser import Browser
from faran_visualizer.renderers.canvas.broadcast import VisualizationBroadcast
from faran_visualizer.renderers.canvas.engine import engine
from faran_visualizer.renderers.canvas.page import live_html, served_parts
from faran_visualizer.renderers.canvas.server import LocalServer, Server


class LiveFrames(Protocol):
    def send(self, frame: bytes) -> None:
        """Sends one encoded frame to the viewer."""
        ...

    def close(self) -> None:
        """Sends the viewer the message that no more frames follow."""
        ...


class Connection(Protocol):
    def open(self, *, title: str, data: bytes, browser: Browser) -> LiveFrames:
        """Opens a viewer of the encoded visualization `data`, and returns the
        `LiveFrames` that send the frames of the visualization to the viewer. `data`
        contains no frames."""
        ...


@dataclass(frozen=True)
class ServedConnection:
    server: Server
    buffered_frames: int

    def open(self, *, title: str, data: bytes, browser: Browser) -> LiveFrames:
        broadcast = VisualizationBroadcast.create(
            data=data, frame_limit=self.buffered_frames
        )
        browser.open(
            self.server.serve(
                page=live_html(
                    title=title,
                    engine=engine.inline(),
                    parts=served_parts(),
                    controls=True,
                    smoothing=False,
                    legend=True,
                ),
                stream=broadcast,
            )
        )
        return broadcast


@dataclass(frozen=True)
class ForwardingConnection:
    send: Callable[[str], None]

    def open(self, *, title: str, data: bytes, browser: Browser) -> LiveFrames:
        self.send(data.decode("utf-8"))
        return ForwardedFrames(send_part=self.send)


@dataclass(frozen=True)
class ForwardedFrames:
    send_part: Callable[[str], None]

    def send(self, frame: bytes) -> None:
        self.send_part(frame.decode("utf-8"))

    def close(self) -> None:
        pass


class connection:
    @staticmethod
    def served(
        *, server: Server = LocalServer(), buffered_frames: int = 10_000
    ) -> Connection:
        """Returns a connection that serves the viewer with `server` and opens the
        viewer in the browser of the renderer. A browser that connects late receives at
        most the latest `buffered_frames` frames."""
        return ServedConnection(server=server, buffered_frames=buffered_frames)

    @staticmethod
    def forwarding(*, send: Callable[[str], None]) -> Connection:
        """Returns a connection that passes the encoded visualization to `send`, part
        by part. The first part is the visualization data without frames. Each further
        part is one frame, passed on as soon as the frame is provided."""
        return ForwardingConnection(send=send)
