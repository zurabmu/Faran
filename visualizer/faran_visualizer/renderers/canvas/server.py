from typing import Final, Iterator, Protocol
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

HOST: Final = "127.0.0.1"
ANY_FREE_PORT: Final = 0
EVENT_STREAM: Final = "text/event-stream"


class ByteStream(Protocol):
    def read(self) -> Iterator[bytes]:
        """Returns every part of the stream, starting with the first, and waits for new
        parts until the stream ends."""
        ...


class Server(Protocol):
    def serve(self, *, page: str, stream: ByteStream) -> str:
        """Starts serving `page` and `stream`, and returns the URL of the page."""
        ...


@dataclass(frozen=True)
class LocalServer:
    """Serves the page and the stream on this computer, at the same URL. Clients that
    accept server-sent events get the stream."""

    def serve(self, *, page: str, stream: ByteStream) -> str:
        server = ThreadingHTTPServer(
            (HOST, ANY_FREE_PORT), partial(Handler, page=page, stream=stream)
        )
        Thread(target=server.serve_forever, daemon=True).start()
        return f"http://{HOST}:{server.server_port}/"


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *arguments, page: str, stream: ByteStream, **keywords) -> None:  # pyright: ignore[reportMissingParameterType]
        self.page = page
        self.stream = stream
        super().__init__(*arguments, **keywords)

    def do_GET(self) -> None:
        if self.path != "/":
            self.send_error(404)
        elif self.accepts_events:
            self.send_stream()
        else:
            self.send_page()

    @property
    def accepts_events(self) -> bool:
        return EVENT_STREAM in self.headers.get("Accept", "")

    def send_page(self) -> None:
        body = self.page.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)

    def send_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", EVENT_STREAM)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for part in self.stream.read():
            self.send_event(data=part.decode("utf-8"))
        self.send_event(name="end", data="")

    def send_event(self, *, name: str = "message", data: str) -> None:
        lines = "".join(f"data: {line}\n" for line in data.split("\n"))
        _ = self.wfile.write(f"event: {name}\n{lines}\n".encode())
        self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass
