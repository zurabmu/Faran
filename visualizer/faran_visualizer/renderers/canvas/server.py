from typing import Callable, Final, Iterator, NamedTuple, Protocol
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

HOST: Final = "127.0.0.1"
ANY_FREE_PORT: Final = 0
EVENT_STREAM: Final = "text/event-stream"


class Event(NamedTuple):
    name: str
    data: str


type Events = Callable[[], Iterator[Event]]


class Server(Protocol):
    def serve(self, *, page: str, events: Events) -> str:
        """Starts serving `page` and the events of `events()`, and returns the URL of
        the page."""
        ...


@dataclass(frozen=True)
class LocalServer:
    """Serves on this computer, at the same URL for the page and, to clients that
    accept server-sent events, the events."""

    def serve(self, *, page: str, events: Events) -> str:
        server = ThreadingHTTPServer(
            (HOST, ANY_FREE_PORT), partial(Handler, page=page, events=events)
        )
        Thread(target=server.serve_forever, daemon=True).start()
        return f"http://{HOST}:{server.server_port}/"


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *arguments, page: str, events: Events, **keywords) -> None:  # pyright: ignore[reportMissingParameterType]
        self.page = page
        self.events = events
        super().__init__(*arguments, **keywords)

    def do_GET(self) -> None:
        if self.path != "/":
            self.send_error(404)
        elif self.accepts_events:
            self.send_events()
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

    def send_events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", EVENT_STREAM)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for event in self.events():
            self.send_event(event)

    def send_event(self, event: Event) -> None:
        _ = self.wfile.write(f"event: {event.name}\ndata: {event.data}\n\n".encode())
        self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass
