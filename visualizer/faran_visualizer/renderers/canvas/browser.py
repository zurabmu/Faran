from typing import Protocol
from dataclasses import dataclass
import webbrowser


class Browser(Protocol):
    def open(self, url: str) -> None:
        """Opens the page at `url`."""
        ...


@dataclass(frozen=True)
class SystemBrowser:
    """The default web browser of this computer."""

    def open(self, url: str) -> None:
        _ = webbrowser.open(url)
