from typing import Protocol
from dataclasses import dataclass
import webbrowser


class Browser(Protocol):
    def open(self, url: str) -> None:
        """Opens the page at `url`."""
        ...


@dataclass(frozen=True)
class SystemBrowser:
    def open(self, url: str) -> None:
        _ = webbrowser.open(url)
