from typing import Final, Protocol
from dataclasses import dataclass
from html import escape
from importlib.resources import files
from pathlib import Path

BUNDLE_NAME: Final = "engine.js"


class EngineMissingError(Exception):
    """Raised when the canvas engine bundle is not in the installed package."""


class Engine(Protocol):
    def script(self) -> str:
        """Returns the HTML script element that loads the canvas engine into a page."""
        ...


@dataclass(frozen=True)
class InlineEngine:
    def script(self) -> str:
        return f"<script>{engine_bundle()}</script>"


@dataclass(frozen=True)
class LinkedEngine:
    url: str

    def script(self) -> str:
        return f'<script src="{escape(self.url)}"></script>'


class engine:
    @staticmethod
    def inline() -> Engine:
        """Returns an engine that is included in the page. The page then works without
        other files."""
        return InlineEngine()

    @staticmethod
    def linked(*, url: str) -> Engine:
        """Returns an engine that the page loads from `url`, which lets several pages
        share one copy. `CanvasRenderer.save_engine` saves that copy."""
        return LinkedEngine(url=url)


def save_engine(directory: Path) -> Path:
    """Saves the canvas engine in `directory` and returns the path of the saved file."""
    path = directory / BUNDLE_NAME
    directory.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(engine_bundle(), encoding="utf-8")
    return path


def engine_bundle() -> str:
    bundle = files(__name__) / BUNDLE_NAME
    if not bundle.is_file():
        raise EngineMissingError(
            f"The canvas engine bundle {bundle} is missing. "
            "Build it with `just visualizer-engine`."
        )
    return bundle.read_text(encoding="utf-8")
