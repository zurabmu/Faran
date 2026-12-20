from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.html import html
from docs.extensions.replay.config import ReplayConfig


class ReplayError(Exception):
    """Raised when a replay block lacks a recording, a notebook or a code block."""


@dataclass(frozen=True)
class Replay:
    """The caption and the options of a replay block."""

    caption: str
    recording: str
    notebook: str


@dataclass(frozen=True)
class ReplayParser:
    """Reads replay blocks."""

    config: ReplayConfig

    def replay(self, caption: str, *, recording: str, notebook: str) -> Replay:
        """Raises `ReplayError` when `recording` or `notebook` is empty."""
        verify_has_option(recording, option="recording", replay=caption)
        verify_has_option(notebook, option="notebook", replay=caption)
        return Replay(caption=caption, recording=recording, notebook=notebook)

    def source_of(self, replay: Element) -> Element:
        """Returns the element of `replay` that contains the code of the example."""
        return html.child_in_slot(replay, self.config.source_slot)

    def verify_source(self, source: Element, *, replay: str) -> None:
        """Raises `ReplayError` when `source` is empty."""
        if not html.has_children(source):
            raise ReplayError(
                f"Expected the replay '{replay}' to contain the code block of the "
                "example, but the replay is empty."
            )


def verify_has_option(value: str, *, option: str, replay: str) -> None:
    if value == "":
        raise ReplayError(
            f"Expected the replay '{replay}' to have the option '{option}', but the "
            "replay has none."
        )
