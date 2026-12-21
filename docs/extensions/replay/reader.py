from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.html import html
from docs.extensions.replay.config import ReplayConfig


class ReplayError(Exception):
    pass


@dataclass(frozen=True)
class Replay:
    caption: str
    recording: str
    notebook: str


@dataclass(frozen=True)
class ReplayReader:
    config: ReplayConfig

    def replay(self, caption: str, *, recording: str, notebook: str) -> Replay:
        verify_has_option(recording, option="recording", replay=caption)
        verify_has_option(notebook, option="notebook", replay=caption)
        return Replay(caption=caption, recording=recording, notebook=notebook)

    def source_of(self, replay: Element) -> Element:
        return html.child_in_slot(replay, self.config.source_slot)

    def verify_source(self, source: Element, *, replay: str) -> None:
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
