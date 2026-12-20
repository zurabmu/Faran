from dataclasses import dataclass

from docs.extensions.html import NewElement
from docs.extensions.replay.config import ReplayConfig
from docs.extensions.replay.parser import Replay


@dataclass(frozen=True)
class ReplayGenerator:
    """Returns descriptions of the HTML of replay blocks."""

    config: ReplayConfig

    def replay(self, replay: Replay) -> NewElement:
        return NewElement(
            "faran-replay",
            attributes={
                "caption": replay.caption,
                "recording": replay.recording,
                "notebook": replay.notebook,
            },
            children=[NewElement("div", slot=self.config.source_slot)],
        )
