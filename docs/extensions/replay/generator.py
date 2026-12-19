from docs.extensions.html import NewElement
from docs.extensions.replay.parser import SOURCE_SLOT, Replay


class generate:
    """Functions that return descriptions of the HTML of replay blocks."""

    @staticmethod
    def replay(replay: Replay) -> NewElement:
        return NewElement(
            "faran-replay",
            attributes={
                "caption": replay.caption,
                "recording": replay.recording,
                "notebook": replay.notebook,
            },
            children=[NewElement("div", slot=SOURCE_SLOT)],
        )
