from docs.extensions.backends.parser import Part
from docs.extensions.html import NewElement


class generate:
    """Functions that return descriptions of the HTML of backends blocks."""

    @staticmethod
    def backends() -> NewElement:
        return NewElement("faran-backends")

    @staticmethod
    def part(part: Part) -> NewElement:
        return NewElement("div", slot=part.backend, children=[part.contents])
