from docs.extensions.backends.parser import Part
from docs.extensions.html import NewElement


class BackendsGenerator:
    """Returns descriptions of the HTML of backends blocks."""

    def backends(self) -> NewElement:
        return NewElement("faran-backends")

    def part(self, part: Part) -> NewElement:
        return NewElement("div", slot=part.backend, children=[part.contents])
