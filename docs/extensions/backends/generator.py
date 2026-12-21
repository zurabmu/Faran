from docs.extensions.backends.reader import Part
from docs.extensions.html import NewElement


class BackendsGenerator:
    def backends(self) -> NewElement:
        return NewElement("faran-backends")

    def part(self, part: Part) -> NewElement:
        return NewElement("div", slot=part.backend, children=[part.contents])
