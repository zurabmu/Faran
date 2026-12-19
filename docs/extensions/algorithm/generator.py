from docs.extensions.algorithm.parser import (
    ELEMENT,
    ID_ATTRIBUTE,
    NUMBER_ATTRIBUTE,
    Algorithm,
    Content,
    Line,
)
from docs.extensions.html import Attributes, NewElement, Slotted


class generate:
    """Functions that return descriptions of the HTML of algorithm blocks."""

    @staticmethod
    def algorithm(algorithm: Algorithm) -> NewElement:
        return NewElement(
            ELEMENT, attributes={ID_ATTRIBUTE: algorithm.id, "name": algorithm.name}
        )

    @staticmethod
    def parts(content: Content) -> list[Slotted]:
        return [
            Slotted(content.line_list, slot="lines"),
            Slotted(content.input_list, slot="inputs"),
            Slotted(content.output_list, slot="outputs"),
        ]

    @staticmethod
    def line(line: Line) -> Attributes:
        """Returns the attributes of the list item of `line`."""
        numbered = generate.numbered(line.number)
        return numbered if line.id == "" else {**numbered, ID_ATTRIBUTE: line.id}

    @staticmethod
    def stage() -> Attributes:
        """Returns the attributes of the list item of a stage."""
        return {"stage": True}

    @staticmethod
    def numbered(number: int) -> Attributes:
        """Returns the attributes of the algorithm or line numbered `number`."""
        return {NUMBER_ATTRIBUTE: str(number)}
