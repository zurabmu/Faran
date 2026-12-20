from dataclasses import dataclass

from docs.extensions.algorithm.config import AlgorithmConfig
from docs.extensions.algorithm.parser import Algorithm, Content, Line
from docs.extensions.html import Attributes, NewElement, Slotted
from docs.extensions.numbering import numbering


@dataclass(frozen=True)
class AlgorithmGenerator:
    """Returns descriptions of the HTML of algorithm blocks."""

    config: AlgorithmConfig

    def algorithm(self, algorithm: Algorithm) -> NewElement:
        return NewElement(
            self.config.tag, attributes={"id": algorithm.id, "name": algorithm.name}
        )

    def parts(self, content: Content) -> list[Slotted]:
        return [
            Slotted(content.line_list, slot="lines"),
            Slotted(content.input_list, slot="inputs"),
            Slotted(content.output_list, slot="outputs"),
        ]

    def line(self, line: Line) -> Attributes:
        """Returns the attributes of the list item of `line`."""
        numbered = self.numbered(line.number)
        return numbered if line.id == "" else {**numbered, "id": line.id}

    def stage(self) -> Attributes:
        """Returns the attributes of the list item of a stage."""
        return {"stage": True}

    def numbered(self, number: int) -> Attributes:
        """Returns the attributes of the algorithm or line numbered `number`."""
        return numbering.labeled(str(number))
