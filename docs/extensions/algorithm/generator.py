from dataclasses import dataclass

from docs.extensions.algorithm.config import AlgorithmConfig
from docs.extensions.algorithm.reader import Algorithm, Content, Line
from docs.extensions.html import Attributes, NewElement, Slotted
from docs.extensions.numbering import Reference, numbering


@dataclass(frozen=True)
class AlgorithmGenerator:
    config: AlgorithmConfig

    def algorithm(self, algorithm: Algorithm) -> NewElement:
        return NewElement(
            self.config.tag, attributes={"id": algorithm.id, "name": algorithm.name}
        )

    def children(self, content: Content) -> list[Slotted]:
        return [
            Slotted(content.line_list, slot="lines"),
            Slotted(content.input_list, slot="inputs"),
            Slotted(content.output_list, slot="outputs"),
        ]

    def line(self, line: Line) -> Attributes:
        numbered = self.numbered(line.number)
        return numbered if line.id == "" else {**numbered, "id": line.id}

    def stage(self) -> Attributes:
        return {"stage": True}

    def numbered(self, number: int) -> Attributes:
        return numbering.labeled(label_of(number))

    def reference(self, reference: Reference) -> str:
        return label_of(reference.number)


def label_of(number: int) -> str:
    return str(number)
