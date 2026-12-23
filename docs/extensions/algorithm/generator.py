from dataclasses import dataclass

from docs.extensions.algorithm.config import AlgorithmConfig
from docs.extensions.algorithm.reader import AlgorithmContent, Line, NumberedAlgorithm
from docs.extensions.html import Attributes, NewElement, Slotted
from docs.extensions.numbering import Reference, numbering


@dataclass(frozen=True)
class AlgorithmGenerator:
    config: AlgorithmConfig

    def algorithm(self, algorithm: str, *, name: str) -> NewElement:
        return NewElement(self.config.tag, attributes={"id": algorithm, "name": name})

    def children(self, content: AlgorithmContent) -> list[Slotted]:
        return [
            Slotted(content.line_list, slot="lines"),
            Slotted(content.input_list, slot="inputs"),
            Slotted(content.output_list, slot="outputs"),
        ]

    def line(self, line: Line) -> Attributes:
        numbered = numbering.labeled_by_backend(
            {
                backend: label_of(number)
                for backend, number in line.numbers_by_backend.items()
            }
        )
        return numbered if line.id == "" else {**numbered, "id": line.id}

    def stage(self) -> Attributes:
        return {"stage": True}

    def numbered(self, algorithm: NumberedAlgorithm) -> Attributes:
        return {
            **numbering.labeled(label_of(algorithm.number)),
            "backend-lines": algorithm.content.has_backend_lines,
        }

    def reference(self, reference: Reference) -> str:
        return label_of(reference.number)


def label_of(number: int) -> str:
    return str(number)
