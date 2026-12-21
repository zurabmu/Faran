from dataclasses import dataclass

from docs.extensions.equation.config import EquationConfig
from docs.extensions.equation.reader import EquationContent
from docs.extensions.html import Attributes, Child, NewElement, Slotted
from docs.extensions.numbering import Reference, numbering


@dataclass(frozen=True)
class EquationGenerator:
    config: EquationConfig

    def equation(self, equation: str) -> NewElement:
        return NewElement(self.config.tag, attributes={"id": equation})

    def children(self, content: EquationContent) -> list[Child]:
        symbol_lists = [
            Slotted(symbol_list, slot="symbols") for symbol_list in content.symbol_lists
        ]
        formula = Slotted(content.formula, slot="formula")
        return [formula, *symbol_lists, *content.other_content]

    def numbered(self, number: int) -> Attributes:
        return numbering.labeled(label_of(number))

    def reference(self, reference: Reference) -> str:
        return label_of(reference.number)


def label_of(number: int) -> str:
    return f"({number})"
