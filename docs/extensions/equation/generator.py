from dataclasses import dataclass

from docs.extensions.equation.config import EquationConfig
from docs.extensions.equation.reader import Content
from docs.extensions.html import Attributes, NewElement, Slotted
from docs.extensions.numbering import Reference, numbering


@dataclass(frozen=True)
class EquationGenerator:
    config: EquationConfig

    def equation(self, equation: str) -> NewElement:
        return NewElement(self.config.tag, attributes={"id": equation})

    def parts(self, content: Content) -> list[Slotted]:
        symbol_lists = [
            Slotted(symbol_list, slot="symbols") for symbol_list in content.symbol_lists
        ]
        return [Slotted(content.formula, slot="formula"), *symbol_lists]

    def numbered(self, number: int) -> Attributes:
        return numbering.labeled(label_of(number))

    def reference(self, reference: Reference) -> str:
        return label_of(reference.number)


def label_of(number: int) -> str:
    return f"({number})"
