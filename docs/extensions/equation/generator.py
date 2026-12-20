from dataclasses import dataclass

from docs.extensions.equation.config import EquationConfig
from docs.extensions.equation.parser import Content
from docs.extensions.html import Attributes, NewElement, Slotted
from docs.extensions.numbering import numbering


@dataclass(frozen=True)
class EquationGenerator:
    """Returns descriptions of the HTML of equation blocks."""

    config: EquationConfig

    def equation(self, equation: str) -> NewElement:
        return NewElement(self.config.tag, attributes={"id": equation})

    def parts(self, content: Content) -> list[Slotted]:
        """Returns the formula and the lists of symbols of `content`, each in a slot."""
        symbol_lists = [
            Slotted(symbol_list, slot="symbols") for symbol_list in content.symbol_lists
        ]
        return [Slotted(content.formula, slot="formula"), *symbol_lists]

    def numbered(self, number: int) -> Attributes:
        """Returns the attributes of the equation numbered `number`."""
        return numbering.labeled(f"({number})")
