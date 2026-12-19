from docs.extensions.equation.parser import ELEMENT, Content
from docs.extensions.html import Attributes, NewElement, Slotted


class generate:
    """Functions that return descriptions of the HTML of equation blocks."""

    @staticmethod
    def equation(equation: str) -> NewElement:
        return NewElement(ELEMENT, attributes={"id": equation})

    @staticmethod
    def parts(content: Content) -> list[Slotted]:
        """Returns the formula and the lists of symbols of `content`, each in a slot."""
        symbol_lists = [
            Slotted(symbol_list, slot="symbols") for symbol_list in content.symbol_lists
        ]
        return [Slotted(content.formula, slot="formula"), *symbol_lists]

    @staticmethod
    def numbered(number: int) -> Attributes:
        """Returns the attributes of the equation numbered `number`."""
        return {"number": f"({number})"}
