from docs.extensions.html import NewElement
from docs.extensions.variants.parser import ELEMENT


class generate:
    """Functions that return descriptions of the HTML of variants blocks."""

    @staticmethod
    def variants(*, label: str) -> NewElement:
        return NewElement(ELEMENT, attributes={"label": label})

    @staticmethod
    def variant(*, index: int, name: str, note: str) -> NewElement:
        """`index` is the number of variants before the variant in the variants block."""
        return NewElement(
            "div",
            slot=f"variant-{index}",
            attributes={"data-name": name, "data-note": note},
        )
