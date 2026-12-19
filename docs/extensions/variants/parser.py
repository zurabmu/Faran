from typing import Final
from xml.etree.ElementTree import Element

from docs.extensions.html import html

ELEMENT: Final = "faran-variants"


class VariantsError(Exception):
    """Raised when a variants block contains no variant, or a variant is outside a variants block."""


class parse:
    """Functions that read variants blocks."""

    @staticmethod
    def verify_has_variants(variants: Element, *, label: str) -> None:
        """Raises `VariantsError` when `variants` contains no variant."""
        if not html.has_children(variants):
            raise VariantsError(
                f"Expected the variants block '{label}' to contain at least one "
                "'variant' block, but the variants block contains none."
            )

    @staticmethod
    def verify_inside_variants(parent: Element, *, variant: str) -> None:
        """Raises `VariantsError` when `parent` is not a variants block."""
        is_variants = html.tag_of(parent) == ELEMENT
        if not is_variants:
            raise VariantsError(
                f"Expected the variant '{variant}' to be inside a variants block, "
                f"but the variant is inside <{html.tag_of(parent)}>."
            )

    @staticmethod
    def variant_count(variants: Element) -> int:
        return len(html.children_of(variants))
