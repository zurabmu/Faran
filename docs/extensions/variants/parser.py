from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.html import html
from docs.extensions.variants.config import VariantsConfig


class VariantsError(Exception):
    """Raised when a variants block contains no variant, or a variant is outside a variants block."""


@dataclass(frozen=True)
class VariantsParser:
    """Reads variants blocks."""

    config: VariantsConfig

    def verify_has_variants(self, variants: Element, *, label: str) -> None:
        """Raises `VariantsError` when `variants` contains no variant."""
        if not html.has_children(variants):
            raise VariantsError(
                f"Expected the variants block '{label}' to contain at least one "
                "'variant' block, but the variants block contains none."
            )

    def verify_inside_variants(self, parent: Element, *, variant: str) -> None:
        """Raises `VariantsError` when `parent` is not a variants block."""
        is_variants = html.tag_of(parent) == self.config.tag
        if not is_variants:
            raise VariantsError(
                f"Expected the variant '{variant}' to be inside a variants block, "
                f"but the variant is inside <{html.tag_of(parent)}>."
            )

    def variant_count(self, variants: Element) -> int:
        return len(html.children_of(variants))
