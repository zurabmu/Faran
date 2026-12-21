from dataclasses import dataclass
from xml.etree.ElementTree import Element

from docs.extensions.html import html
from docs.extensions.variants.config import VariantsConfig


class VariantsError(Exception):
    pass


@dataclass(frozen=True)
class Variant:
    index: int
    name: str
    note: str


@dataclass(frozen=True)
class VariantsReader:
    config: VariantsConfig

    def verify_has_variants(self, variants: Element, *, label: str) -> None:
        if not html.has_children(variants):
            raise VariantsError(
                f"Expected the variants block '{label}' to contain at least one "
                "'variant' block, but the variants block contains none."
            )

    def variant(self, parent: Element, *, name: str, note: str) -> Variant:
        self._verify_inside_variants(parent, variant=name)
        return Variant(index=len(html.children_of(parent)), name=name, note=note)

    def _verify_inside_variants(self, parent: Element, *, variant: str) -> None:
        is_variants = html.tag_of(parent) == self.config.tag
        if not is_variants:
            raise VariantsError(
                f"Expected the variant '{variant}' to be inside a variants block, "
                f"but the variant is inside <{html.tag_of(parent)}>."
            )
