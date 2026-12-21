from dataclasses import dataclass

from docs.extensions.html import NewElement
from docs.extensions.variants.config import VariantsConfig
from docs.extensions.variants.reader import Variant


@dataclass(frozen=True)
class VariantsGenerator:
    config: VariantsConfig

    def variants(self, *, label: str) -> NewElement:
        return NewElement(self.config.tag, attributes={"label": label})

    def variant(self, variant: Variant) -> NewElement:
        return NewElement(
            "div",
            slot=f"variant-{variant.index}",
            attributes={"data-name": variant.name, "data-note": variant.note},
        )
