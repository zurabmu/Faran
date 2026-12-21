from dataclasses import dataclass

from docs.extensions.html import NewElement
from docs.extensions.variants.config import VariantsConfig


@dataclass(frozen=True)
class VariantsGenerator:
    config: VariantsConfig

    def variants(self, *, label: str) -> NewElement:
        return NewElement(self.config.tag, attributes={"label": label})

    def variant(self, *, index: int, name: str, note: str) -> NewElement:
        return NewElement(
            "div",
            slot=f"variant-{index}",
            attributes={"data-name": name, "data-note": note},
        )
