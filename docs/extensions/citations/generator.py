from collections.abc import Sequence
from dataclasses import dataclass

from docs.extensions.citations.config import CitationConfig
from docs.extensions.citations.ieee import ieee
from docs.extensions.citations.reader import ReferenceEntry
from docs.extensions.html import NewElement


@dataclass(frozen=True)
class CitationGenerator:
    config: CitationConfig

    def citation(self, key: str) -> NewElement:
        link = NewElement(
            "a",
            attributes={
                "class": "faran-citation",
                "href": f"#{self._reference_id(key)}",
            },
        )
        return NewElement(self.config.tag, children=[link])

    def label(self, number: int) -> str:
        return f"[{number}]"

    def reference_list(self, references: Sequence[ReferenceEntry]) -> NewElement:
        texts = ieee.formatted(
            {reference.key: reference.metadata for reference in references}
        )
        return NewElement(
            "ol",
            attributes={"class": "faran-references"},
            children=[
                self._reference(reference, text=text)
                for reference, text in zip(references, texts, strict=True)
            ],
        )

    def _reference(self, reference: ReferenceEntry, *, text: str) -> NewElement:
        label = NewElement(
            "span",
            attributes={"class": "faran-reference__label"},
            text=self.label(reference.number),
        )
        reference_text = NewElement(
            "span",
            attributes={"class": "faran-reference__text"},
            inner_html=ieee.with_links(text, reference.links),
        )
        return NewElement(
            "li",
            attributes={"id": self._reference_id(reference.key)},
            children=[label, reference_text],
        )

    def _reference_id(self, key: str) -> str:
        return f"{self.config.reference_prefix}{key}"
