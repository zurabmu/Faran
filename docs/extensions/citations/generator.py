from dataclasses import dataclass

from pybtex.database import BibliographyData

from docs.extensions.citations.config import CitationConfig
from docs.extensions.citations.references import formatted_references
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

    def reference_list(
        self, numbers: dict[str, int], *, bibliography: BibliographyData
    ) -> NewElement:
        texts = formatted_references(bibliography, list(numbers))
        return NewElement(
            "ol",
            attributes={"class": "faran-references"},
            children=[
                self._reference(key, number=numbers[key], text=text)
                for key, text in zip(numbers, texts, strict=True)
            ],
        )

    def _reference(self, key: str, *, number: int, text: str) -> NewElement:
        label = NewElement(
            "span",
            attributes={"class": "faran-reference__label"},
            text=self.label(number),
        )
        reference_text = NewElement(
            "span", attributes={"class": "faran-reference__text"}, inner_html=text
        )
        return NewElement(
            "li",
            attributes={"id": self._reference_id(key)},
            children=[label, reference_text],
        )

    def _reference_id(self, key: str) -> str:
        return f"{self.config.reference_prefix}{key}"
