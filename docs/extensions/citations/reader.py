from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from xml.etree.ElementTree import Element

from pybtex.database import BibliographyData

from docs.extensions.citations.bibtex import CslItem, ReferenceLink, bibtex
from docs.extensions.citations.config import CitationConfig
from docs.extensions.html import html


class CitationError(Exception):
    pass


@dataclass(frozen=True)
class Citation:
    link: Element
    key: str


@dataclass(frozen=True)
class NumberedCitation:
    link: Element
    number: int


@dataclass(frozen=True)
class ReferenceEntry:
    key: str
    number: int
    metadata: CslItem
    links: tuple[ReferenceLink, ...]


@dataclass(frozen=True)
class CitationPage:
    citations: tuple[NumberedCitation, ...]
    markers: tuple[Element, ...]
    references: tuple[ReferenceEntry, ...]


@dataclass(frozen=True)
class CitationReader:
    config: CitationConfig

    def citations_in(self, root: Element) -> list[Citation]:
        return [
            self._citation_of(element)
            for element in html.find_all(root, tag=self.config.tag)
        ]

    def page(
        self,
        root: Element,
        *,
        citations: Sequence[Citation],
        bibliography: BibliographyData,
    ) -> CitationPage:
        numbers = numbers_of(citations)
        verify_cited_keys(list(numbers), bibliography=bibliography)
        return CitationPage(
            citations=tuple(
                NumberedCitation(link=citation.link, number=numbers[citation.key])
                for citation in citations
            ),
            markers=self._bibliography_markers(root, cited=list(numbers)),
            references=references_of(numbers, bibliography=bibliography),
        )

    def _citation_of(self, element: Element) -> Citation:
        (link,) = html.children_of(element)
        href = html.attribute(link, "href")
        key = href.removeprefix(f"#{self.config.reference_prefix}")
        return Citation(link=link, key=key)

    def _bibliography_markers(
        self, root: Element, *, cited: Sequence[str]
    ) -> tuple[Element, ...]:
        markers = tuple(
            paragraph
            for paragraph in html.find_all(root, tag="p")
            if html.text_of(paragraph).strip() == self.config.bibliography_marker
        )
        self._verify_bibliography_markers(markers, cited=cited)
        return markers

    def _verify_bibliography_markers(
        self, markers: Sequence[Element], *, cited: Sequence[str]
    ) -> None:
        marker = self.config.bibliography_marker
        has_marker = len(markers) > 0
        if cited and not has_marker:
            raise CitationError(
                f"Page cites {', '.join(cited)} but has no '{marker}' paragraph. "
                "Expected a paragraph where the reference list goes."
            )
        if has_marker and not cited:
            raise CitationError(
                f"Page has a '{marker}' paragraph but cites nothing. "
                "Expected at least one [@key] citation."
            )


def numbers_of(citations: Sequence[Citation]) -> dict[str, int]:
    keys = dict.fromkeys(citation.key for citation in citations)
    return {key: number for number, key in enumerate(keys, start=1)}


def verify_cited_keys(keys: Sequence[str], *, bibliography: BibliographyData) -> None:
    for key in keys:
        if key not in bibliography.entries:
            raise CitationError(
                f"Citation key '{key}' is not in the bibliography. "
                f"Expected one of: {', '.join(sorted(bibliography.entries))}."
            )


def references_of(
    numbers: Mapping[str, int], *, bibliography: BibliographyData
) -> tuple[ReferenceEntry, ...]:
    return tuple(
        ReferenceEntry(
            key=key,
            number=number,
            metadata=bibtex.csl_item(key, bibliography.entries[key]),
            links=bibtex.links(bibliography.entries[key]),
        )
        for key, number in numbers.items()
    )
